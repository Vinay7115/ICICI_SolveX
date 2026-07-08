"""
End-to-end pipeline CONNECTION tests (upload → OCR → extraction → validation →
cross-doc → next_step → auto fraud/policy → batch polling).

These drive the *real* background worker threads in api/routers/claims.py with
deterministic stage fakes (see conftest), proving each handoff actually moves
data to the next stage. No real OCR / LLM / Ollama / face model is required.
"""
from __future__ import annotations

import os
import time

import pytest

import api.routers.claims as claims
from tests.conftest import field, doc_spec, upload_files, wait_for_pipeline


@pytest.fixture()
def fake_face(monkeypatch):
    """Make face verification deterministic + instant for pipeline-flow tests."""
    def _fake(documents):
        return {
            "enabled": True, "status": "completed", "decision": "MATCH",
            "score": 0.91, "overall_confidence": 0.91, "review_required": False,
            "review_flags": [], "document_results": [], "comparisons": [],
        }
    monkeypatch.setattr(claims, "run_stage1_face_verification", _fake)


def _claim_form_spec():
    return doc_spec({
        "document_type": "ClaimantStatementForm",
        "ocr_confidence": 95,
        "Claimant": {"Name": field("Mr Vinod"), "PAN": field("ABCDE1234F")},
        "LifeAssured": {"Name": field("Hari Nagpal"), "DateOfDeath": field("01/01/2024")},
        "LowConfidenceFields": ["Claimant.PAN"],
        "UnmappedFields": [{"key": "WitnessName", "value": "Ramesh"}],
    }, ocr_text="CLAIM FORM Vinod Hari Nagpal")


def _aadhaar_spec():
    return doc_spec({
        "document_type": "AadhaarCard",
        "ocr_confidence": 90,
        "Person": {"FullName": field("Vinod")},
        "Identifiers": {"MaskedAadhaarNumber": field("XXXX XXXX 1234")},
    }, ocr_text="AADHAAR Vinod XXXX XXXX 1234")


# ── Connection 1: upload → batch + OCR queue ──────────────────────────────
def test_upload_creates_batch_and_enqueues_ocr(client, fake_face):
    files, data = upload_files([("CLAIMANT_STATEMENT_FORM", "claim.json", _claim_form_spec())])
    resp = client.post("/v1/claims/pipeline/start", files=files, data=data)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["batch_id"]
    assert body["status"] in ("processing", "completed")
    assert len(body["docs"]) == 1
    # counts block exposes queue depths (proves the OCR queue connection exists)
    assert "ocr_queue" in body["counts"]


# ── Connections 2-8: OCR → extraction → validation → success → cross-doc → next_step
def test_full_pipeline_reaches_success_with_all_stages(client, fake_face):
    files, data = upload_files([
        ("CLAIMANT_STATEMENT_FORM", "claim.json", _claim_form_spec()),
        ("AADHAAR_CARD", "aadhaar.json", _aadhaar_spec()),
    ])
    resp = client.post("/v1/claims/pipeline/start", files=files, data=data)
    batch_id = resp.json()["batch_id"]

    final = wait_for_pipeline(client, batch_id)
    assert final["status"] == "completed", final
    statuses = {d["doc_type"]: d["status"] for d in final["docs"]}
    assert statuses["CLAIMANT_STATEMENT_FORM"] == "success"
    assert statuses["AADHAAR_CARD"] == "success"

    # Each completed doc carries OCR (pages), structured JSON, and validation ran.
    for d in final["docs"]:
        result = d["result"]
        assert result["pages"], "raw OCR pages missing"
        assert result["extracted_data"], "structured JSON missing"
        assert result.get("success") is True

    # Connection 6: cross-document verification exists
    cdv = final["cross_document_verification"]
    assert cdv and "decision" in cdv

    # Connection 8: next_step payload exists and preserves original extraction JSON
    nsp = final["next_step_claim_case_payload"]
    assert nsp and nsp["submitted_documents"]
    claim_doc = next(s for s in nsp["submitted_documents"]
                     if s["doc_type"] == "claimant_statement_form")
    preserved = claim_doc["extracted_entities"]["Claimant"]["Name"]
    assert preserved == {"value": "Mr Vinod", "ocr_confidence": 95.0,
                         "extraction_confidence": 0.92, "source_text": "...Mr Vinod..."}


# ── Connections 9-12: auto fraud/policy → analysis_result → polling response ──
def test_auto_analysis_populates_analysis_result(client, fake_face, monkeypatch):
    captured = {}

    def _fake_bridge(payload):
        captured["payload"] = payload
        return {
            "fraud_result": {"final_recommendation": "APPROVE", "claim_case_id": payload.get("claim_case_id")},
            "policy_decision_report": {"final_status": "APPROVED"},
            "policy_final_status": "APPROVED",
            "detailed_summary": "ok",
            "audit_log": [{"node": "policy", "ts": 1}],
            "meta": {"policy_provider": "ollama:llama3.2"},
        }

    import api.routers.fraud_bridge as fb
    monkeypatch.setattr(fb, "run_full_analysis_sync", _fake_bridge)
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "true")

    files, data = upload_files([
        ("CLAIMANT_STATEMENT_FORM", "claim.json", _claim_form_spec()),
        ("AADHAAR_CARD", "aadhaar.json", _aadhaar_spec()),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]

    final = wait_for_pipeline(client, batch_id, require_analysis=True, timeout=15.0)
    ar = final["analysis_result"]
    assert ar is not None, "analysis_result not populated"
    assert ar["status"] == "completed", ar
    # Connection 9: the bridge received the next_step normalized payload
    assert captured["payload"]["claim_case_id"] == batch_id
    assert "submitted_documents" in captured["payload"]
    # Connection 11-12: fraud + policy surfaced into the batch response
    assert ar["fraud_result"]["final_recommendation"] == "APPROVE"
    assert ar["policy_final_status"] == "APPROVED"


# ── Error handling: visible + local, never crash the server ───────────────
def test_file_doc_type_count_mismatch_returns_400(client):
    files, _ = upload_files([("DEATH_CERTIFICATE", "d.json", doc_spec({}))])
    resp = client.post("/v1/claims/pipeline/start", files=files,
                       data={"doc_types": ["DEATH_CERTIFICATE", "AADHAAR_CARD"]})
    assert resp.status_code == 400
    assert "same length" in resp.json()["detail"]


def test_swagger_csv_doc_types_are_split(client, fake_face):
    """Swagger sends doc_types as a single CSV string — server must split it."""
    files = [
        ("files", ("a.json", _claim_form_spec(), "application/octet-stream")),
        ("files", ("b.json", _aadhaar_spec(), "application/octet-stream")),
    ]
    resp = client.post("/v1/claims/pipeline/start", files=files,
                       data={"doc_types": "CLAIMANT_STATEMENT_FORM,AADHAAR_CARD"})
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["docs"]) == 2


def test_ocr_crash_marks_doc_failed_not_server(client, fake_face):
    files, data = upload_files([
        ("DEATH_CERTIFICATE", "bad.json", doc_spec({"document_type": "DeathCertificate"}, force="ocr_fail")),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)
    assert final["status"] == "completed"
    assert final["docs"][0]["status"] == "failed"
    assert final["docs"][0]["errorMsg"]


def test_extraction_reupload_marks_validation_error(client, fake_face):
    files, data = upload_files([
        ("DEATH_CERTIFICATE", "blurry.json",
         doc_spec({"document_type": "DeathCertificate"}, force="extract_reupload")),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)
    assert final["docs"][0]["status"] == "validation_error"


def test_empty_ocr_still_completes_doc(client, fake_face):
    files, data = upload_files([
        ("DEATH_CERTIFICATE", "empty.json",
         doc_spec({"document_type": "DeathCertificate"}, ocr_text="", force="ocr_empty")),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)
    # Empty OCR is not a crash — the doc still reaches a terminal state.
    assert final["docs"][0]["status"] in claims.PIPELINE_TERMINAL_STATUSES


# ── Face verification connection (real dependency_missing path) ───────────
def test_face_dependency_missing_does_not_break_pipeline(client):
    """deepface is absent in CI → face must report dependency_missing, pipeline still completes."""
    files, data = upload_files([
        ("CLAIMANT_STATEMENT_FORM", "claim.json", _claim_form_spec()),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)
    assert final["status"] == "completed"
    face = final["face_verification"]
    assert face["enabled"] is True
    assert face["status"] in ("dependency_missing", "completed", "error", "skipped")
    if face["status"] == "dependency_missing":
        assert face["decision"] == "MANUAL_REVIEW"
        assert face["review_required"] is True
        assert face.get("error")


def test_face_skipped_when_no_photo_docs(client):
    """A batch with no photo-bearing doc type skips face cleanly (NOT_APPLICABLE)."""
    files, data = upload_files([
        ("DEATH_CERTIFICATE", "death.json", doc_spec({"document_type": "DeathCertificate"})),
    ])
    batch_id = client.post("/v1/claims/pipeline/start", files=files, data=data).json()["batch_id"]
    final = wait_for_pipeline(client, batch_id)
    face = final["face_verification"]
    # DEATH_CERTIFICATE is a Stage-1 doc but carries no claimant photo → skipped.
    assert face["status"] in ("skipped", "dependency_missing")
