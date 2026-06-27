"""
Batch polling response shape tests.

The frontend polls /v1/claims/pipeline/{batch_id}. The response must safely
represent running / completed / error states and always expose the keys the
frontend needs (counts, docs, cross-doc, face, next_step payload, analysis).
"""
from __future__ import annotations

import api.routers.claims as claims

REQUIRED_TOP_KEYS = {
    "batch_id", "status", "counts", "docs",
    "face_verification", "cross_document_verification",
    "next_step_claim_case_payload", "analysis_result",
}


def _doc(extracted, status="success"):
    return {"doc_type": "CLAIMANT_STATEMENT_FORM", "status": status, "extracted_data": extracted}


def test_public_response_has_all_required_keys(make_batch, monkeypatch):
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    make_batch([_doc({"document_type": "ClaimantStatementForm"})], batch_id="B-shape", face_enabled=False)
    pub = claims.get_pipeline_batch_public("B-shape")
    assert REQUIRED_TOP_KEYS.issubset(pub.keys())


def test_running_state_safe_nulls(make_batch, monkeypatch):
    """While processing, analysis_result is None and the response is still well-formed."""
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    make_batch([_doc({"document_type": "ClaimantStatementForm"}, status="queued_ocr")],
               batch_id="B-run", face_enabled=False)
    pub = claims.get_pipeline_batch_public("B-run")
    assert pub["status"] == "processing"
    assert pub["analysis_result"] is None  # frontend must handle null safely
    assert isinstance(pub["docs"], list)


def test_completed_state_exposes_counts(make_batch, monkeypatch):
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    make_batch([_doc({"document_type": "ClaimantStatementForm"})], batch_id="B-done", face_enabled=False)
    pub = claims.get_pipeline_batch_public("B-done")
    assert pub["status"] == "completed"
    assert pub["counts"]["total"] == 1
    assert pub["counts"]["success"] == 1
    # queue-depth telemetry is present for the frontend progress UI
    for q in ("ocr_queue", "llm_queue", "validation_queue", "face_queue"):
        assert q in pub["counts"]


def test_error_analysis_state_representable(make_batch, monkeypatch):
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    batch = make_batch([_doc({"document_type": "ClaimantStatementForm"})], batch_id="B-err", face_enabled=False)
    batch["analysis_result"] = {"status": "error", "error": "Fraud pipeline failed: boom"}
    pub = claims.get_pipeline_batch_public("B-err")
    assert pub["analysis_result"]["status"] == "error"
    assert "boom" in pub["analysis_result"]["error"]


def test_missing_batch_returns_none():
    assert claims.get_pipeline_batch_public("does-not-exist") is None


def test_doc_level_error_is_local_not_global(make_batch, monkeypatch):
    """One failed doc must not prevent the batch from completing."""
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    make_batch([
        _doc({"document_type": "ClaimantStatementForm"}, status="success"),
        _doc({"document_type": "DeathCertificate"}, status="failed"),
    ], batch_id="B-mixed", face_enabled=False)
    pub = claims.get_pipeline_batch_public("B-mixed")
    assert pub["status"] == "completed"  # all docs terminal (success + failed)
    assert pub["counts"]["failed"] == 1
    assert pub["counts"]["success"] == 1
