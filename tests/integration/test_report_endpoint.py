"""
Explainability Report (PDF) endpoint connection test:
    completed batch  →  GET /pipeline/{id}/report.pdf  →  application/pdf bytes
"""
from __future__ import annotations

import api.routers.claims as claims


def _seed(make_batch):
    field = lambda v: {"value": v, "ocr_confidence": 92, "extraction_confidence": 0.9, "source_text": v}
    batch = make_batch([
        {"doc_type": "CLAIMANT_STATEMENT_FORM",
         "extracted_data": {"document_type": "ClaimantStatementForm", "ocr_confidence": 94,
                            "Claimant": {"Name": field("Mr Vinod")},
                            "LifeAssured": {"Name": field("Late Shri Hari Nagpal")},
                            "LowConfidenceFields": ["Claimant.PAN"]}},
        {"doc_type": "DEATH_CERTIFICATE",
         "extracted_data": {"document_type": "DeathCertificate", "ocr_confidence": 88,
                            "Deceased": {"Name": field("Hari Nagpal")}}},
    ], batch_id="REPORT-1", face_enabled=False)
    batch["analysis_result"] = {
        "status": "completed",
        "detailed_summary": "Cross-doc match with one PAN mismatch; manual review advised.",
        "fraud_result": {"final_recommendation": "INVESTIGATE", "escalation_required": True,
                         "fraud_analysis": {"fraud_risk_score": 0.42},
                         "trust_analysis": {"overall_trust_score": 0.61}},
        "policy_final_status": "PARTIALLY_APPROVED",
        "policy_decision_report": {"clause_citations": ["Clause 7.2 — Suicide exclusion"]},
        "audit_log": ["intake", "fraud", "policy"],
        "meta": {"policy_provider": "ollama:llama3.2"},
    }
    claims.recompute_pipeline_batch_locked(batch)
    return batch


def test_report_pdf_generated_for_completed_batch(client, make_batch):
    _seed(make_batch)
    resp = client.get("/v1/claims/pipeline/REPORT-1/report.pdf")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content[:5] == b"%PDF-"
    assert "attachment" in resp.headers.get("content-disposition", "")
    assert len(resp.content) > 1500


def test_report_pdf_404_for_unknown_batch(client):
    resp = client.get("/v1/claims/pipeline/does-not-exist/report.pdf")
    assert resp.status_code == 404


def test_report_pdf_handles_policy_dependency_error(client, make_batch):
    batch = make_batch([{"doc_type": "DEATH_CERTIFICATE",
                         "extracted_data": {"document_type": "DeathCertificate"}}],
                        batch_id="REPORT-ERR", face_enabled=False)
    batch["analysis_result"] = {"status": "completed", "policy_error": "Ollama unreachable",
                                "policy_final_status": "ERROR",
                                "fraud_result": {"final_recommendation": "APPROVE"}}
    resp = client.get("/v1/claims/pipeline/REPORT-ERR/report.pdf")
    assert resp.status_code == 200
    assert resp.content[:5] == b"%PDF-"
