"""
Auto-trigger connection tests: completed upstream stages → fraud/policy analysis.

Proves recompute_pipeline_batch_locked fires the background fraud+policy analysis
exactly when (a) all docs are terminal, (b) face verification is ready, and
(c) AUTO_FRAUD_ANALYSIS is enabled — and stores the result back on the batch.
"""
from __future__ import annotations

import time

import api.routers.claims as claims
import api.routers.fraud_bridge as fb


def _wait_analysis(batch, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        ar = batch.get("analysis_result")
        if isinstance(ar, dict) and ar.get("status") in {"completed", "error"}:
            return ar
        time.sleep(0.02)
    return batch.get("analysis_result")


def _doc(extracted):
    return {"doc_type": "CLAIMANT_STATEMENT_FORM", "extracted_data": extracted}


def test_autotrigger_runs_and_stores_result(make_batch, monkeypatch):
    captured = {}

    def _fake_bridge(payload):
        captured["payload"] = payload
        return {"fraud_result": {"final_recommendation": "APPROVE"},
                "policy_decision_report": {"x": 1}, "policy_final_status": "APPROVED",
                "detailed_summary": "", "audit_log": []}

    monkeypatch.setattr(fb, "run_full_analysis_sync", _fake_bridge)
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "true")

    batch = make_batch([_doc({"document_type": "ClaimantStatementForm",
                              "Claimant": {"Name": {"value": "Vinod", "ocr_confidence": 95,
                                                    "extraction_confidence": 0.9, "source_text": "Vinod"}}})],
                       face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)

    ar = _wait_analysis(batch)
    assert ar is not None and ar["status"] == "completed", ar
    assert ar["fraud_result"]["final_recommendation"] == "APPROVE"
    # the bridge received the next_step normalized payload (connection 8→9)
    assert captured["payload"]["claim_case_id"] == batch["batch_id"]


def test_autotrigger_blocked_until_face_ready(make_batch, monkeypatch):
    calls = []
    monkeypatch.setattr(fb, "run_full_analysis_sync", lambda p: calls.append(p) or {"fraud_result": {}})
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "true")

    # Face enabled but still "running" → analysis must NOT start yet.
    batch = make_batch([_doc({"document_type": "ClaimantStatementForm"})],
                       face_enabled=True, face_status="running")
    claims.recompute_pipeline_batch_locked(batch)
    time.sleep(0.2)
    assert batch.get("analysis_result") is None
    assert calls == []


def test_autotrigger_disabled_by_env(make_batch, monkeypatch):
    monkeypatch.setattr(fb, "run_full_analysis_sync", lambda p: {"fraud_result": {}})
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "false")
    batch = make_batch([_doc({"document_type": "ClaimantStatementForm"})], face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)
    time.sleep(0.2)
    assert batch.get("analysis_result") is None


def test_autotrigger_records_error_status_on_bridge_failure(make_batch, monkeypatch):
    def _boom(payload):
        raise RuntimeError("Fraud pipeline failed: kaboom")
    monkeypatch.setattr(fb, "run_full_analysis_sync", _boom)
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "true")

    batch = make_batch([_doc({"document_type": "ClaimantStatementForm"})], face_enabled=False)
    claims.recompute_pipeline_batch_locked(batch)
    ar = _wait_analysis(batch)
    assert ar["status"] == "error"
    assert "kaboom" in ar["error"]


def test_autotrigger_is_idempotent(make_batch, monkeypatch):
    """Recompute is called many times during a batch; analysis must fire only once."""
    count = {"n": 0}

    def _bridge(payload):
        count["n"] += 1
        time.sleep(0.05)
        return {"fraud_result": {}, "policy_final_status": "APPROVED"}

    monkeypatch.setattr(fb, "run_full_analysis_sync", _bridge)
    monkeypatch.setenv("AUTO_FRAUD_ANALYSIS", "true")

    batch = make_batch([_doc({"document_type": "ClaimantStatementForm"})], face_enabled=False)
    for _ in range(5):
        claims.recompute_pipeline_batch_locked(batch)
    _wait_analysis(batch)
    assert count["n"] == 1
