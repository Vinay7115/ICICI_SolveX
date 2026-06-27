"""
Fraud → Policy BRIDGE connection tests (api/routers/fraud_bridge.py).

Proves:
  • normalized claim payload  → fraud pipeline       (connection 9)
  • fraud package             → policy orchestrator   (connection 10)
  • policy result             → analysis result shape (connection 11)
  • resilience: a policy/Ollama failure does NOT discard the fraud result and is
    reported with an explicit, debuggable dependency category.

The real fraud_pipeline + policy_agent packages import cleanly; we monkeypatch
their *execution* entrypoints so no real LLM / Ollama / FAISS index is needed.
"""
from __future__ import annotations

import pytest

import api.routers.fraud_bridge as fb


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class _FakePackage:
    final_recommendation = "INVESTIGATE"
    escalation_required = True

    def model_dump(self):
        return {"claim_case_id": "B-1", "final_recommendation": "INVESTIGATE",
                "fraud_analysis": {"fraud_risk_score": 0.4}}


class _FakeFraudPipeline:
    def run(self, state):
        return _FakePackage()


class _FakePolicyApp:
    def __init__(self, raises=None, report=None):
        self._raises = raises
        self._report = report or {
            "claim_decision_report": {"section_1": "ok"},
            "final_status": "APPROVED",
            "detailed_summary": "approved by policy",
            "audit_log": [{"node": "decision", "ts": 1}],
        }

    def invoke(self, state):
        if self._raises:
            raise self._raises
        return self._report


@pytest.fixture()
def patch_fraud(monkeypatch):
    """Patch the fraud-side import bindings on the bridge module."""
    monkeypatch.setattr(fb, "_BRIDGE_IMPORT_ERROR", None)
    monkeypatch.setattr(fb, "FraudPipeline", _FakeFraudPipeline)
    monkeypatch.setattr(fb, "ClaimState", lambda **kw: type("S", (), kw)())
    monkeypatch.setattr(fb, "normalize_claim_case_payload",
                        lambda p: {"claim_case_id": p.get("claim_case_id", "B-1")})
    monkeypatch.setattr(fb, "_build_policy_payload", lambda *a, **k: {"claim_case_id": "B-1"})


def _patch_policy(monkeypatch, app):
    import policy_agent.orchestrator as po
    import policy_agent.mock_data as pm
    monkeypatch.setattr(po, "app", app, raising=False)
    monkeypatch.setattr(pm, "get_initial_state", lambda **k: {"seed": True}, raising=False)


# ---------------------------------------------------------------------------
# classify_policy_error
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc,expected", [
    (ConnectionError("HTTPConnectionPool(host='localhost', port=11434): Max retries exceeded"), "ollama_unreachable"),
    (FileNotFoundError("FAISS index not found. Run build_vector_database() first."), "policy_index_missing"),
    (RuntimeError("Could not find index.pkl in directory"), "policy_index_missing"),
    (RuntimeError("model 'llama3.2' not found, try pull it"), "policy_model_missing"),
    (RuntimeError("401 Unauthorized: invalid api key"), "api_key_missing"),
    (ValueError("something else entirely"), "policy_runtime_error"),
])
def test_classify_policy_error_categories(exc, expected):
    assert fb.classify_policy_error(exc)["category"] == expected


# ---------------------------------------------------------------------------
# Happy path: fraud → policy → combined result
# ---------------------------------------------------------------------------
def test_full_analysis_happy_path(patch_fraud, monkeypatch):
    _patch_policy(monkeypatch, _FakePolicyApp())
    out = fb.run_full_analysis_sync({"claim_case_id": "B-1", "submitted_documents": []})

    assert out["fraud_result"]["final_recommendation"] == "INVESTIGATE"
    assert out["policy_final_status"] == "APPROVED"
    assert out["policy_decision_report"] == {"section_1": "ok"}
    assert out["audit_log"]
    # provider visibility
    assert out["meta"]["policy_provider"].startswith("ollama:")
    assert out["meta"]["policy_status"] == "completed"


# ---------------------------------------------------------------------------
# Resilience: policy fails → fraud preserved, explicit error
# ---------------------------------------------------------------------------
def test_policy_failure_preserves_fraud_result(patch_fraud, monkeypatch):
    boom = ConnectionError("port=11434: Max retries exceeded (Ollama down)")
    _patch_policy(monkeypatch, _FakePolicyApp(raises=boom))

    out = fb.run_full_analysis_sync({"claim_case_id": "B-1"})
    # Fraud result is NOT discarded
    assert out["fraud_result"]["final_recommendation"] == "INVESTIGATE"
    # Policy failure is explicit + debuggable
    assert out["policy_final_status"] == "ERROR"
    assert out["policy_error_category"] == "ollama_unreachable"
    assert "Ollama" in out["policy_error"]
    assert out["meta"]["policy_status"] == "error"


def test_index_missing_reported_explicitly(patch_fraud, monkeypatch):
    boom = FileNotFoundError("FAISS index not found. Run build_vector_database() first.")
    _patch_policy(monkeypatch, _FakePolicyApp(raises=boom))
    out = fb.run_full_analysis_sync({"claim_case_id": "B-1"})
    assert out["policy_error_category"] == "policy_index_missing"
    assert out["fraud_result"] is not None


# ---------------------------------------------------------------------------
# Input / fraud failures raise (no fraud result possible)
# ---------------------------------------------------------------------------
def test_empty_payload_raises(patch_fraud):
    with pytest.raises(ValueError):
        fb.run_full_analysis_sync({})


def test_fraud_failure_raises(patch_fraud, monkeypatch):
    class _Boom:
        def run(self, state):
            raise RuntimeError("agent exploded")
    monkeypatch.setattr(fb, "FraudPipeline", _Boom)
    with pytest.raises(RuntimeError, match="Fraud pipeline failed"):
        fb.run_full_analysis_sync({"claim_case_id": "B-1"})


# ---------------------------------------------------------------------------
# Payload extraction helper (envelope unwrap + policy field carry)
# ---------------------------------------------------------------------------
def test_extract_claim_payload_unwraps_envelope():
    body = {"claim_case": {"claimant": {"name": "X"}}, "documents": [{"d": 1}], "death_type": "UNNATURAL"}
    payload = fb._extract_claim_payload(body)
    assert payload["claimant"] == {"name": "X"}
    assert payload["documents"] == [{"d": 1}]
    assert payload["death_type"] == "UNNATURAL"  # top-level policy field carried in


# ---------------------------------------------------------------------------
# HTTP route /v1/claims/analyze/full delegates to the resilient service
# ---------------------------------------------------------------------------
def test_full_route_returns_200_with_partial_on_policy_failure(monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import app

    monkeypatch.setattr(fb, "_BRIDGE_IMPORT_ERROR", None)
    monkeypatch.setattr(fb, "run_full_analysis_sync", lambda req: {
        "fraud_result": {"final_recommendation": "APPROVE"},
        "policy_final_status": "ERROR", "policy_error": "Ollama down",
        "policy_error_category": "ollama_unreachable",
    })
    client = TestClient(app)
    r = client.post("/v1/claims/analyze/full", json={"claim_case_id": "B1", "documents": []})
    assert r.status_code == 200
    body = r.json()
    assert body["fraud_result"]["final_recommendation"] == "APPROVE"
    assert body["policy_final_status"] == "ERROR"
    assert body["policy_error_category"] == "ollama_unreachable"


def test_full_route_maps_normalisation_error_to_422(monkeypatch):
    from fastapi.testclient import TestClient
    from api.main import app

    monkeypatch.setattr(fb, "_BRIDGE_IMPORT_ERROR", None)

    def _raise_value_error(req):
        raise ValueError("Payload normalisation failed: bad")
    monkeypatch.setattr(fb, "run_full_analysis_sync", _raise_value_error)
    client = TestClient(app)
    r = client.post("/v1/claims/analyze/full", json={"claim_case_id": "B1"})
    assert r.status_code == 422
