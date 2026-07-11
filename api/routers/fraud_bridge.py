"""
fraud_bridge.py
---------------
Connects the OCR extraction pipeline (api/) to:
  1. The 7-agent Fraud Intelligence Pipeline  (fraud_pipeline/)
  2. The LangGraph Policy Orchestrator        (policy_agent/)

Endpoints
---------
POST /v1/claims/analyze/fraud   — fraud analysis only
POST /v1/claims/analyze/full    — fraud + policy decision report
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

logger = logging.getLogger("claimos.bridge")

# ---------------------------------------------------------------------------
# fraud_pipeline is a top-level package at the project root — import directly.
# ---------------------------------------------------------------------------
_BRIDGE_IMPORT_ERROR: Exception | None = None
normalize_claim_case_payload = None
ClaimState = None
FraudPipeline = None

try:
    from fraud_pipeline.utils.ocr_payload_normalizer import (
        normalize_claim_case_payload as _norm,
    )
    from fraud_pipeline.schemas import ClaimState as _ClaimState
    from fraud_pipeline.pipeline import FraudPipeline as _FraudPipeline

    normalize_claim_case_payload = _norm
    ClaimState = _ClaimState
    FraudPipeline = _FraudPipeline
except Exception as exc:
    _BRIDGE_IMPORT_ERROR = exc

# ---------------------------------------------------------------------------
# policy_agent is now a proper top-level package (policy_agent/__init__.py +
# package-relative imports inside orchestrator.py). It is imported directly as
# `policy_agent.orchestrator` / `policy_agent.mock_data` — no sys.path hack, no
# dependency on the current working directory.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
router = APIRouter(prefix="/v1/claims/analyze", tags=["Fraud Analysis"])
_PIPELINE: Any = None


def _ensure_bridge_ready() -> None:
    if _BRIDGE_IMPORT_ERROR is not None:
        raise HTTPException(
            status_code=500,
            detail=f"Fraud bridge unavailable: {_BRIDGE_IMPORT_ERROR}",
        )


def _get_pipeline() -> Any:
    global _PIPELINE
    _ensure_bridge_ready()
    if _PIPELINE is None:
        _PIPELINE = FraudPipeline()
    return _PIPELINE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_claim_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    """Unwrap optional { claim_case: {...} } envelope and carry top-level policy fields."""
    if not isinstance(body, dict):
        return {}

    payload: Dict[str, Any] = dict(body.get("claim_case", body))

    # Documents key — carry if sent at wrapper level
    if "documents" in body and "documents" not in payload:
        payload["documents"] = body["documents"]

    # Policy/routing fields sent outside the claim_case envelope
    _POLICY_FIELDS = (
        "claim_case_id", "policy_number", "policy_issue_date", "policy_age_days",
        "policy_revival_detected", "policy_sum_assured", "policy_premium",
        "premium_payment_history", "incident_type", "death_type",
        "months_since_inception", "is_policy_in_force", "premium_payment_type",
        "payout_option_chosen", "proposal_smoking", "proposal_alcohol_use",
        "proposal_pre_existing_conditions",
    )
    for key in _POLICY_FIELDS:
        if key in body and key not in payload:
            payload[key] = body[key]

    return payload


def _build_policy_payload(
    state: Any, package: Any, raw_claim_data: Dict[str, Any]
) -> Dict[str, Any]:
    """Build the payload expected by policy_agent/mock_data.get_initial_state()."""
    documents_verified: List[str] = []
    for d in state.submitted_documents:
        meta = d.metadata if isinstance(d.metadata, dict) else {}
        low_conf = len(meta.get("low_confidence_fields") or [])
        documents_verified.append(
            f"{d.doc_type} (ocr_conf: {d.ocr_confidence}, low_conf_fields: {low_conf})"
        )

    return {
        "claim_case_id": package.claim_case_id,
        "status": "success",
        "result": {
            "claim_case_id": package.claim_case_id,
            "claim_profile": {
                "policy_id":                  state.policy_number,
                "claimant_name":              state.claimant.name,
                "life_assured_name":          state.life_assured.name,
                "life_assured_age_at_entry":  state.life_assured.age,
                "incident_type":              raw_claim_data.get("incident_type", "NATURAL"),
                "incident_date":              state.death_information.date_of_death,
                "cause_of_death":             state.death_information.cause_of_death,
                "death_type":                 raw_claim_data.get("death_type", "NATURAL"),
                "months_since_inception":     raw_claim_data.get("months_since_inception", 0),
                "is_policy_in_force":         raw_claim_data.get("is_policy_in_force", True),
                "premium_payment_type":       raw_claim_data.get("premium_payment_type", "REGULAR"),
                "sum_assured":                state.policy_sum_assured,
                "annualised_premium":         state.policy_premium,
                "payout_option_chosen":       raw_claim_data.get("payout_option_chosen", "LUMP_SUM"),
                "documents_verified":         documents_verified,
                "document_flags":             state.validation_flags,
            },
            "fraud_analysis":        package.fraud_analysis or {},
            "trust_analysis":        package.trust_analysis or {},
            "external_verification": package.external_verification or {},
            "early_claim_analysis":  package.early_claim_analysis or {},
            "non_disclosure_analysis": package.non_disclosure_analysis or {},
            "conflict_resolution":   package.conflict_resolution or {},
            "graph_analysis":        package.graph_analysis or {},
            "final_recommendation":  package.final_recommendation,
            "escalation_required":   package.escalation_required,
        },
    }


def _policy_model_name() -> str:
    """Resolve the configured policy LLM model for log/metadata visibility."""
    return os.getenv("GROQ_POLICY_MODEL", os.getenv("POLICY_LLM_MODEL", "llama-3.3-70b-versatile"))


def _policy_provider_name() -> str:
    """Resolve active policy LLM provider."""
    if any(os.getenv(f"GROQ_API_KEY_{i}") for i in range(1, 10)) or os.getenv("GROQ_API_KEY"):
        return "groq"
    return "gemini" if os.getenv("GEMINI_API_KEY") else "ollama"


def classify_policy_error(exc: Exception) -> Dict[str, str]:
    """
    Map a policy-stage exception to an explicit, debuggable dependency category.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    model = _policy_model_name()
    if any(s in text for s in ("429", "rate limit", "quota", "ratelimit")):
        return {"category": "llm_quota_exhausted",
                "detail": f"All configured Groq/Gemini API keys exhausted or rate-limited. Underlying error: {exc}"}
    if any(s in text for s in ("connection refused", "connect", "11434", "max retries", "newconnectionerror", "failed to establish")):
        return {"category": "ollama_unreachable",
                "detail": f"Ollama server not reachable (policy model '{model}', embeddings 'nomic-embed-text'). "
                          f"Start Ollama and pull the models. Underlying error: {exc}"}
    if "index.pkl" in text or "faiss" in text or ("index not found" in text) or isinstance(exc, FileNotFoundError):
        return {"category": "policy_index_missing",
                "detail": f"Policy FAISS index missing/incomplete (needs index.faiss + index.pkl). "
                          f"Rebuild via `python -m policy_agent.rag_pipeline --build`. Underlying error: {exc}"}
    if "model" in text and ("not found" in text or "pull" in text):
        return {"category": "policy_model_missing",
                "detail": f"Policy model '{model}' not available. Underlying error: {exc}"}
    if "api key" in text or "api_key" in text or "unauthorized" in text or "401" in text:
        return {"category": "api_key_missing",
                "detail": f"Policy LLM provider rejected credentials. Underlying error: {exc}"}
    return {"category": "policy_runtime_error", "detail": f"Policy orchestrator failed: {exc}"}


def run_full_analysis_sync(request: Dict[str, Any]) -> Dict[str, Any]:
    """
    Synchronous integration entrypoint used by the upload-batch auto trigger.

    Resilience contract:
      • Normalisation / fraud failures raise (no fraud result is possible) — the
        caller records analysis_result.status = "error".
      • A POLICY failure does NOT discard the fraud result. We return the fraud
        result plus an explicit policy_error / policy_final_status = "ERROR" so the
        batch still exposes fraud analysis and a debuggable policy dependency
        message (Ollama down, FAISS index missing, model/API-key issues, …).
    """
    _ensure_bridge_ready()
    payload = _extract_claim_payload(request)
    if not payload:
        raise ValueError("Invalid payload: expected a JSON object.")

    claim_id = str(payload.get("claim_case_id") or request.get("claim_case_id") or "unknown")
    policy_model = _policy_model_name()

    logger.info("[BRIDGE START] claim=%s stage=normalize policy_model=ollama:%s", claim_id, policy_model)
    try:
        normalized = normalize_claim_case_payload(payload)
        state = ClaimState(**normalized)
    except Exception as exc:
        logger.exception("[BRIDGE ERROR] claim=%s stage=normalize", claim_id)
        raise ValueError(f"Payload normalisation failed: {exc}") from exc

    logger.info("[BRIDGE] claim=%s stage=fraud_start agents=7", claim_id)
    try:
        package = FraudPipeline().run(state)
        fraud_result = package.model_dump()
    except Exception as exc:
        logger.exception("[BRIDGE ERROR] claim=%s stage=fraud", claim_id)
        raise RuntimeError(f"Fraud pipeline failed: {exc}") from exc
    logger.info("[BRIDGE] claim=%s stage=fraud_done recommendation=%s escalate=%s",
                claim_id, package.final_recommendation, package.escalation_required)

    # Base result always carries the (successful) fraud output. Policy is layered
    # on top and never erases it.
    provider = _policy_provider_name()
    result: Dict[str, Any] = {
        "fraud_result": fraud_result,
        "policy_decision_report": None,
        "policy_final_status": None,
        "detailed_summary": "",
        "audit_log": [],
        "meta": {
            "fraud_recommendation": package.final_recommendation,
            "fraud_escalation_required": package.escalation_required,
            "policy_provider": f"{provider}:{policy_model}",
            "policy_embeddings": "huggingface:BAAI/bge-small-en-v1.5",
        },
    }

    logger.info("[BRIDGE] claim=%s stage=policy_start provider=%s:%s", claim_id, provider, policy_model)
    try:
        from policy_agent.mock_data import get_initial_state
        from policy_agent.orchestrator import app as policy_app

        fraud_payload = _build_policy_payload(state, package, normalized)
        initial_state = get_initial_state(fraud_payload=fraud_payload)
        final_state = policy_app.invoke(initial_state)
    except Exception as exc:
        info = classify_policy_error(exc)
        logger.error("[BRIDGE ERROR] claim=%s stage=policy category=%s detail=%s",
                     claim_id, info["category"], info["detail"])
        # Preserve fraud_result; expose explicit policy failure.
        result["policy_final_status"] = "ERROR"
        result["policy_error"] = info["detail"]
        result["policy_error_category"] = info["category"]
        result["meta"]["policy_status"] = "error"
        return result

    result["policy_decision_report"] = final_state.get("claim_decision_report")
    result["policy_final_status"] = final_state.get("final_status")
    result["detailed_summary"] = final_state.get("detailed_summary")
    result["audit_log"] = final_state.get("audit_log", [])
    result["meta"]["policy_status"] = "completed"
    logger.info("[BRIDGE] claim=%s stage=policy_done status=%s", claim_id, result["policy_final_status"])
    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/fraud", summary="Run 7-agent fraud analysis on a claim")
async def run_fraud_analysis(request: Dict[str, Any]):
    """
    Accepts OCR-extracted document JSON (or a ClaimState-compatible dict).
    Returns the full FraudIntelligencePackage.
    """
    _ensure_bridge_ready()
    payload = _extract_claim_payload(request)
    if not payload:
        raise HTTPException(422, "Invalid payload — expected a JSON object.")

    try:
        normalized = normalize_claim_case_payload(payload)
        state = ClaimState(**normalized)
    except Exception as exc:
        raise HTTPException(422, f"Payload normalisation failed: {exc}")

    try:
        pipeline = _get_pipeline()
        package = await run_in_threadpool(pipeline.run, state)
        return package.model_dump()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Fraud pipeline failed: {exc}")


@router.post("/full", summary="Run fraud analysis + policy decision report")
async def run_full_pipeline(request: Dict[str, Any]):
    """
    Chains: OCR JSON → Fraud Pipeline (7 agents) → Policy Orchestrator (LangGraph).
    Returns fraud result + ClaimDecisionReport + final status.
    """
    _ensure_bridge_ready()
    if not _extract_claim_payload(request):
        raise HTTPException(422, "Invalid payload — expected a JSON object.")

    # Delegate to the shared resilient service so this manual endpoint behaves
    # exactly like the upload auto-trigger: a policy failure preserves the fraud
    # result and is reported with an explicit dependency category (Ollama down,
    # FAISS index missing, …) instead of discarding everything with a 500.
    try:
        return await run_in_threadpool(run_full_analysis_sync, request)
    except HTTPException:
        raise
    except ValueError as exc:          # payload / normalisation problem
        raise HTTPException(422, str(exc))
    except Exception as exc:           # fraud pipeline failure (policy no longer raises)
        raise HTTPException(500, str(exc))
