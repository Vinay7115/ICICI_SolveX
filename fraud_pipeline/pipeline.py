"""Pipeline Orchestrator — runs all 7 agents in sequence."""
import logging
from dataclasses import asdict
from .schemas import ClaimState, FraudIntelligencePackage
from .agents import (
    ExternalVerificationEngine, FraudIntelligenceAgent,
    EarlyClaimIntelligenceAgent, NonDisclosureDetectionAgent,
    ConflictResolutionAgent, TrustGovernanceAgent, ClaimEvidenceGraphEngine,
)

logger = logging.getLogger(__name__)


class FraudPipeline:
    # Below this fraction of the required evidence checklist, the pipeline
    # cannot responsibly adjudicate — it returns INSUFFICIENT_EVIDENCE instead
    # of a confident APPROVE/INVESTIGATE. A death claim needs more than one page.
    COVERAGE_MIN = 0.55

    def __init__(self):
        self.agent1 = ExternalVerificationEngine()
        self.agent2 = FraudIntelligenceAgent()
        self.agent3 = EarlyClaimIntelligenceAgent()
        self.agent4 = NonDisclosureDetectionAgent()
        self.agent5 = ConflictResolutionAgent()
        self.agent6 = TrustGovernanceAgent()
        self.agent7 = ClaimEvidenceGraphEngine()

    def run(self, state: ClaimState) -> FraudIntelligencePackage:
        logger.info("=== Fraud Pipeline START: %s ===", state.claim_case_id)
        steps = [
            ("External Verification", self.agent1.run),
            ("Fraud Intelligence",    self.agent2.run),
            ("Early Claim",           self.agent3.run),
            ("Non-Disclosure",        self.agent4.run),
            ("Conflict Resolution",   self.agent5.run),
            ("Trust Governance",      self.agent6.run),
            ("Graph Engine",          self.agent7.run),
        ]
        for name, fn in steps:
            try:
                state = fn(state)
                logger.info("  ✓ %s", name)
            except Exception as exc:
                logger.exception("  ✗ %s failed: %s", name, exc)
                state.validation_flags.append(f"AGENT_ERROR:{name}:{exc}")

        # ── Evidence sufficiency assessment ───────────────────────────────────
        coverage, missing, doc_count = self._compute_evidence_coverage(state)
        if coverage >= 0.80:
            assessment_confidence = "HIGH"
        elif coverage >= self.COVERAGE_MIN:
            assessment_confidence = "MEDIUM"
        else:
            assessment_confidence = "LOW"

        state.final_recommendation = self._derive_recommendation(state, coverage)
        state.escalation_required = self._derive_escalation(state)

        # Surface coverage alongside the trust analysis for the UI / report.
        if isinstance(state.trust_analysis, dict):
            state.trust_analysis["evidence_coverage"]     = coverage
            state.trust_analysis["missing_evidence"]      = missing
            state.trust_analysis["assessment_confidence"] = assessment_confidence
        if coverage < self.COVERAGE_MIN and "INSUFFICIENT_EVIDENCE" not in state.validation_flags:
            state.validation_flags.append("INSUFFICIENT_EVIDENCE")

        logger.info("=== Pipeline END: %s | %s | escalate=%s | coverage=%.2f (%s) ===",
                    state.claim_case_id, state.final_recommendation,
                    state.escalation_required, coverage, assessment_confidence)

        return FraudIntelligencePackage(
            claim_case_id=state.claim_case_id,
            fraud_analysis=state.fraud_analysis or {},
            trust_analysis=state.trust_analysis or {},
            external_verification=state.external_verification or {},
            early_claim_analysis=state.early_claim_analysis or {},
            non_disclosure_analysis=state.non_disclosure_analysis or {},
            conflict_resolution=state.conflict_resolution or {},
            graph_analysis=state.graph_analysis or {},
            final_recommendation=state.final_recommendation,
            escalation_required=state.escalation_required,
            evidence_coverage=coverage,
            missing_evidence=missing,
            assessment_confidence=assessment_confidence,
        )

    def _compute_evidence_coverage(self, state):
        """
        Score how complete the documentary evidence is against a death-claim
        checklist. Returns (coverage 0-1, missing_labels, document_count).

        This is deliberately separate from fraud scoring: a sparse claim is
        *incomplete*, not *fraudulent*. The two must never be conflated.
        """
        docs = state.submitted_documents or []
        doc_types = {
            (getattr(d, "doc_type", "") or getattr(d, "document_type", "") or "").lower()
            for d in docs
        }
        di = state.death_information
        cl = state.claimant

        def has_doc(*keys) -> bool:
            return any(any(k in dt for k in keys) for dt in doc_types)

        # (label, present, weight)
        checklist = [
            ("Death certificate",
             has_doc("death_certificate") or bool(di.date_of_death), 2),
            ("Cause of death",
             bool(di.cause_of_death), 1),
            ("Policy details",
             bool(state.policy_number or state.policy_issue_date
                  or (state.policy_age_days or 0) > 0), 1),
            ("Claimant identity",
             bool(cl.name), 1),
            ("Medical / police corroboration",
             bool(state.medical_records) or bool(state.fir_records)
             or has_doc("medical", "discharge", "post_mortem", "postmortem",
                        "hospital", "fir", "police", "inquest", "autopsy"), 2),
            ("Bank / payout details",
             bool(cl.bank_account), 1),
        ]

        total = sum(w for _, _, w in checklist)
        got   = sum(w for _, present, w in checklist if present)
        coverage = round(got / total, 4) if total else 1.0
        missing = [label for label, present, _ in checklist if not present]
        return coverage, missing, len(docs)

    def _derive_recommendation(self, state, coverage: float = 1.0):
        fraud_action  = (state.fraud_analysis or {}).get("recommended_action", "APPROVE")
        trust         = (state.trust_analysis or {}).get("overall_trust_score", 1.0)
        fraud_score   = (state.fraud_analysis or {}).get("fraud_risk_score", 0.0)
        fraud_ring    = (state.graph_analysis or {}).get("fraud_ring_detected", False)
        conflict_act  = (state.conflict_resolution or {}).get("resolved_action", "ACCEPT")
        non_disc      = (state.non_disclosure_analysis or {}).get("contradiction_detected", False)

        # Confirmed hard-fraud signals on the evidence we DO have always win,
        # even if the dossier is otherwise incomplete.
        if fraud_ring or fraud_score >= 0.85:
            return "REJECT"
        if fraud_action == "ESCALATE" or conflict_act == "ESCALATE" or non_disc:
            return "ESCALATE"

        # Insufficient-evidence gate: without a minimally complete dossier we
        # cannot responsibly APPROVE or even INVESTIGATE — we must request the
        # missing documents first. This is what a real claims desk does.
        if coverage < self.COVERAGE_MIN:
            return "INSUFFICIENT_EVIDENCE"

        if trust < 0.65 or fraud_action == "REVIEW":
            return "INVESTIGATE"
        return "APPROVE"

    def _derive_escalation(self, state):
        # APPROVE always means no escalation — override any stale agent flags
        if state.final_recommendation == "APPROVE":
            return False
        return state.final_recommendation in ("ESCALATE", "REJECT") or state.escalation_required

"""Pipeline Orchestrator — runs all 7 agents in sequence."""
import logging
from dataclasses import asdict
from .schemas import ClaimState, FraudIntelligencePackage
from .agents import (
    ExternalVerificationEngine, FraudIntelligenceAgent,
    EarlyClaimIntelligenceAgent, NonDisclosureDetectionAgent,
    ConflictResolutionAgent, TrustGovernanceAgent, ClaimEvidenceGraphEngine,
)

logger = logging.getLogger(__name__)


class FraudPipeline:
    def __init__(self):
        self.agent1 = ExternalVerificationEngine()
        self.agent2 = FraudIntelligenceAgent()
        self.agent3 = EarlyClaimIntelligenceAgent()
        self.agent4 = NonDisclosureDetectionAgent()
        self.agent5 = ConflictResolutionAgent()
        self.agent6 = TrustGovernanceAgent()
        self.agent7 = ClaimEvidenceGraphEngine()

    def run(self, state: ClaimState) -> FraudIntelligencePackage:
        logger.info("=== Fraud Pipeline START: %s ===", state.claim_case_id)
        steps = [
            ("External Verification", self.agent1.run),
            ("Fraud Intelligence",    self.agent2.run),
            ("Early Claim",           self.agent3.run),
            ("Non-Disclosure",        self.agent4.run),
            ("Conflict Resolution",   self.agent5.run),
            ("Trust Governance",      self.agent6.run),
            ("Graph Engine",          self.agent7.run),
        ]
        for name, fn in steps:
            try:
                state = fn(state)
                logger.info("  ✓ %s", name)
            except Exception as exc:
                logger.exception("  ✗ %s failed: %s", name, exc)
                state.validation_flags.append(f"AGENT_ERROR:{name}:{exc}")

        state.final_recommendation = self._derive_recommendation(state)
        state.escalation_required = self._derive_escalation(state)
        logger.info("=== Pipeline END: %s | %s | escalate=%s ===",
                    state.claim_case_id, state.final_recommendation, state.escalation_required)

        return FraudIntelligencePackage(
            claim_case_id=state.claim_case_id,
            fraud_analysis=state.fraud_analysis or {},
            trust_analysis=state.trust_analysis or {},
            external_verification=state.external_verification or {},
            early_claim_analysis=state.early_claim_analysis or {},
            non_disclosure_analysis=state.non_disclosure_analysis or {},
            conflict_resolution=state.conflict_resolution or {},
            graph_analysis=state.graph_analysis or {},
            final_recommendation=state.final_recommendation,
            escalation_required=state.escalation_required,
        )

    def _derive_recommendation(self, state):
        fraud_action  = (state.fraud_analysis or {}).get("recommended_action", "APPROVE")
        trust         = (state.trust_analysis or {}).get("overall_trust_score", 1.0)
        fraud_score   = (state.fraud_analysis or {}).get("fraud_risk_score", 0.0)
        fraud_ring    = (state.graph_analysis or {}).get("fraud_ring_detected", False)
        conflict_act  = (state.conflict_resolution or {}).get("resolved_action", "ACCEPT")
        non_disc      = (state.non_disclosure_analysis or {}).get("contradiction_detected", False)
        if fraud_ring or fraud_score >= 0.85:
            return "REJECT"
        if fraud_action == "ESCALATE" or conflict_act == "ESCALATE" or non_disc:
            return "ESCALATE"
        if trust < 0.65 or fraud_action == "REVIEW":
            return "INVESTIGATE"
        return "APPROVE"

    def _derive_escalation(self, state):
        # APPROVE always means no escalation — override any stale agent flags
        if state.final_recommendation == "APPROVE":
            return False
        return state.final_recommendation in ("ESCALATE", "REJECT") or state.escalation_required
