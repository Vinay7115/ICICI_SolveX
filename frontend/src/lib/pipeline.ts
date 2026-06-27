/* Shared types + derivation helpers for the CLAIMOS pipeline dashboard. */

export type DocStatus =
  | "idle" | "uploading" | "scanning" | "extracting"
  | "success" | "failed" | "validation_error"
  | "queued_ocr" | "ocr_running" | "queued_llm" | "llm_running"
  | "queued_validation" | "validation_running";

export interface BatchDoc {
  doc_id: string;
  doc_type: string;
  status: string;
  stage?: string;
  result?: any;
  errorMsg?: string | null;
}

export interface Batch {
  batch_id: string;
  status: "processing" | "completed" | string;
  counts?: Record<string, number>;
  docs?: BatchDoc[];
  face_verification?: any;
  cross_document_verification?: any;
  cross_document_verification_stage2?: any;
  next_step_claim_case_payload?: any;
  analysis_result?: any;
}

/* ── tone helpers ─────────────────────────────────────────────────────────── */
export type Tone = "success" | "warning" | "danger" | "info" | "muted" | "brand";

export const toneClasses: Record<Tone, string> = {
  success: "bg-success/10 text-success border-success/25",
  warning: "bg-warning/10 text-warning border-warning/30",
  danger: "bg-destructive/10 text-destructive border-destructive/25",
  info: "bg-info/10 text-info border-info/25",
  muted: "bg-muted text-muted-foreground border-border",
  brand: "bg-brand/10 text-brand border-brand/25",
};

export function statusTone(status?: string): Tone {
  switch ((status || "").toLowerCase()) {
    case "success": case "completed": case "match": case "approved": return "success";
    case "validation_error": case "manual_review": case "insufficient_evidence":
    case "dependency_missing": case "running": case "partially_approved": case "partial": return "warning";
    case "failed": case "error": case "mismatch": case "rejected": case "reject": return "danger";
    default: return "info";
  }
}

export function decisionTone(decision?: string): Tone {
  const d = (decision || "").toUpperCase();
  if (["APPROVE", "APPROVED", "MATCH", "LOW"].includes(d)) return "success";
  if (["REJECT", "REJECTED", "NO_MATCH", "HIGH", "CRITICAL"].includes(d)) return "danger";
  if (d.includes("PARTIAL") || d.includes("REVIEW") || d.includes("ESCALATE") || d.includes("INVESTIGATE") || d === "MEDIUM") return "warning";
  return "info";
}

export function pct(v: any, digits = 0): string {
  const n = Number(v);
  if (!isFinite(n)) return "—";
  const val = n <= 1 ? n * 100 : n;
  return `${val.toFixed(digits)}%`;
}

export function titleCase(s?: string): string {
  return (s || "").replace(/[_.]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).trim();
}

/* ── KPI derivation from a batch ──────────────────────────────────────────── */
export interface Kpis {
  docsTotal: number;
  docsSuccess: number;
  docsFailed: number;
  avgOcrConfidence: number | null;   // 0-100
  crossMatchScore: number | null;    // 0-100
  crossMismatches: number;
  trustScore: number | null;         // 0-1
  fraudRisk: number | null;          // 0-1
  fraudRecommendation: string | null;
  policyStatus: string | null;
  faceDecision: string | null;
}

function num(v: any): number | null {
  const n = Number(v);
  return isFinite(n) ? n : null;
}

export function deriveKpis(batch?: Batch | null): Kpis {
  const counts = batch?.counts || {};
  const docs = batch?.docs || [];
  const cdv = batch?.cross_document_verification || {};
  const ar = batch?.analysis_result || {};
  const fraud = ar.fraud_result || {};

  // avg OCR confidence across docs that have extracted data
  const confs: number[] = [];
  for (const d of docs) {
    const c = d?.result?.extracted_data?.ocr_confidence ?? d?.result?.global_metrics?.ocr_confidence;
    const n = Number(c);
    if (isFinite(n) && n > 0) confs.push(n <= 1 ? n * 100 : n);
  }

  const matchScore = num(cdv.overall_match_score);
  const trust = num((fraud.trust_analysis || {}).overall_trust_score);
  const fraudScore = num((fraud.fraud_analysis || {}).fraud_risk_score);

  return {
    docsTotal: Number(counts.total ?? docs.length) || 0,
    docsSuccess: Number(counts.success ?? 0) || 0,
    docsFailed: Number((counts.failed ?? 0)) + Number((counts.validation_error ?? 0)) || 0,
    avgOcrConfidence: confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null,
    crossMatchScore: matchScore,
    crossMismatches: Number(cdv.mismatched_fields_count ?? (cdv.mismatched_fields || []).length ?? 0) || 0,
    trustScore: trust,
    fraudRisk: fraudScore,
    fraudRecommendation: fraud.final_recommendation || null,
    policyStatus: ar.policy_final_status || null,
    faceDecision: batch?.face_verification?.decision || null,
  };
}

/* ── 8-phase pipeline model (from the planned workflow) ───────────────────── */
export interface Phase {
  id: string;
  label: string;
  short: string;
  /** returns a coarse state for the live stepper */
  state: (b?: Batch | null, processing?: boolean) => "done" | "active" | "pending" | "error";
}

export const PHASES: Phase[] = [
  {
    id: "intake", label: "Claim Intake", short: "Intake",
    state: (b, p) => (b?.batch_id ? "done" : p ? "active" : "pending"),
  },
  {
    id: "ocr", label: "Document Intelligence (OCR)", short: "OCR",
    state: (b) => {
      if (!b) return "pending";
      const docs = b.docs || [];
      if (docs.some((d) => ["ocr_running", "queued_ocr"].includes(d.status))) return "active";
      if (docs.some((d) => d.result?.pages?.length)) return "done";
      return docs.length ? "active" : "pending";
    },
  },
  {
    id: "extract", label: "Structured Extraction", short: "Extract",
    state: (b) => {
      if (!b) return "pending";
      const docs = b.docs || [];
      if (docs.some((d) => ["llm_running", "queued_llm"].includes(d.status))) return "active";
      if (docs.some((d) => d.result?.extracted_data)) return "done";
      return "pending";
    },
  },
  {
    id: "verify", label: "Validation & Cross-Doc", short: "Verify",
    state: (b) => {
      const cdv = b?.cross_document_verification;
      if (!cdv || cdv.status === "skipped" || cdv.status === "no_comparison") return b?.status === "completed" ? "done" : "pending";
      if ((cdv.mismatched_fields_count || 0) > 0) return "done";
      return (cdv.comparable_fields || 0) > 0 ? "done" : "pending";
    },
  },
  {
    id: "face", label: "Face Verification", short: "Face",
    state: (b) => {
      const f = b?.face_verification;
      if (!f || !f.enabled) return "pending";
      if (["running", "queued"].includes(f.status)) return "active";
      if (["completed", "skipped", "dependency_missing", "disabled", "error"].includes(f.status))
        return f.status === "error" ? "error" : "done";
      return "pending";
    },
  },
  {
    id: "fraud", label: "Fraud & Risk Intelligence", short: "Fraud",
    state: (b) => {
      const ar = b?.analysis_result;
      if (!ar) return "pending";
      if (ar.status === "running") return "active";
      if (ar.fraud_result) return "done";
      if (ar.status === "error") return "error";
      return "pending";
    },
  },
  {
    id: "policy", label: "Policy Reasoning (RAG)", short: "Policy",
    state: (b) => {
      const ar = b?.analysis_result;
      if (!ar) return "pending";
      if (ar.status === "running") return "active";
      if (ar.policy_final_status && ar.policy_final_status !== "ERROR") return "done";
      if (ar.policy_final_status === "ERROR" || ar.status === "error") return "error";
      return "pending";
    },
  },
  {
    id: "decision", label: "Decision & Explainability", short: "Decision",
    state: (b) => {
      const ar = b?.analysis_result;
      if (ar?.status === "completed") return "done";
      if (ar?.status === "error") return "error";
      if (ar?.status === "running") return "pending";
      return "pending";
    },
  },
];
