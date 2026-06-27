import { useState } from "react";
import {
  Radar, BookOpenCheck, ScanFace, FileDown, Loader2, AlertTriangle,
  ShieldAlert, TriangleAlert, Quote,
} from "lucide-react";
import { Batch, decisionTone, statusTone, titleCase, pct } from "../lib/pipeline";
import { Card, SectionHeading, Badge, JsonBlock, ProgressBar, cn } from "./ui";

/* ── Fraud + Policy ───────────────────────────────────────────────────────── */
export function AnalysisVerdict({ batch }: { batch?: Batch | null }) {
  const ar = batch?.analysis_result;
  if (!ar) return null;

  if (ar.status === "running") {
    return (
      <Card className="p-6">
        <div className="flex items-center gap-3">
          <Loader2 className="h-5 w-5 animate-spin text-brand" />
          <div>
            <div className="font-display font-bold">Running fraud &amp; policy intelligence…</div>
            <div className="text-xs text-muted-foreground">7-agent fraud engine → LangGraph policy reasoning (RAG)</div>
          </div>
        </div>
      </Card>
    );
  }

  if (ar.status === "error") {
    return (
      <Card className="border-destructive/30 p-6">
        <SectionHeading icon={<AlertTriangle className="h-4 w-4" />} title="Analysis could not complete" />
        <p className="mt-3 rounded-xl border border-destructive/30 bg-destructive/5 p-4 text-sm text-destructive">
          {ar.error || "Unknown analysis error."}
        </p>
      </Card>
    );
  }

  const fraud = ar.fraud_result || {};
  const fa = fraud.fraud_analysis || {};
  const ta = fraud.trust_analysis || {};
  const risk = Number(fa.fraud_risk_score);
  const trust = Number(ta.overall_trust_score);

  const fraudCards = [
    ["External Verification", fraud.external_verification],
    ["Early Claim", fraud.early_claim_analysis],
    ["Non-Disclosure", fraud.non_disclosure_analysis],
    ["Conflict Resolution", fraud.conflict_resolution],
    ["Graph / Rings", fraud.graph_analysis],
  ].filter(([, v]) => v && Object.keys(v).length) as [string, any][];

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      {/* Fraud */}
      <Card className="p-5 md:p-6">
        <SectionHeading
          icon={<Radar className="h-4 w-4" />}
          title="Fraud & Risk Intelligence"
          subtitle="7 specialised agents · rings, anomalies, non-disclosure"
          right={fraud.final_recommendation && <Badge tone={decisionTone(fraud.final_recommendation)}>{titleCase(fraud.final_recommendation)}</Badge>}
        />
        <div className="mt-4 grid grid-cols-2 gap-3">
          <Metric label="Fraud risk" value={isFinite(risk) ? pct(risk) : "—"} tone={risk >= 0.7 ? "danger" : risk >= 0.35 ? "warning" : "success"} progress={isFinite(risk) ? risk * 100 : 0} />
          <Metric label="Trust score" value={isFinite(trust) ? pct(trust) : "—"} tone={trust >= 0.65 ? "success" : trust >= 0.4 ? "warning" : "danger"} progress={isFinite(trust) ? trust * 100 : 0} />
        </div>
        {fraud.escalation_required && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-warning/30 bg-warning/10 px-3 py-2 text-xs font-semibold text-warning">
            <ShieldAlert className="h-4 w-4" /> Human escalation recommended
          </div>
        )}
        {fraudCards.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-2">
            {fraudCards.map(([label, v]) => (
              <span key={label} className="rounded-lg border border-border bg-muted/40 px-2.5 py-1 text-[11px]">
                <span className="font-semibold">{label}</span>
                {v.recommended_action && <span className="text-muted-foreground"> · {titleCase(v.recommended_action)}</span>}
              </span>
            ))}
          </div>
        )}
        <Expandable label="Full fraud package JSON" data={fraud} />
      </Card>

      {/* Policy */}
      <Card className="p-5 md:p-6">
        <SectionHeading
          icon={<BookOpenCheck className="h-4 w-4" />}
          title="Policy Reasoning & Decision"
          subtitle="RAG clause retrieval · waiting period · exclusions"
          right={ar.policy_final_status && <Badge tone={decisionTone(ar.policy_final_status)}>{titleCase(ar.policy_final_status)}</Badge>}
        />
        {ar.policy_error ? (
          <div className="mt-4 rounded-xl border border-warning/30 bg-warning/10 p-4">
            <div className="flex items-center gap-2 text-sm font-bold text-warning">
              <TriangleAlert className="h-4 w-4" /> Policy dependency unavailable
            </div>
            <p className="mt-1.5 text-xs text-warning/90">{ar.policy_error}</p>
            {ar.meta?.policy_provider && (
              <p className="mt-2 text-[11px] text-muted-foreground">Provider: {ar.meta.policy_provider}</p>
            )}
          </div>
        ) : (
          <>
            {ar.detailed_summary && (
              <p className="mt-4 whitespace-pre-wrap rounded-xl border border-border bg-muted/30 p-3 text-xs leading-relaxed text-foreground/80">
                {ar.detailed_summary}
              </p>
            )}
            <PolicyCitations report={ar.policy_decision_report} />
            <Expandable label="Full policy decision report" data={ar.policy_decision_report} />
          </>
        )}
        {ar.meta?.policy_provider && !ar.policy_error && (
          <p className="mt-3 text-[11px] text-muted-foreground">Provider: {ar.meta.policy_provider}</p>
        )}
      </Card>
    </div>
  );
}

function Metric({ label, value, tone, progress }: { label: string; value: string; tone: any; progress: number }) {
  return (
    <div className="rounded-xl border border-border bg-muted/20 p-3">
      <div className="flex items-baseline justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">{label}</span>
        <span className="font-display text-lg font-extrabold">{value}</span>
      </div>
      <ProgressBar className="mt-2" value={progress} tone={tone} />
    </div>
  );
}

function PolicyCitations({ report }: { report: any }) {
  if (!report || typeof report !== "object") return null;
  const cites: string[] = [];
  const walk = (o: any) => {
    if (Array.isArray(o)) o.forEach(walk);
    else if (o && typeof o === "object") {
      for (const [k, v] of Object.entries(o)) {
        if (/citation|clause|reference/i.test(k) && (typeof v === "string" || Array.isArray(v))) {
          ([] as any[]).concat(v).forEach((x) => typeof x === "string" && cites.push(x));
        } else walk(v);
      }
    }
  };
  walk(report);
  if (!cites.length) return null;
  return (
    <div className="mt-3 space-y-1.5">
      {cites.slice(0, 4).map((c, i) => (
        <div key={i} className="flex gap-2 rounded-lg border border-border bg-muted/20 p-2 text-[11px] text-muted-foreground">
          <Quote className="h-3.5 w-3.5 shrink-0 text-brand" /> <span className="line-clamp-2">{c}</span>
        </div>
      ))}
    </div>
  );
}

function Expandable({ label, data }: { label: string; data: any }) {
  const [open, setOpen] = useState(false);
  if (!data || (typeof data === "object" && !Object.keys(data).length)) return null;
  return (
    <div className="mt-3">
      <button onClick={() => setOpen((o) => !o)} className="text-xs font-semibold text-brand hover:underline">
        {open ? "Hide" : label}
      </button>
      {open && <JsonBlock className="mt-2" data={data} />}
    </div>
  );
}

/* ── Face verification (final section) ────────────────────────────────────── */
export function FacePanel({ batch }: { batch?: Batch | null }) {
  const f = batch?.face_verification;
  if (!f || !f.enabled || f.status === "skipped" || f.status === "disabled") return null;
  const previews = (f.document_results || []).filter((d: any) => d.face_preview);

  return (
    <Card className="p-5 md:p-6">
      <SectionHeading
        icon={<ScanFace className="h-4 w-4" />}
        title="Face Verification"
        subtitle="Claimant photo matched against photo-ID documents"
        right={<Badge tone={statusTone(f.status === "dependency_missing" ? "warning" : f.decision)}>{titleCase(f.decision || f.status)}</Badge>}
      />
      {f.status === "dependency_missing" ? (
        <div className="mt-4 rounded-xl border border-warning/30 bg-warning/10 p-4 text-xs text-warning">
          Face model dependency missing — routed to manual review (pipeline not blocked).
          {f.error && <div className="mt-1 text-warning/80">{String(f.error).slice(0, 200)}</div>}
        </div>
      ) : (
        <>
          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Mini label="Confidence" value={f.overall_confidence != null ? `${f.overall_confidence}%` : "—"} />
            <Mini label="Model" value={f.model || "Facenet512"} />
            <Mini label="Detector" value={f.detector_backend || "retinaface"} />
            <Mini label="Flags" value={(f.review_flags?.length || 0).toString()} />
          </div>
          {previews.length > 0 && (
            <div className="mt-4 grid grid-cols-3 gap-3 sm:grid-cols-6">
              {previews.map((d: any, i: number) => (
                <div key={i} className="overflow-hidden rounded-xl border border-border">
                  <img src={d.face_preview} alt={d.doc_type} className="aspect-square w-full object-cover" />
                  <div className="truncate bg-muted/40 px-2 py-1 text-[10px] font-semibold text-muted-foreground">{titleCase(d.label || d.doc_type)}</div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </Card>
  );
}

function Mini({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-border bg-muted/20 p-3">
      <div className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">{label}</div>
      <div className="mt-0.5 truncate text-sm font-bold">{value}</div>
    </div>
  );
}

/* ── Explainability report download ───────────────────────────────────────── */
export function ReportButton({ batchId, disabled }: { batchId?: string; disabled?: boolean }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const download = async () => {
    if (!batchId) return;
    setBusy(true); setErr(null);
    try {
      const res = await fetch(`/v1/claims/pipeline/${batchId}/report.pdf`);
      if (!res.ok) {
        const t = await res.json().catch(() => ({ detail: `Server ${res.status}` }));
        throw new Error(t.detail || `Server ${res.status}`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = `CLAIMOS_Report_${batchId.slice(0, 8)}.pdf`;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
    } catch (e: any) {
      setErr(e.message || "Could not generate report");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col items-end gap-1">
      <button
        onClick={download}
        disabled={disabled || busy || !batchId}
        className={cn("btn-brand inline-flex items-center gap-2 rounded-xl px-5 py-2.5 text-sm", (disabled || !batchId) && "opacity-50")}
      >
        {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileDown className="h-4 w-4" />}
        Download Explainability Report
      </button>
      {err && <span className="text-[11px] text-destructive">{err}</span>}
    </div>
  );
}
