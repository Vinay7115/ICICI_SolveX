import { useState } from "react";
import { GitCompareArrows, FileText, ChevronDown, CheckCircle2, XCircle, CircleAlert, CircleHelp } from "lucide-react";
import { Batch, statusTone, titleCase, pct } from "../lib/pipeline";
import { Card, SectionHeading, Badge, JsonBlock, cn } from "./ui";

const STATUS_ICON: Record<string, JSX.Element> = {
  match: <CheckCircle2 className="h-4 w-4 text-success" />,
  mismatch: <XCircle className="h-4 w-4 text-destructive" />,
  missing: <CircleHelp className="h-4 w-4 text-muted-foreground" />,
  insufficient_evidence: <CircleAlert className="h-4 w-4 text-warning" />,
};

export function CrossDocEvidence({ batch }: { batch?: Batch | null }) {
  const cdv = batch?.cross_document_verification;
  const [showAll, setShowAll] = useState(false);
  if (!cdv) return null;

  const results: any[] = cdv.field_results || [];
  const decisive = results.filter((r) => ["match", "mismatch"].includes(r.status));
  const others = results.filter((r) => !["match", "mismatch"].includes(r.status));
  const rows = showAll ? results : decisive;

  const skipped = cdv.status === "skipped" || cdv.status === "no_comparison";

  return (
    <Card className="p-5 md:p-6">
      <SectionHeading
        icon={<GitCompareArrows className="h-4 w-4" />}
        title="Cross-Document Verification"
        subtitle="Same fields compared across documents via a canonical map"
        right={
          <div className="flex items-center gap-2">
            {cdv.overall_match_score != null && (
              <span className="rounded-full border border-border bg-muted/50 px-3 py-1 text-xs font-bold">
                {pct(cdv.overall_match_score)} match
              </span>
            )}
            <Badge tone={statusTone(cdv.decision)}>{titleCase(cdv.decision || cdv.status)}</Badge>
          </div>
        }
      />

      {skipped ? (
        <p className="mt-4 rounded-xl border border-border bg-muted/30 p-4 text-sm text-muted-foreground">
          {cdv.reason || "No comparable identity documents in this batch yet."}
        </p>
      ) : (
        <>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-border text-[11px] uppercase tracking-wider text-muted-foreground">
                  <th className="py-2 pr-3 font-semibold">Field</th>
                  <th className="px-3 py-2 font-semibold">Status</th>
                  <th className="px-3 py-2 font-semibold">Documents &amp; values</th>
                </tr>
              </thead>
              <tbody>
                {rows.length === 0 && (
                  <tr><td colSpan={3} className="py-4 text-sm text-muted-foreground">No decisive comparisons yet.</td></tr>
                )}
                {rows.map((r) => (
                  <tr key={r.field_id} className="border-b border-border/60 align-top">
                    <td className="py-3 pr-3">
                      <div className="font-semibold">{r.field_label || titleCase(r.field_id)}</div>
                      <div className="text-[11px] text-muted-foreground">{r.field_id}</div>
                    </td>
                    <td className="px-3 py-3">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                        {STATUS_ICON[r.status] || <CircleHelp className="h-4 w-4" />}
                        {titleCase(r.status)}
                      </span>
                    </td>
                    <td className="px-3 py-3">
                      <div className="flex flex-col gap-1">
                        {(r.evidence || []).map((e: any, i: number) => (
                          <div key={i} className="flex flex-wrap items-center gap-1.5 text-xs">
                            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                              {titleCase(e.doc_type)}
                            </span>
                            <span className="font-medium">{String(e.value)}</span>
                            {e.normalized_value && e.normalized_value !== String(e.value).toLowerCase() && (
                              <span className="text-[10px] text-muted-foreground">→ {e.normalized_value}</span>
                            )}
                            {e.confidence_score != null && (
                              <span className="text-[10px] text-muted-foreground">· {pct(e.confidence_score)}</span>
                            )}
                          </div>
                        ))}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {others.length > 0 && (
            <button
              onClick={() => setShowAll((s) => !s)}
              className="mt-3 text-xs font-semibold text-brand hover:underline"
            >
              {showAll ? "Hide" : `Show ${others.length} fields with insufficient evidence`}
            </button>
          )}
        </>
      )}
    </Card>
  );
}

export function DocumentResults({ batch }: { batch?: Batch | null }) {
  const docs = (batch?.docs || []).filter((d) => d.result && !d.result.face_only);
  if (!docs.length) return null;
  return (
    <Card className="p-5 md:p-6">
      <SectionHeading
        icon={<FileText className="h-4 w-4" />}
        title="Extracted Documents"
        subtitle="Raw OCR + structured JSON (original four-key extraction preserved)"
      />
      <div className="mt-4 flex flex-col gap-3">
        {docs.map((d) => (
          <DocRow key={d.doc_id} doc={d} />
        ))}
      </div>
    </Card>
  );
}

function DocRow({ doc }: { doc: any }) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<"json" | "ocr">("json");
  const ed = doc.result?.extracted_data;
  const ocr = (doc.result?.pages || []).map((p: any) => p.raw_text).filter(Boolean).join("\n\n");
  const low = ed?.LowConfidenceFields?.length || 0;

  return (
    <div className="overflow-hidden rounded-xl border border-border">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-3 bg-muted/30 px-4 py-3 text-left transition-colors hover:bg-muted/50"
      >
        <div className="flex min-w-0 items-center gap-3">
          <FileText className="h-4 w-4 shrink-0 text-brand" />
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold">{titleCase(doc.doc_type)}</div>
            <div className="truncate text-[11px] text-muted-foreground">{doc.result?.filename || doc.doc_id}</div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {low > 0 && <Badge tone="warning">{low} low-conf</Badge>}
          <Badge tone={statusTone(doc.status)}>{titleCase(doc.status)}</Badge>
          <ChevronDown className={cn("h-4 w-4 text-muted-foreground transition-transform", open && "rotate-180")} />
        </div>
      </button>
      {open && (
        <div className="border-t border-border p-4">
          <div className="mb-3 flex gap-1.5">
            {(["json", "ocr"] as const).map((t) => (
              <button
                key={t}
                onClick={() => setTab(t)}
                className={cn(
                  "rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors",
                  tab === t ? "bg-brand/10 text-brand" : "text-muted-foreground hover:text-foreground"
                )}
              >
                {t === "json" ? "Structured JSON" : "Raw OCR"}
              </button>
            ))}
          </div>
          {tab === "json" ? (
            ed ? <JsonBlock data={ed} /> : <p className="text-sm text-muted-foreground">No structured data.</p>
          ) : (
            <pre className="max-h-[340px] overflow-auto whitespace-pre-wrap rounded-xl border border-border bg-muted/40 p-4 font-mono text-[11px] leading-relaxed text-foreground/80">
              {ocr || "No OCR text."}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
