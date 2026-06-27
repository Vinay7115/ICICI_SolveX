import {
  FileInput, ScanLine, Braces, ShieldCheck, ScanFace,
  Radar, BookOpenCheck, Gavel, Check, X, Loader2,
} from "lucide-react";
import { Batch, PHASES } from "../lib/pipeline";
import { Card, SectionHeading, cn } from "./ui";

const ICONS: Record<string, JSX.Element> = {
  intake: <FileInput className="h-4 w-4" />,
  ocr: <ScanLine className="h-4 w-4" />,
  extract: <Braces className="h-4 w-4" />,
  verify: <ShieldCheck className="h-4 w-4" />,
  face: <ScanFace className="h-4 w-4" />,
  fraud: <Radar className="h-4 w-4" />,
  policy: <BookOpenCheck className="h-4 w-4" />,
  decision: <Gavel className="h-4 w-4" />,
};

function nodeStyle(state: string) {
  switch (state) {
    case "done": return "border-success/40 bg-success/10 text-success";
    case "active": return "border-brand/50 bg-brand/10 text-brand animate-pulse-ring";
    case "error": return "border-destructive/40 bg-destructive/10 text-destructive";
    default: return "border-border bg-muted/40 text-muted-foreground";
  }
}

export function PipelineRail({ batch, processing }: { batch?: Batch | null; processing?: boolean }) {
  const states = PHASES.map((p) => ({ ...p, st: p.state(batch, processing) }));
  const doneCount = states.filter((s) => s.st === "done").length;
  const progress = Math.round((doneCount / states.length) * 100);

  return (
    <Card className="p-5 md:p-6">
      <SectionHeading
        icon={<Radar className="h-4 w-4" />}
        title="Autonomous Pipeline"
        subtitle="Eight phases — intake to explainable decision"
        right={
          <span className="rounded-full border border-border bg-muted/50 px-3 py-1 text-xs font-bold">
            {doneCount}/{states.length} phases · {progress}%
          </span>
        }
      />

      <div className="mt-5 grid grid-cols-2 gap-x-2 gap-y-5 sm:grid-cols-4 lg:grid-cols-8">
        {states.map((s, i) => (
          <div key={s.id} className="relative flex flex-col items-center text-center">
            {i < states.length - 1 && (
              <span className="absolute left-1/2 top-5 hidden h-[2px] w-full bg-border lg:block" />
            )}
            <div
              className={cn(
                "relative z-10 grid h-10 w-10 place-items-center rounded-xl border-2 transition-all",
                nodeStyle(s.st)
              )}
            >
              {s.st === "done" ? <Check className="h-4 w-4" />
                : s.st === "error" ? <X className="h-4 w-4" />
                : s.st === "active" ? <Loader2 className="h-4 w-4 animate-spin" />
                : ICONS[s.id]}
            </div>
            <div className="mt-2 text-[11px] font-bold leading-tight">{s.short}</div>
            <div className="mt-0.5 hidden text-[10px] leading-tight text-muted-foreground lg:block">{s.label}</div>
          </div>
        ))}
      </div>
    </Card>
  );
}
