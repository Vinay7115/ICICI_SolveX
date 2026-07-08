import { RadialBarChart, RadialBar, PolarAngleAxis } from "recharts";
import { FileCheck2, ScanLine, GitCompareArrows, Gauge, Radar, BookOpenCheck } from "lucide-react";
import { Batch, deriveKpis, decisionTone, pct, titleCase } from "../lib/pipeline";
import { Stat, Badge, cn } from "./ui";

function Gauge100({ value, tone }: { value: number; tone: string }) {
  const color =
    tone === "success" ? "hsl(var(--success))" :
    tone === "danger" ? "hsl(var(--destructive))" :
    tone === "warning" ? "hsl(var(--warning))" : "hsl(var(--brand))";
  const data = [{ value: Math.max(0, Math.min(100, value)) }];
  return (
    <div className="relative grid place-items-center" style={{ width: 84, height: 84 }}>
      <RadialBarChart
        width={84} height={84} cx="50%" cy="50%" innerRadius={30} outerRadius={42}
        barSize={8} data={data} startAngle={90} endAngle={-270}
      >
        <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
        <RadialBar background={{ fill: "hsl(var(--muted))" }} dataKey="value" cornerRadius={8} fill={color} angleAxisId={0} />
      </RadialBarChart>
      <span className="absolute font-display text-sm font-extrabold">{Math.round(value)}</span>
    </div>
  );
}

export function Kpis({ batch }: { batch?: Batch | null }) {
  const k = deriveKpis(batch);
  const trustPct = k.trustScore != null ? k.trustScore * 100 : null;
  const riskPct = k.fraudRisk != null ? k.fraudRisk * 100 : null;

  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 xl:grid-cols-6">
      <Stat
        label="Documents"
        value={`${k.docsSuccess}/${k.docsTotal}`}
        sub={k.docsFailed ? `${k.docsFailed} need review` : "all clear"}
        tone={k.docsFailed ? "warning" : "success"}
        icon={<FileCheck2 className="h-4 w-4" />}
      />
      <Stat
        label="OCR Confidence"
        value={k.avgOcrConfidence != null ? pct(k.avgOcrConfidence) : "—"}
        sub="avg across docs"
        tone={(k.avgOcrConfidence ?? 0) >= 80 ? "success" : (k.avgOcrConfidence ?? 0) >= 50 ? "warning" : "muted"}
        icon={<ScanLine className="h-4 w-4" />}
      />
      <Stat
        label="Cross-Doc Match"
        value={k.crossMatchScore != null ? pct(k.crossMatchScore) : "—"}
        sub={`${k.crossMismatches} mismatch${k.crossMismatches === 1 ? "" : "es"}`}
        tone={k.crossMismatches > 0 ? "danger" : k.crossMatchScore != null ? "success" : "muted"}
        icon={<GitCompareArrows className="h-4 w-4" />}
      />

      {/* Gauge cards */}
      <div className="surface relative col-span-1 flex items-center gap-3 overflow-hidden p-4">
        <Gauge100 value={trustPct ?? 0} tone={(trustPct ?? 0) >= 65 ? "success" : (trustPct ?? 0) >= 40 ? "warning" : "danger"} />
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Trust Score</div>
          <div className="font-display text-xl font-extrabold">{trustPct != null ? pct(trustPct) : "—"}</div>
          <div className="mt-0.5 flex items-center gap-1 text-[11px] text-muted-foreground"><Gauge className="h-3 w-3" /> governance</div>
        </div>
      </div>
      <div className="surface relative col-span-1 flex items-center gap-3 overflow-hidden p-4">
        <Gauge100 value={riskPct ?? 0} tone={(riskPct ?? 0) >= 70 ? "danger" : (riskPct ?? 0) >= 35 ? "warning" : "success"} />
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Fraud Risk</div>
          <div className="font-display text-xl font-extrabold">{riskPct != null ? pct(riskPct) : "—"}</div>
          <div className="mt-0.5 flex items-center gap-1 text-[11px] text-muted-foreground"><Radar className="h-3 w-3" /> 7-agent engine</div>
        </div>
      </div>

      <div className="surface relative col-span-2 flex items-center justify-between overflow-hidden p-4 lg:col-span-1">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">Policy Decision</div>
          <div className="mt-1.5">
            {k.policyStatus ? (
              <Badge tone={decisionTone(k.policyStatus)}>{titleCase(k.policyStatus)}</Badge>
            ) : (
              <span className="text-sm text-muted-foreground">pending</span>
            )}
          </div>
          {k.fraudRecommendation && (
            <div className={cn("mt-1.5 text-[11px] font-semibold")}>
              <span className="text-muted-foreground">fraud:</span> {titleCase(k.fraudRecommendation)}
            </div>
          )}
        </div>
        <BookOpenCheck className="h-5 w-5 text-muted-foreground/60" />
      </div>
    </div>
  );
}
