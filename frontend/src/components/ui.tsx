import React from "react";
import { Tone, toneClasses } from "../lib/pipeline";

export function cn(...parts: (string | false | null | undefined)[]) {
  return parts.filter(Boolean).join(" ");
}

export function Card({ className = "", children }: { className?: string; children: React.ReactNode }) {
  return (
    <div className={cn("surface shadow-card animate-fade-in", className)}>{children}</div>
  );
}

export function SectionHeading({
  icon, title, subtitle, right,
}: { icon?: React.ReactNode; title: string; subtitle?: string; right?: React.ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="flex items-start gap-3">
        {icon && (
          <div className="mt-0.5 grid h-9 w-9 place-items-center rounded-xl bg-brand/10 text-brand">{icon}</div>
        )}
        <div>
          <h3 className="font-display text-base font-bold tracking-tight">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-muted-foreground">{subtitle}</p>}
        </div>
      </div>
      {right}
    </div>
  );
}

export function Badge({ tone = "muted", children, className = "" }: { tone?: Tone; children: React.ReactNode; className?: string }) {
  return <span className={cn("chip border", toneClasses[tone], className)}>{children}</span>;
}

export function Dot({ tone = "muted", pulse = false }: { tone?: Tone; pulse?: boolean }) {
  const color: Record<Tone, string> = {
    success: "bg-success", warning: "bg-warning", danger: "bg-destructive",
    info: "bg-info", muted: "bg-muted-foreground", brand: "bg-brand",
  };
  return (
    <span className="relative inline-flex h-2 w-2">
      {pulse && <span className={cn("absolute inline-flex h-full w-full animate-ping rounded-full opacity-60", color[tone])} />}
      <span className={cn("relative inline-flex h-2 w-2 rounded-full", color[tone])} />
    </span>
  );
}

export function ProgressBar({ value, tone = "brand", className = "" }: { value: number; tone?: Tone; className?: string }) {
  const fill: Record<Tone, string> = {
    success: "bg-success", warning: "bg-warning", danger: "bg-destructive",
    info: "bg-info", muted: "bg-muted-foreground", brand: "bg-gradient-to-r from-brand to-maroon",
  };
  return (
    <div className={cn("h-2 w-full overflow-hidden rounded-full bg-muted", className)}>
      <div className={cn("h-full rounded-full transition-all duration-700", fill[tone])} style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  );
}

export function JsonBlock({ data, className = "" }: { data: any; className?: string }) {
  return (
    <pre className={cn("max-h-[340px] overflow-auto rounded-xl border border-border bg-muted/40 p-4 font-mono text-[11px] leading-relaxed text-foreground/80", className)}>
      {JSON.stringify(data, null, 2)}
    </pre>
  );
}

export function Stat({
  label, value, sub, tone = "brand", icon,
}: { label: string; value: React.ReactNode; sub?: React.ReactNode; tone?: Tone; icon?: React.ReactNode }) {
  const ring: Record<Tone, string> = {
    success: "from-success/15", warning: "from-warning/15", danger: "from-destructive/15",
    info: "from-info/15", muted: "from-muted-foreground/10", brand: "from-brand/15",
  };
  return (
    <div className="surface relative overflow-hidden p-4">
      <div className={cn("pointer-events-none absolute -right-8 -top-10 h-24 w-24 rounded-full bg-gradient-to-br to-transparent blur-2xl", ring[tone])} />
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">{label}</span>
        {icon && <span className="text-muted-foreground/70">{icon}</span>}
      </div>
      <div className="mt-2 font-display text-2xl font-extrabold tracking-tight">{value}</div>
      {sub && <div className="mt-1 text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}
