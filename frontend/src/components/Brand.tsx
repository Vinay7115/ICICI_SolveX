import { ShieldCheck, Sparkles } from "lucide-react";
import { ThemeToggle } from "../lib/theme";

export function Logo({ size = 40 }: { size?: number }) {
  return (
    <div
      className="grid place-items-center rounded-2xl bg-brand-gradient text-white shadow-brand"
      style={{ width: size, height: size }}
    >
      <ShieldCheck style={{ width: size * 0.55, height: size * 0.55 }} strokeWidth={2.4} />
    </div>
  );
}

export function BrandHeader({ stepLabel }: { stepLabel?: string }) {
  return (
    <header className="sticky top-0 z-50 border-b border-border/80 glass">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 md:px-8">
        <div className="flex items-center gap-3">
          <Logo />
          <div className="leading-tight">
            <div className="flex items-center gap-2">
              <span className="font-display text-lg font-extrabold tracking-tight">CLAIMOS</span>
              <span className="gradient-text font-display text-lg font-extrabold tracking-tight">AI</span>
            </div>
            <span className="text-[10px] font-semibold uppercase tracking-[0.18em] text-muted-foreground">
              ICICI Prudential · Claim Intelligence
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {stepLabel && (
            <span className="hidden items-center gap-1.5 rounded-full border border-brand/25 bg-brand/10 px-3 py-1.5 text-[11px] font-bold text-brand sm:inline-flex">
              <Sparkles className="h-3.5 w-3.5" />
              {stepLabel}
            </span>
          )}
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="hidden rounded-xl border border-border bg-card px-3 py-2 text-xs font-semibold text-muted-foreground transition-colors hover:text-brand md:inline-block"
          >
            API
          </a>
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
