import type { ReactNode } from "react";

export type Tone = "neutral" | "accent" | "ok" | "warn" | "alert" | "ood";

const TONES: Record<Tone, string> = {
  neutral: "bg-canvas text-muted ring-line",
  accent: "bg-accent-soft text-accent ring-accent/25",
  ok: "bg-ok-soft text-ok ring-ok/25",
  warn: "bg-warn-soft text-warn ring-warn/25",
  alert: "bg-alert-soft text-alert ring-alert/25",
  ood: "bg-ood-soft text-ood ring-ood/25",
};

export function Badge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold ring-1 ring-inset ${TONES[tone]}`}
    >
      {children}
    </span>
  );
}
