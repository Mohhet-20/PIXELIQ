import { percent } from "../../lib/format";

interface ProbabilityBarProps {
  label: string;
  value: number;
  /** Optional decision threshold drawn as a marker. */
  threshold?: number;
  highlighted?: boolean;
  colorClass?: string;
}

/** A horizontal bar for a value in [0, 1], labelled with its exact percentage (the bar is never the only cue). */
export function ProbabilityBar({
  label,
  value,
  threshold,
  highlighted = false,
  colorClass = "bg-accent",
}: ProbabilityBarProps) {
  const clamped = Math.min(1, Math.max(0, value));
  return (
    <div className="grid grid-cols-[minmax(6rem,9rem)_1fr_3.75rem] items-center gap-3 text-sm">
      <span className={highlighted ? "font-semibold text-ink" : "text-muted"}>{label}</span>
      <div
        className="relative h-2.5 rounded-full bg-canvas ring-1 ring-line ring-inset"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={Number(clamped.toFixed(4))}
        aria-valuetext={percent(clamped)}
      >
        <div
          className={`h-full rounded-full ${highlighted ? colorClass : "bg-faint/60"}`}
          style={{ width: `${clamped * 100}%` }}
        />
        {threshold !== undefined ? (
          <div
            className="absolute -top-1 h-4.5 w-0.5 bg-ink"
            style={{ left: `calc(${threshold * 100}% - 1px)` }}
            title={`Decision threshold ${percent(threshold)}`}
            aria-hidden="true"
          />
        ) : null}
      </div>
      <span className={`tabular text-right ${highlighted ? "font-semibold text-ink" : "text-muted"}`}>
        {percent(clamped)}
      </span>
    </div>
  );
}
