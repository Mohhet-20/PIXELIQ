import type { EvidenceItem } from "../../api/types";
import { measurement } from "../../lib/format";

function finite(values: (number | null | undefined)[]): number[] {
  return values.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
}

/** The measured value against the training distribution of this feature without and with the defect. */
export function EvidenceRange({ item, defectName }: { item: EvidenceItem; defectName: string }) {
  const without = item.train_without_defect;
  const withDefect = item.train_with_defect;
  const points = finite([item.value, without.p05, without.p95, withDefect.p05, withDefect.p95]);
  const positive = points.every((v) => v > 0);
  const lo = Math.min(...points);
  const hi = Math.max(...points);
  const useLog = positive && hi / lo > 50;
  const scale = (v: number) => {
    if (hi === lo) return 0.5;
    return useLog
      ? (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))
      : (v - lo) / (hi - lo);
  };
  const band = (p05?: number | null, p95?: number | null) =>
    typeof p05 === "number" && typeof p95 === "number"
      ? { left: `${scale(p05) * 100}%`, width: `${Math.max(0.5, (scale(p95) - scale(p05)) * 100)}%` }
      : null;
  const withoutBand = band(without.p05, without.p95);
  const withBand = band(withDefect.p05, withDefect.p95);
  const range = (p05?: number | null, p95?: number | null, p50?: number | null) =>
    typeof p05 === "number" && typeof p95 === "number" && typeof p50 === "number"
      ? `${measurement(p05)} – ${measurement(p95)} (median ${measurement(p50)})`
      : "no training images";

  return (
    <div className="rounded-lg border border-line px-3 py-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="font-mono text-xs font-semibold text-ink">{item.feature}</p>
        <p className="text-sm">
          <span className="text-muted">measured </span>
          <span className="tabular font-semibold text-ink">{measurement(item.value)}</span>
          <span className="text-xs text-muted"> {item.unit}</span>
        </p>
      </div>
      <p className="mt-1 text-xs text-muted">{item.description}</p>

      <div className="relative mt-3 h-7" aria-hidden="true">
        {withoutBand ? <div className="absolute top-1 h-2 rounded-sm bg-ok/35" style={withoutBand} /> : null}
        {withBand ? <div className="absolute top-4 h-2 rounded-sm bg-alert/35" style={withBand} /> : null}
        <div
          className="absolute top-0 h-7 w-0.5 bg-ink"
          style={{ left: `calc(${scale(item.value) * 100}% - 1px)` }}
        />
      </div>
      <dl className="mt-2 grid gap-x-4 gap-y-1 text-xs sm:grid-cols-2">
        <div>
          <dt className="inline text-muted">
            <span className="mr-1 inline-block h-2 w-3 rounded-sm bg-ok/35 align-middle" />
            Training images without {defectName.toLowerCase()} (5th–95th pct.):{" "}
          </dt>
          <dd className="tabular inline text-ink">{range(without.p05, without.p95, without.p50)}</dd>
        </div>
        <div>
          <dt className="inline text-muted">
            <span className="mr-1 inline-block h-2 w-3 rounded-sm bg-alert/35 align-middle" />
            With {defectName.toLowerCase()}:{" "}
          </dt>
          <dd className="tabular inline text-ink">{range(withDefect.p05, withDefect.p95, withDefect.p50)}</dd>
        </div>
        <div className="sm:col-span-2 text-muted">
          Model reliance on this feature for {defectName.toLowerCase()} (global, validation permutation
          importance): <span className="tabular text-ink">{item.global_importance.toFixed(3)}</span>
          {useLog ? " · axis is logarithmic" : ""}
        </div>
      </dl>
    </div>
  );
}
