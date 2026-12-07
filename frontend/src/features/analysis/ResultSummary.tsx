import type { AnalysisResult, QualityClass, ReliabilityStatus } from "../../api/types";
import { Icon, type IconName } from "../../components/ui/Icon";
import {
  DEFECT_NAMES,
  QUALITY_NAMES,
  RELIABILITY_NAMES,
  SEVERITY_NAMES,
  percent,
  qualityScore,
} from "../../lib/format";

const CLASS_STYLE: Record<QualityClass, { stripe: string; text: string; icon: IconName }> = {
  ACCEPTABLE: { stripe: "bg-ok", text: "text-ok", icon: "check" },
  DEGRADED: { stripe: "bg-sev-mild", text: "text-warn", icon: "warning" },
  DEFECTIVE: { stripe: "bg-alert", text: "text-alert", icon: "warning" },
};

const RELIABILITY_STYLE: Record<
  ReliabilityStatus,
  { box: string; text: string; icon: IconName; line: string }
> = {
  supported: {
    box: "border-line bg-canvas/60",
    text: "text-ok",
    icon: "check",
    line: "The image resembles the training data. That makes the result usable, not certainly correct.",
  },
  limited: {
    box: "border-warn/40 bg-warn-soft",
    text: "text-warn",
    icon: "warning",
    line: "Some properties of this image were rare or absent in training. Read the result with extra caution.",
  },
  out_of_distribution: {
    box: "border-ood/40 bg-ood-soft",
    text: "text-ood",
    icon: "warning",
    line: "This image is unlike the training data. The predictions below are unsupported.",
  },
};

const SECTIONS = [
  { href: "#defects", label: "Defects" },
  { href: "#reliability", label: "Reliability" },
  { href: "#regional", label: "Regional map", regional: true },
  { href: "#measurements", label: "Measurements" },
  { href: "#model", label: "Model" },
];

/**
 * The verdict first: overall class and score, what was detected, and how far to trust it. Every figure here is
 * repeated, with its source, in the sections below; nothing is computed that the API did not return.
 */
export function ResultSummary({ result }: { result: AnalysisResult }) {
  const { quality, reliability, summary, defects } = result;
  const style = CLASS_STYLE[quality.predicted_class];
  const trust = RELIABILITY_STYLE[reliability.status];
  const detected = defects.filter((d) => d.presence.detected);
  const disagreements = summary.disagreements.length;

  return (
    <section
      aria-labelledby={`summary-${result.id}`}
      className="animate-enter overflow-hidden rounded-xl border border-line bg-surface shadow-sm"
      data-testid="result-summary"
    >
      <div className={`h-1 ${style.stripe}`} aria-hidden="true" />
      <div className="grid gap-6 px-5 py-5 sm:px-6 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        <div>
          <p className="text-xs font-medium tracking-wide text-muted uppercase">Overall quality</p>
          <h2
            id={`summary-${result.id}`}
            data-result-heading
            tabIndex={-1}
            className={`mt-1 flex items-center gap-2 text-2xl font-semibold tracking-tight focus:outline-none ${style.text}`}
          >
            <Icon name={style.icon} className="h-6 w-6 shrink-0" />
            {QUALITY_NAMES[quality.predicted_class]}
          </h2>
          <p className="mt-2 text-sm text-muted">
            <span className="tabular text-3xl font-semibold tracking-tight text-ink">
              {qualityScore(quality.score)}
            </span>{" "}
            / 100 score
          </p>
          <p className="mt-1 text-xs leading-5 text-muted">
            Classifier probability {percent(quality.probabilities[quality.predicted_class])}, calibrated on
            synthetic validation images
          </p>
        </div>

        <div className="space-y-4">
          <div>
            <h3 className="text-xs font-medium tracking-wide text-muted uppercase">
              {detected.length === 0
                ? "No defect detected"
                : `${String(detected.length)} of ${String(defects.length)} defects detected`}
            </h3>
            {detected.length > 0 ? (
              <ul className="mt-2 flex flex-wrap gap-2" aria-label="Detected defects">
                {detected.map((d) => (
                  <li
                    key={d.type}
                    className="rounded-lg border border-alert/25 bg-alert-soft px-2.5 py-1 text-sm text-ink"
                  >
                    <span className="font-semibold">{DEFECT_NAMES[d.type]}</span>
                    <span className="text-muted">
                      {" "}
                      · {percent(d.presence.probability)} · severity{" "}
                      {SEVERITY_NAMES[d.severity.label].toLowerCase()}
                    </span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-sm text-ink">
                All six presence probabilities are below their thresholds. A defect can still be missed.
              </p>
            )}
            {disagreements > 0 ? (
              <p className="mt-2 flex items-center gap-1.5 text-xs text-warn">
                <Icon name="info" className="h-4 w-4 shrink-0" />
                Presence and severity models disagree on {disagreements} defect
                {disagreements === 1 ? "" : "s"}.
              </p>
            ) : null}
          </div>

          <div className={`rounded-lg border px-3 py-2.5 ${trust.box}`}>
            <p className={`flex items-center gap-1.5 text-sm font-semibold ${trust.text}`}>
              <Icon name={trust.icon} className="h-4 w-4 shrink-0" />
              {RELIABILITY_NAMES[reliability.status]}
              {reliability.conditions.length > 0
                ? ` · ${String(reliability.conditions.length)} input condition${reliability.conditions.length === 1 ? "" : "s"}`
                : ""}
            </p>
            <p className="mt-0.5 text-sm text-ink">{trust.line}</p>
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-3 border-t border-line bg-canvas/50 px-5 py-3 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <p className="max-w-2xl text-xs leading-5 text-muted">
          Probabilities are model outputs, not guarantees. They were calibrated on synthetic degradations;
          accuracy on real photographs has not been measured.
        </p>
        <nav aria-label="Result sections">
          <ul className="flex flex-wrap gap-x-1 gap-y-1 text-sm">
            {SECTIONS.filter((s) => !s.regional || result.regions).map((s) => (
              <li key={s.href}>
                <a
                  href={s.href}
                  className="rounded-md px-2 py-1 font-medium text-accent transition-colors hover:bg-accent-soft"
                >
                  {s.label}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </div>
    </section>
  );
}
