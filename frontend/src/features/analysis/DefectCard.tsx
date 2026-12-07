import type { DefectResult, SeverityLabel } from "../../api/types";
import { SEVERITY_LABELS } from "../../api/types";
import { Badge, type Tone } from "../../components/ui/Badge";
import { ProbabilityBar } from "../../components/ui/ProbabilityBar";
import { DEFECT_NAMES, SEVERITY_NAMES, percent } from "../../lib/format";
import { EvidenceRange } from "./EvidenceRange";
import { SensitivityTable } from "./SensitivityTable";

const SEVERITY_TONE: Record<SeverityLabel, Tone> = {
  none: "neutral",
  mild: "warn",
  moderate: "alert",
  severe: "alert",
};
const SEVERITY_BAR: Record<SeverityLabel, string> = {
  none: "bg-sev-none",
  mild: "bg-sev-mild",
  moderate: "bg-sev-moderate",
  severe: "bg-sev-severe",
};

/** `caution`: an image-specific reason to read this card's presence result as uncertain (shown, never hidden). */
export function DefectCard({ defect, caution }: { defect: DefectResult; caution?: string }) {
  const name = DEFECT_NAMES[defect.type];
  const { presence, severity, agreement } = defect;
  return (
    <article
      className={`flex flex-col overflow-hidden rounded-xl border bg-surface shadow-xs ${
        agreement.consistent ? (presence.detected ? "border-alert/30" : "border-line") : "border-warn/50"
      }`}
      aria-label={name}
      data-testid={`defect-${defect.type}`}
    >
      {presence.detected ? <div className="h-1 bg-alert" aria-hidden="true" /> : null}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-3">
        <h3 className="text-sm font-semibold text-ink">{name}</h3>
        <div className="flex flex-wrap gap-1.5">
          <Badge tone={presence.detected ? "alert" : "ok"}>
            {presence.detected ? "Detected" : "Not detected"}
          </Badge>
          <Badge tone={SEVERITY_TONE[severity.label]}>Severity: {SEVERITY_NAMES[severity.label]}</Badge>
          {!agreement.consistent ? <Badge tone="warn">Models disagree</Badge> : null}
          {caution ? <Badge tone="warn">Uncertain</Badge> : null}
        </div>
      </header>

      <div className="space-y-4 px-4 py-4">
        <div>
          <p className="mb-2 text-xs font-medium tracking-wide text-muted uppercase">
            Presence · ML model, calibrated ({presence.calibration_method})
          </p>
          <ProbabilityBar
            label="Probability"
            value={presence.probability}
            threshold={presence.threshold}
            highlighted
            colorClass={presence.detected ? "bg-alert" : "bg-ok"}
          />
          <p className="mt-1 text-xs text-muted">
            Detected when the probability reaches the frozen threshold of {percent(presence.threshold)}.
          </p>
          {caution ? (
            <p className="mt-2 rounded-md border border-warn/40 bg-warn/5 px-2 py-1.5 text-xs text-ink">
              {caution}
            </p>
          ) : null}
        </div>

        <div>
          <p className="mb-2 text-xs font-medium tracking-wide text-muted uppercase">
            Severity · separate ML model, uncalibrated scores
          </p>
          <div className="space-y-1.5">
            {SEVERITY_LABELS.map((label) => (
              <ProbabilityBar
                key={label}
                label={SEVERITY_NAMES[label]}
                value={severity.probabilities[label]}
                highlighted={label === severity.label}
                colorClass={SEVERITY_BAR[label]}
              />
            ))}
          </div>
          <p className="mt-1 text-xs text-muted">
            The highest score is the predicted level. These scores are not calibrated probabilities.
          </p>
        </div>

        {!agreement.consistent ? (
          <div
            role="note"
            className="rounded-lg border border-warn/40 bg-warn-soft px-3 py-2 text-sm text-ink"
          >
            <p className="font-semibold text-warn">Presence and severity disagree</p>
            <p className="mt-0.5">{agreement.message}</p>
          </div>
        ) : null}

        <details className="group">
          <summary className="cursor-pointer text-sm font-medium text-accent">
            Measured evidence ({defect.evidence.length} feature{defect.evidence.length === 1 ? "" : "s"})
          </summary>
          <div className="mt-3 space-y-2">
            <p className="text-xs text-muted">
              Measurements of this image compared with the training data. The features are those the model
              relied on most for this defect overall; the comparison is context, not proof of the defect.
            </p>
            {defect.evidence.map((item) => (
              <EvidenceRange key={item.feature} item={item} defectName={name} />
            ))}
          </div>
        </details>

        {defect.sensitivity ? (
          <details>
            <summary className="cursor-pointer text-sm font-medium text-accent">
              Sensitivity to the evidence
            </summary>
            <div className="mt-3">
              <SensitivityTable sensitivity={defect.sensitivity} probability={presence.probability} />
            </div>
          </details>
        ) : null}

        <details>
          <summary className="cursor-pointer text-sm font-medium text-accent">Known limitations</summary>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-muted">
            {defect.limitations.map((text) => (
              <li key={text}>{text}</li>
            ))}
          </ul>
        </details>
      </div>
    </article>
  );
}
