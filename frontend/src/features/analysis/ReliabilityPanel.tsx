import type { Reliability, ReliabilityStatus } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { Section } from "../../components/ui/Section";
import { RELIABILITY_NAMES, measurement, percent } from "../../lib/format";
import { RELIABILITY_TONE } from "../../lib/tones";

const EXPLANATION: Record<ReliabilityStatus, string> = {
  supported:
    "The measurements fall within the ranges seen in training and no unsupported input condition was found. " +
    "This does not guarantee a correct result.",
  limited:
    "The image has properties no (or almost no) training image had. The predictions are shown, but they are " +
    "less trustworthy than usual.",
  out_of_distribution:
    "Many measurements fall outside the ranges seen in training. The image is unlike the training data; treat " +
    "the predictions below as unsupported.",
};

export function ReliabilityPanel({ reliability }: { reliability: Reliability }) {
  const outside = reliability.features_outside_training_range;
  return (
    <Section
      id="reliability"
      title="Reliability"
      source={
        "Comparison with the training data (feature ranges and input conditions). A rule, not a probability; " +
        "how well it catches wrong predictions has not been measured."
      }
    >
      <div className="space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <Badge tone={RELIABILITY_TONE[reliability.status]}>{RELIABILITY_NAMES[reliability.status]}</Badge>
          <p className="text-sm text-ink">{EXPLANATION[reliability.status]}</p>
        </div>

        <p className="text-sm text-muted">
          <span className="tabular font-semibold text-ink">{outside.length}</span> of 60 measurements are
          outside the training range (0.5th–99.5th percentile). The image is marked out of distribution at{" "}
          <span className="tabular font-semibold text-ink">{reliability.out_of_distribution_threshold}</span>{" "}
          or more; that rule flags {percent(reliability.validation_flag_rate)} of validation images.
        </p>

        {reliability.conditions.length > 0 ? (
          <ul className="space-y-2">
            {reliability.conditions.map((condition) => (
              <li key={condition.code} className="flex gap-2 text-sm">
                <Badge tone={condition.level === "warning" ? "warn" : "neutral"}>
                  {condition.level === "warning" ? "Warning" : "Note"}
                </Badge>
                <span className="text-ink">{condition.message}</span>
              </li>
            ))}
          </ul>
        ) : null}

        {outside.length > 0 ? (
          <details>
            <summary className="cursor-pointer text-sm font-medium text-accent">
              Measurements outside the training range
            </summary>
            <table className="mt-2 w-full text-left text-xs">
              <thead className="text-muted">
                <tr>
                  <th className="py-1 font-medium">Feature</th>
                  <th className="py-1 text-right font-medium">Value</th>
                  <th className="py-1 text-right font-medium">Training range</th>
                </tr>
              </thead>
              <tbody>
                {outside.map((feature) => (
                  <tr key={feature.name} className="border-t border-line">
                    <td className="py-1 font-mono">{feature.name}</td>
                    <td className="tabular py-1 text-right">
                      {measurement(feature.value)} ({feature.direction})
                    </td>
                    <td className="tabular py-1 text-right">
                      {measurement(feature.low)} – {measurement(feature.high)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        ) : null}

        <ul className="list-disc space-y-1 pl-5 text-xs text-muted">
          {reliability.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </div>
    </Section>
  );
}
