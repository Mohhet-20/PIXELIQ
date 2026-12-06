import type { PresenceSensitivity, SensitivityChange } from "../../api/types";
import { measurement, percent, pointChange } from "../../lib/format";

function Row({ label, change }: { label: string; change: SensitivityChange }) {
  return (
    <tr className="border-t border-line align-top">
      <th scope="row" className="py-1 pr-2 text-left font-normal text-ink">
        {label}
      </th>
      <td className="tabular py-1 pr-2 text-muted">
        {change.values.length === 1
          ? `${measurement(change.values[0] ?? 0)} → ${measurement(change.reference_values[0] ?? 0)}`
          : "all of the above"}
      </td>
      <td className="tabular py-1 pr-2 text-ink">{percent(change.probability)}</td>
      <td className="tabular py-1 text-ink">
        {pointChange(change.change)}
        {change.detected ? " · detected" : " · not detected"}
      </td>
    </tr>
  );
}

export function SensitivityTable({
  sensitivity,
  probability,
}: {
  sensitivity: PresenceSensitivity;
  probability: number;
}) {
  return (
    <div className="space-y-2">
      <p className="text-xs text-muted">
        {sensitivity.method} Actual probability:{" "}
        <span className="tabular text-ink">{percent(probability)}</span>.
      </p>
      <table className="w-full text-xs">
        <caption className="sr-only">Presence probability with evidence measurements replaced</caption>
        <thead>
          <tr className="text-left text-muted">
            <th scope="col" className="py-1 pr-2 font-medium">
              Replaced
            </th>
            <th scope="col" className="py-1 pr-2 font-medium">
              Value → reference
            </th>
            <th scope="col" className="py-1 pr-2 font-medium">
              Probability
            </th>
            <th scope="col" className="py-1 font-medium">
              Change
            </th>
          </tr>
        </thead>
        <tbody>
          {sensitivity.single.map((change) => (
            <Row key={change.features.join(",")} label={change.features[0] ?? ""} change={change} />
          ))}
          {sensitivity.combined ? <Row label="All together" change={sensitivity.combined} /> : null}
        </tbody>
      </table>
      <p className="text-xs text-muted">{sensitivity.note}</p>
    </div>
  );
}
