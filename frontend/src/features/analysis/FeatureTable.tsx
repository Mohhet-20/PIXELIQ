import type { FeatureValue } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { Section } from "../../components/ui/Section";
import { measurement } from "../../lib/format";

export function FeatureTable({ features }: { features: FeatureValue[] }) {
  const families = [...new Set(features.map((f) => f.family))];
  return (
    <Section
      id="measurements"
      title="Measured image features"
      source="Deterministic measurements of the pixels (60 features, schema 1.0.0). No confidence applies."
    >
      <details>
        <summary className="cursor-pointer text-sm font-medium text-accent">
          Show all {features.length} measurements
        </summary>
        <div className="mt-3 space-y-5">
          {families.map((family) => (
            <table key={family} className="w-full text-left text-xs">
              <caption className="pb-1 text-left text-xs font-semibold tracking-wide text-muted uppercase">
                {family}
              </caption>
              <thead className="text-muted">
                <tr>
                  <th className="py-1 font-medium">Feature</th>
                  <th className="py-1 text-right font-medium">Value</th>
                  <th className="hidden py-1 font-medium sm:table-cell">Unit</th>
                  <th className="py-1 text-right font-medium">Training range (0.5–99.5 pct.)</th>
                </tr>
              </thead>
              <tbody>
                {features
                  .filter((f) => f.family === family)
                  .map((f) => (
                    <tr key={f.name} className="border-t border-line">
                      <td className="py-1 font-mono">{f.name}</td>
                      <td className="tabular py-1 text-right">
                        {f.outside_training_range ? (
                          <span className="mr-2">
                            <Badge tone="ood">outside</Badge>
                          </span>
                        ) : null}
                        {measurement(f.value)}
                      </td>
                      <td className="hidden py-1 text-muted sm:table-cell">{f.unit}</td>
                      <td className="tabular py-1 text-right text-muted">
                        {measurement(f.training_low)} – {measurement(f.training_high)}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          ))}
        </div>
      </details>
    </Section>
  );
}
