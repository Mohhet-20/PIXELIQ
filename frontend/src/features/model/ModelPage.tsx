import { useModelCard } from "../../api/queries";
import { DEFECTS } from "../../api/types";
import { Section } from "../../components/ui/Section";
import { ErrorNotice, Spinner } from "../../components/ui/States";
import { DEFECT_NAMES, percent, shortHash } from "../../lib/format";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid gap-1 border-t border-line py-2 first:border-t-0 sm:grid-cols-[14rem_1fr]">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className="text-sm text-ink">{children}</dd>
    </div>
  );
}

function metric(summary: Record<string, unknown>, group: string, key: string): string {
  const section = summary[group];
  if (typeof section !== "object" || section === null) return "—";
  const value = (section as Record<string, unknown>)[key];
  return typeof value === "number" ? value.toFixed(3) : "—";
}

export function ModelPage() {
  const query = useModelCard();
  return (
    <div className="space-y-6">
      <div className="max-w-3xl">
        <h1 className="text-2xl font-semibold tracking-tight text-ink">Model</h1>
        <p className="mt-2 text-sm text-muted">
          Read from the deployed release's metadata and feature reference. Test results and their history are
          in the repository reports (ml/reports/test_evaluation.md and test_evaluation_2.md).
        </p>
      </div>
      {query.isPending ? <Spinner label="Loading model information…" /> : null}
      {query.isError ? <ErrorNotice error={query.error} title="Model information is unavailable" /> : null}
      {query.isSuccess ? (
        <>
          <Section title="Release">
            <dl>
              <Row label="Version">
                <span className="font-mono text-xs">{query.data.model_version}</span>
              </Row>
              <Row label="Trained">{query.data.created_at}</Row>
              <Row label="Model SHA-256">
                <span className="font-mono text-xs">{shortHash(query.data.model_sha256, 24)}…</span>
              </Row>
              <Row label="Feature schema">
                {query.data.feature_schema_version} ·{" "}
                <span className="font-mono text-xs">{shortHash(query.data.feature_fingerprint, 24)}…</span>
              </Row>
              <Row label="Presence heads">
                {query.data.presence.family}, calibrated ({query.data.presence.calibration}); thresholds
                chosen by {query.data.presence.threshold_objective} on training cross-validation
              </Row>
              <Row label="Severity heads">
                {query.data.severity.family} ({query.data.severity.approach}), not calibrated;{" "}
                {query.data.severity.decision}
              </Row>
              <Row label="Quality classifier">
                {query.data.quality.family}, calibrated ({query.data.quality.calibration})
              </Row>
            </dl>
          </Section>

          <Section title="Decision thresholds" source="Frozen per-defect presence thresholds.">
            <dl className="grid gap-x-6 sm:grid-cols-2">
              {DEFECTS.map((d) => (
                <Row key={d} label={DEFECT_NAMES[d]}>
                  <span className="tabular">{percent(query.data.presence.thresholds[d])}</span>
                </Row>
              ))}
            </dl>
          </Section>

          <Section
            title="Validation summary"
            source="Synthetic validation split, which was used for model selection: these figures are optimistic."
          >
            <dl>
              <Row label="Defect presence macro F1">
                {metric(query.data.validation_summary, "defects", "macro_f1")}
              </Row>
              <Row label="Quality macro F1">
                {metric(query.data.validation_summary, "quality", "macro_f1")}
              </Row>
              <Row label="Quality accuracy">
                {metric(query.data.validation_summary, "quality", "accuracy")}
              </Row>
            </dl>
          </Section>

          <Section title="Reliability rule" source="Built from the train and validation splits only.">
            <p className="text-sm text-ink">{query.data.reliability_rule.method}.</p>
            <p className="mt-1 text-sm text-muted">
              k = {query.data.reliability_rule.k} ({query.data.reliability_rule.k_selection}); flags{" "}
              {percent(query.data.reliability_rule.validation_flag_rate)} of validation images.
            </p>
          </Section>

          <Section title="Limitations">
            <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
              {query.data.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </Section>
        </>
      ) : null}
    </div>
  );
}
