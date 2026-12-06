import { useState } from "react";
import { Link } from "react-router";

import type { AnalysisResult, QualityClass } from "../../api/types";
import { QUALITY_CLASSES } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { ProbabilityBar } from "../../components/ui/ProbabilityBar";
import { Section } from "../../components/ui/Section";
import {
  DEFECT_NAMES,
  QUALITY_NAMES,
  RELIABILITY_NAMES,
  bytes,
  dateTime,
  milliseconds,
  percent,
  qualityScore,
  shortHash,
} from "../../lib/format";
import { QUALITY_TONE, RELIABILITY_TONE } from "../../lib/tones";
import { DefectCard } from "./DefectCard";
import { FeatureTable } from "./FeatureTable";
import { RegionalPanel } from "./RegionalPanel";
import { ReliabilityPanel } from "./ReliabilityPanel";

const QUALITY_BAR: Record<QualityClass, string> = {
  ACCEPTABLE: "bg-ok",
  DEGRADED: "bg-sev-mild",
  DEFECTIVE: "bg-alert",
};

// Reliability condition raised when an uploaded JPEG was compressed at a quality the training never contained.
const JPEG_GAP_CONDITION = "jpeg_quality_between_training_bands";

function cautionFor(type: string, result: AnalysisResult): string | undefined {
  if (type !== "compression") return undefined;
  if (!result.reliability.conditions.some((condition) => condition.code === JPEG_GAP_CONDITION))
    return undefined;
  return (
    "This JPEG's compression quality lies between the qualities seen in training, so this result is " +
    "extrapolated and may be unreliable. See Reliability below."
  );
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="tabular text-sm text-ink">{children}</dd>
    </div>
  );
}

interface AnalysisViewProps {
  result: AnalysisResult;
  /** Shown on the analysis page right after upload; history has no image (images are never stored). */
  previewUrl?: string | null;
  showPermalink?: boolean;
}

export function AnalysisView({ result, previewUrl = null, showPermalink = false }: AnalysisViewProps) {
  const { image, quality, reliability, summary } = result;
  const detected = summary.detected_defects.map((d) => DEFECT_NAMES[d]);
  // The preview URL the browser could not draw; compared with the current URL, so a new upload starts clean.
  const [failedUrl, setFailedUrl] = useState<string | null>(null);
  const previewFailed = previewUrl !== null && failedUrl === previewUrl;
  return (
    <div className="space-y-6" data-testid="analysis-view">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
        <Section
          title="Image"
          source={`Analysed ${dateTime(result.created_at)}`}
          actions={
            showPermalink ? (
              <Link to={`/analyses/${result.id}`} className="text-sm font-medium text-accent hover:underline">
                Open saved result
              </Link>
            ) : null
          }
        >
          {previewUrl && !previewFailed ? (
            <img
              src={previewUrl}
              alt={image.filename ? `Analysed image ${image.filename}` : "Analysed image"}
              className="mb-4 max-h-56 w-full rounded-lg bg-canvas object-contain"
              onError={() => {
                setFailedUrl(previewUrl);
              }}
            />
          ) : previewUrl ? (
            <p className="mb-4 rounded-lg bg-canvas px-3 py-2 text-xs text-muted">
              This browser cannot display the image; the analysis below was made by the server.
            </p>
          ) : (
            <p className="mb-4 rounded-lg bg-canvas px-3 py-2 text-xs text-muted">
              The image itself is not stored; this record keeps the measurements and predictions only.
            </p>
          )}
          <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
            <Fact label="File">{image.filename ?? "—"}</Fact>
            <Fact label="Format (from contents)">{image.format}</Fact>
            <Fact label="Dimensions">
              {image.width} × {image.height}
            </Fact>
            <Fact label="Measured at">
              {image.analysis_width} × {image.analysis_height}
            </Fact>
            <Fact label="Size">{bytes(image.file_size_bytes)}</Fact>
            <Fact label="Processing time">{milliseconds(result.processing_time_ms)}</Fact>
            <Fact label="SHA-256">
              <span className="font-mono text-xs">{shortHash(image.sha256, 16)}…</span>
            </Fact>
            <Fact label="Analysis id">
              <span className="font-mono text-xs">{result.id.slice(0, 8)}…</span>
            </Fact>
          </dl>
        </Section>

        <Section
          title="Overall quality"
          source={`Separate ML classifier, calibrated (${quality.calibration_method}). Not derived from the defect results.`}
        >
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="flex items-baseline gap-2" aria-label="Quality score">
              <span className="tabular text-4xl font-semibold tracking-tight text-ink">
                {qualityScore(quality.score)}
              </span>
              <span className="text-sm text-muted">/ 100 quality score</span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={QUALITY_TONE[quality.predicted_class]}>
                {QUALITY_NAMES[quality.predicted_class]}
              </Badge>
              <Badge tone={RELIABILITY_TONE[reliability.status]}>
                {RELIABILITY_NAMES[reliability.status]}
              </Badge>
            </div>
          </div>
          <div className="mt-5 space-y-1.5">
            {QUALITY_CLASSES.map((cls) => (
              <ProbabilityBar
                key={cls}
                label={QUALITY_NAMES[cls]}
                value={quality.probabilities[cls]}
                highlighted={cls === quality.predicted_class}
                colorClass={QUALITY_BAR[cls]}
              />
            ))}
          </div>
          <p className="mt-4 text-sm text-ink">
            {detected.length > 0
              ? `Defects detected by the presence models: ${detected.join(", ")}.`
              : "The presence models detected no defect."}
          </p>
          {quality.predicted_class !== "ACCEPTABLE" && detected.length === 0 ? (
            <p className="mt-1 text-xs text-muted">
              The quality classifier and the presence models are independent; the quality class can indicate a
              problem none of the presence models detects.
            </p>
          ) : null}
          <p className="mt-4 border-t border-line pt-3 text-xs leading-5 text-muted">
            The score is the classifier's expected quality class on a 0–100 scale: 100 × P(acceptable) + 50 ×
            P(degraded) + 0 × P(defective). The 50 is a chosen equal spacing of the three classes, not a
            measured value. P(acceptable) is {percent(quality.probabilities.ACCEPTABLE)}. It is a model
            output, calibrated on synthetic validation data, not a human rating of perceived quality.
          </p>
        </Section>
      </div>

      {summary.disagreements.length > 0 ? (
        <div
          role="note"
          aria-label="Model disagreement"
          className="rounded-xl border border-warn/40 bg-warn-soft px-5 py-3 text-sm text-ink"
        >
          <span className="font-semibold text-warn">Presence and severity models disagree</span> for{" "}
          {summary.disagreements.map((d) => DEFECT_NAMES[d]).join(", ")}. They are separate models; both
          outputs are shown unchanged in the cards below.
        </div>
      ) : null}

      <section aria-label="Defects">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">Defect predictions</h2>
          <p className="text-xs text-muted">
            {detected.length} of {result.defects.length} detected · presence is calibrated, severity is not
          </p>
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {result.defects.map((defect) => (
            <DefectCard key={defect.type} defect={defect} caution={cautionFor(defect.type, result)} />
          ))}
        </div>
      </section>

      <ReliabilityPanel reliability={reliability} />
      {result.regions ? <RegionalPanel regions={result.regions} previewUrl={previewUrl} /> : null}
      <FeatureTable features={result.features} />

      <Section title="Model" source="The frozen release that produced this result.">
        <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
          <Fact label="Model version">
            <span className="font-mono text-xs">{result.model.version}</span>
          </Fact>
          <Fact label="Model SHA-256">
            <span className="font-mono text-xs">{shortHash(result.model.model_sha256, 16)}…</span>
          </Fact>
          <Fact label="Feature schema">
            {result.model.feature_schema_version} ·{" "}
            <span className="font-mono text-xs">{shortHash(result.model.feature_fingerprint, 16)}…</span>
          </Fact>
          <Fact label="Presence">{result.model.presence_model}</Fact>
          <Fact label="Severity">{result.model.severity_model}</Fact>
          <Fact label="Quality">{result.model.quality_model}</Fact>
        </dl>
      </Section>
    </div>
  );
}
