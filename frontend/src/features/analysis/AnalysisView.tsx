import { useRef, useState } from "react";
import { Link } from "react-router";

import type { AnalysisResult, QualityClass } from "../../api/types";
import { QUALITY_CLASSES } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { Icon } from "../../components/ui/Icon";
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
import { ResultSummary } from "./ResultSummary";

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

/** The 0–100 score on its scale, with the three class anchors the score is built from. */
function ScoreScale({ score }: { score: number }) {
  const position = Math.min(100, Math.max(0, score));
  return (
    <div className="mt-3" aria-hidden="true">
      <div className="relative h-1.5 rounded-full bg-gradient-to-r from-alert/70 via-sev-mild/70 to-ok/70">
        <div
          className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface bg-ink shadow-sm"
          style={{ left: `${String(position)}%` }}
        />
      </div>
      <div className="tabular mt-1 flex justify-between text-[11px] text-muted">
        <span>0</span>
        <span>50</span>
        <span>100</span>
      </div>
    </div>
  );
}

/** The analysed image at its natural size in a modal dialog, for a closer look than the page layout allows. */
function FullSizeViewer({ src, alt }: { src: string; alt: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-sm font-medium text-accent transition-colors hover:bg-accent-soft"
        onClick={() => {
          setOpen(true);
          dialog.current?.showModal();
        }}
      >
        <Icon name="expand" className="h-4 w-4" />
        View full size
      </button>
      <dialog
        ref={dialog}
        aria-label="Full-size image"
        onClose={() => {
          setOpen(false);
        }}
        className="m-auto max-h-[92vh] max-w-[94vw] overflow-hidden rounded-xl border border-line bg-surface p-0 shadow-xl backdrop:bg-ink/60"
      >
        <div className="flex items-center justify-between gap-3 border-b border-line px-4 py-2">
          <p className="truncate text-sm font-medium text-ink">{alt}</p>
          <button
            type="button"
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-sm font-medium text-ink hover:bg-canvas"
            onClick={() => {
              dialog.current?.close();
              setOpen(false);
            }}
          >
            <Icon name="close" className="h-4 w-4" />
            Close
          </button>
        </div>
        <div className="max-h-[calc(92vh-3rem)] overflow-auto bg-canvas">
          {open ? <img src={src} alt={`Full size: ${alt}`} className="block max-w-none" /> : null}
        </div>
      </dialog>
    </>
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
  const imageAlt = image.filename ? `Analysed image ${image.filename}` : "Analysed image";
  // Detected defects first, so what needs attention is at the top; the order is otherwise the API's.
  const defects = [...result.defects].sort(
    (a, b) => Number(b.presence.detected) - Number(a.presence.detected),
  );
  return (
    <div className="space-y-6" data-testid="analysis-view">
      <ResultSummary result={result} />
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
            <div className="mb-4">
              <img
                src={previewUrl}
                alt={imageAlt}
                className="max-h-56 w-full rounded-lg bg-canvas object-contain"
                onError={() => {
                  setFailedUrl(previewUrl);
                }}
              />
              <div className="mt-1 flex justify-end">
                <FullSizeViewer src={previewUrl} alt={image.filename ?? "Analysed image"} />
              </div>
            </div>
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
          <ScoreScale score={quality.score} />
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

      <section aria-label="Defects" id="defects">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">Defect predictions</h2>
          <p className="text-xs text-muted">
            {detected.length} of {result.defects.length} detected, listed first · presence is calibrated,
            severity is not
          </p>
        </div>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {defects.map((defect) => (
            <DefectCard key={defect.type} defect={defect} caution={cautionFor(defect.type, result)} />
          ))}
        </div>
      </section>

      <ReliabilityPanel reliability={reliability} />
      {result.regions ? <RegionalPanel regions={result.regions} previewUrl={previewUrl} /> : null}
      <FeatureTable features={result.features} />

      <Section id="model" title="Model" source="The frozen release that produced this result.">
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
