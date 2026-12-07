import { useEffect, useRef, useState } from "react";

import { isTransient } from "../../api/client";
import { useAnalyzeImage } from "../../api/queries";
import { DEFECTS } from "../../api/types";
import { BUTTON } from "../../components/ui/button";
import { PageHeader } from "../../components/ui/PageHeader";
import { ErrorNotice, Spinner } from "../../components/ui/States";
import { DEFECT_DESCRIPTIONS, DEFECT_NAMES, QUALITY_NAMES, qualityScore } from "../../lib/format";
import { useElapsedSeconds } from "../../lib/useElapsedSeconds";
import { AnalysisView } from "./AnalysisView";
import { UploadPanel } from "./UploadPanel";

/** What the models look for and how a result is produced: orientation for a first visit, next to the upload. */
function AboutPanel() {
  return (
    <aside
      aria-label="What PIXELIQ checks"
      className="rounded-xl border border-line bg-surface px-5 py-4 text-sm shadow-xs"
    >
      <h2 className="font-semibold text-ink">What PIXELIQ checks</h2>
      <dl className="mt-3 space-y-2.5">
        {DEFECTS.map((defect) => (
          <div key={defect}>
            <dt className="font-medium text-ink">{DEFECT_NAMES[defect]}</dt>
            <dd className="text-xs leading-5 text-muted">{DEFECT_DESCRIPTIONS[defect]}</dd>
          </div>
        ))}
      </dl>
      <h2 className="mt-5 font-semibold text-ink">How a result is produced</h2>
      <ol className="mt-2 list-decimal space-y-1 pl-5 text-xs leading-5 text-muted">
        <li>The file is checked and decoded, and the image is scaled to at most 1024 px.</li>
        <li>60 measurements cover sharpness, exposure, contrast, noise, compression and data damage.</li>
        <li>Frozen models give each defect's probability and severity, and an overall quality class.</li>
        <li>The measurements are compared with the training data to say how far to trust the result.</li>
      </ol>
    </aside>
  );
}

function prefersReducedMotion(): boolean {
  return (
    typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function AnalyzePage() {
  const analyze = useAnalyzeImage();
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [submitted, setSubmitted] = useState<File | null>(null);
  const [startedAt, setStartedAt] = useState(() => Date.now());
  const elapsed = useElapsedSeconds(analyze.isPending, startedAt);
  const resultRef = useRef<HTMLDivElement>(null);
  const resultId = analyze.data?.id;

  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl],
  );

  // A new result appears below the fold on small screens: bring it into view and move focus to its heading,
  // so keyboard and screen-reader users land on it too.
  useEffect(() => {
    if (!resultId) return;
    const heading = resultRef.current?.querySelector<HTMLElement>("[data-result-heading]");
    heading?.focus({ preventScroll: true });
    resultRef.current?.scrollIntoView({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "start",
    });
  }, [resultId]);

  function start(file: File) {
    if (analyze.isPending) return; // a second click before the button re-renders as disabled
    setStartedAt(Date.now());
    setSubmitted(file);
    setPreviewUrl(URL.createObjectURL(file));
    analyze.mutate(file);
  }

  return (
    <div className="space-y-8">
      <PageHeader title="Analyse an image">
        PIXELIQ checks an image for six technical defects and rates its overall quality. It does not recognise
        objects or judge aesthetics. Everything runs on this server; the image is not stored.
      </PageHeader>

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <div className="space-y-4">
          <UploadPanel
            busy={analyze.isPending}
            analysedFile={analyze.isSuccess ? submitted : null}
            onAnalyze={start}
          />
          {analyze.isPending ? (
            <div className="rounded-lg border border-line bg-surface px-4 py-3 shadow-xs">
              <Spinner label={`Uploading and analysing… ${String(elapsed)} s`} />
              <p className="mt-1 pl-7 text-xs text-muted">
                The server answers when the analysis is complete; it reports no intermediate progress.
              </p>
            </div>
          ) : null}
          {analyze.isError ? (
            <ErrorNotice
              error={analyze.error}
              title="The image could not be analysed"
              action={
                submitted && isTransient(analyze.error) ? (
                  <button
                    type="button"
                    className={BUTTON.secondary}
                    onClick={() => {
                      start(submitted);
                    }}
                  >
                    Try again
                  </button>
                ) : null
              }
            />
          ) : null}
        </div>
        <AboutPanel />
      </div>

      {/* Announced once when a result arrives (not a status role: the spinner above is the only status). */}
      <p className="sr-only" aria-live="polite">
        {analyze.isSuccess
          ? `Analysis complete: ${QUALITY_NAMES[analyze.data.quality.predicted_class]}, quality score ${qualityScore(analyze.data.quality.score)} of 100.`
          : ""}
      </p>

      {analyze.isSuccess ? (
        <div ref={resultRef} className="scroll-mt-20">
          <AnalysisView result={analyze.data} previewUrl={previewUrl} showPermalink />
        </div>
      ) : null}
    </div>
  );
}
