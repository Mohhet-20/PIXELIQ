import { useEffect, useState } from "react";

import { useAnalyzeImage } from "../../api/queries";
import { ErrorNotice, Spinner } from "../../components/ui/States";
import { AnalysisView } from "./AnalysisView";
import { UploadPanel } from "./UploadPanel";

/** Whole seconds since `startedAt`, ticking while `active` (a real elapsed time, not a progress estimate). */
function useElapsedSeconds(active: boolean, startedAt: number): number {
  const [now, setNow] = useState(startedAt);
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 500);
    return () => {
      window.clearInterval(timer);
    };
  }, [active]);
  return Math.max(0, Math.floor((now - startedAt) / 1000));
}

export function AnalyzePage() {
  const analyze = useAnalyzeImage();
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [startedAt, setStartedAt] = useState(() => Date.now());
  const elapsed = useElapsedSeconds(analyze.isPending, startedAt);

  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl],
  );

  return (
    <div className="space-y-8">
      <div className="max-w-3xl">
        <h1 className="text-2xl font-semibold tracking-tight text-ink">Analyse an image</h1>
        <p className="mt-2 text-sm text-muted">
          PIXELIQ measures 60 statistics of the pixels and runs a frozen model trained on synthetic
          degradations: blur, exposure, noise, compression artifacts and corruption. It does not recognise
          objects or judge aesthetics. Everything runs on this server; the image is not stored.
        </p>
      </div>

      <div className="max-w-3xl space-y-4">
        <UploadPanel
          busy={analyze.isPending}
          onAnalyze={(file) => {
            setStartedAt(Date.now());
            setPreviewUrl(URL.createObjectURL(file));
            analyze.mutate(file);
          }}
        />
        {analyze.isPending ? <Spinner label={`Uploading and analysing… ${elapsed} s`} /> : null}
        {analyze.isError ? (
          <ErrorNotice error={analyze.error} title="The image could not be analysed" />
        ) : null}
      </div>

      {analyze.isSuccess ? (
        <AnalysisView result={analyze.data} previewUrl={previewUrl} showPermalink />
      ) : null}
    </div>
  );
}
