import { useEffect, useId, useRef, useState } from "react";

import { BUTTON } from "../../components/ui/button";
import { FileDrop } from "../../components/ui/FileDrop";
import { Icon } from "../../components/ui/Icon";
import { bytes } from "../../lib/format";
import { MAX_UPLOAD_BYTES, checkFile } from "../../lib/upload";

interface Selection {
  file: File;
  previewUrl: string;
}

interface UploadPanelProps {
  onAnalyze: (file: File) => void;
  busy: boolean;
  /** The file whose result is on screen. Choosing it again asks for an explicit "Analyse again", so a second
   * click does not silently store a duplicate result. */
  analysedFile?: File | null;
}

export function UploadPanel({ onAnalyze, busy, analysedFile = null }: UploadPanelProps) {
  const problemId = useId();
  const [selection, setSelection] = useState<Selection | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // The browser could not draw the preview (for example a truncated file); the server still checks the file.
  const [previewFailed, setPreviewFailed] = useState(false);
  // Pixel size read by the browser from the preview; the server measures it again from the file.
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  // The object URL that is currently shown; revoked when replaced and on unmount.
  const liveUrl = useRef<string | null>(null);

  useEffect(
    () => () => {
      if (liveUrl.current) URL.revokeObjectURL(liveUrl.current);
    },
    [],
  );

  function choose(files: File[]) {
    const candidate = files[0];
    if (!candidate) return;
    const issue = checkFile(candidate);
    if (liveUrl.current) URL.revokeObjectURL(liveUrl.current);
    liveUrl.current = issue ? null : URL.createObjectURL(candidate);
    setProblem(issue);
    setNotice(
      files.length > 1
        ? `${String(files.length)} files were dropped; only ${candidate.name} is used. Use Batch to analyse several images.`
        : null,
    );
    setPreviewFailed(false);
    setSize(null);
    setSelection(liveUrl.current ? { file: candidate, previewUrl: liveUrl.current } : null);
  }

  const alreadyAnalysed = selection !== null && selection.file === analysedFile && !busy;

  return (
    <div className="space-y-4">
      <FileDrop
        title="Drop an image here, or choose a file"
        hint={
          <>
            JPEG, PNG, WebP or BMP · up to {bytes(MAX_UPLOAD_BYTES)} · the format is checked from the file
            contents
          </>
        }
        disabled={busy}
        onFiles={choose}
        describedBy={problem ? problemId : undefined}
        compact={selection !== null}
        testId="dropzone"
      />

      {problem ? (
        <p
          id={problemId}
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-alert/30 bg-alert-soft px-3 py-2 text-sm text-alert"
        >
          <Icon name="warning" className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{problem}</span>
        </p>
      ) : null}
      {notice ? (
        <p className="flex items-start gap-2 text-sm text-muted">
          <Icon name="info" className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </p>
      ) : null}

      {selection ? (
        <figure className="animate-enter overflow-hidden rounded-xl border border-line bg-surface shadow-xs">
          {previewFailed ? (
            <div className="flex h-32 flex-col items-center justify-center gap-1 bg-canvas text-center text-sm text-muted">
              <Icon name="image" className="h-6 w-6" />
              <span>This browser cannot display the file. The server will still check it.</span>
            </div>
          ) : (
            <div className="bg-canvas [background-image:linear-gradient(45deg,#e9ebef_25%,transparent_25%,transparent_75%,#e9ebef_75%),linear-gradient(45deg,#e9ebef_25%,transparent_25%,transparent_75%,#e9ebef_75%)] [background-position:0_0,8px_8px] [background-size:16px_16px]">
              <img
                src={selection.previewUrl}
                alt={`Preview of ${selection.file.name}`}
                className="mx-auto max-h-80 w-auto object-contain"
                onLoad={(event) => {
                  const { naturalWidth, naturalHeight } = event.currentTarget;
                  if (naturalWidth > 0) setSize({ width: naturalWidth, height: naturalHeight });
                }}
                onError={() => {
                  setPreviewFailed(true);
                }}
              />
            </div>
          )}
          <figcaption className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-4 py-3 text-sm">
            <span className="min-w-0 text-muted">
              <span className="block truncate font-medium text-ink">{selection.file.name}</span>
              <span className="tabular text-xs">
                {bytes(selection.file.size)}
                {size ? ` · ${String(size.width)} × ${String(size.height)} px` : ""} · preview only, the image
                is not stored
              </span>
            </span>
            <span className="flex flex-wrap items-center gap-2">
              {alreadyAnalysed ? (
                <span className="flex items-center gap-1 text-xs text-ok">
                  <Icon name="check" className="h-4 w-4" />
                  Result shown below
                </span>
              ) : null}
              <button
                type="button"
                onClick={() => {
                  if (!busy) onAnalyze(selection.file);
                }}
                disabled={busy}
                aria-busy={busy || undefined}
                className={alreadyAnalysed ? BUTTON.secondary : BUTTON.primary}
              >
                {busy ? (
                  <>
                    <span
                      className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/40 border-t-white"
                      aria-hidden="true"
                    />
                    Analysing…
                  </>
                ) : alreadyAnalysed ? (
                  "Analyse again"
                ) : (
                  "Analyse image"
                )}
              </button>
            </span>
          </figcaption>
        </figure>
      ) : null}
    </div>
  );
}
