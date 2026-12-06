import { useEffect, useId, useRef, useState, type DragEvent } from "react";

import { BUTTON } from "../../components/ui/button";
import { Icon } from "../../components/ui/Icon";
import { bytes } from "../../lib/format";
import { ACCEPTED_TYPES, MAX_UPLOAD_BYTES, checkFile } from "../../lib/upload";

interface Selection {
  file: File;
  previewUrl: string;
}

interface UploadPanelProps {
  onAnalyze: (file: File) => void;
  busy: boolean;
}

export function UploadPanel({ onAnalyze, busy }: UploadPanelProps) {
  const inputId = useId();
  const [selection, setSelection] = useState<Selection | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  // The browser could not draw the preview (for example a truncated file); the server still checks the file.
  const [previewFailed, setPreviewFailed] = useState(false);
  // The object URL that is currently shown; revoked when replaced and on unmount.
  const liveUrl = useRef<string | null>(null);

  useEffect(
    () => () => {
      if (liveUrl.current) URL.revokeObjectURL(liveUrl.current);
    },
    [],
  );

  function choose(candidate: File | undefined) {
    if (!candidate) return;
    const issue = checkFile(candidate);
    if (liveUrl.current) URL.revokeObjectURL(liveUrl.current);
    liveUrl.current = issue ? null : URL.createObjectURL(candidate);
    setProblem(issue);
    setPreviewFailed(false);
    setSelection(liveUrl.current ? { file: candidate, previewUrl: liveUrl.current } : null);
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    setDragging(false);
    if (!busy) choose(event.dataTransfer.files[0]);
  }

  return (
    <div className="space-y-4">
      <label
        htmlFor={inputId}
        onDragOver={(event) => {
          event.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => {
          setDragging(false);
        }}
        onDrop={onDrop}
        data-testid="dropzone"
        className={`flex min-h-44 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors ${
          dragging ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-accent/60"
        } ${busy ? "cursor-not-allowed opacity-60" : ""}`}
      >
        <span className="mb-1 flex h-10 w-10 items-center justify-center rounded-full bg-accent-soft text-accent">
          <Icon name="upload" />
        </span>
        <span className="text-sm font-semibold text-ink">Drop an image here, or choose a file</span>
        <span className="text-xs text-muted">
          JPEG, PNG, WebP or BMP · up to {bytes(MAX_UPLOAD_BYTES)} · the format is checked from the file
          contents
        </span>
        <input
          id={inputId}
          type="file"
          accept={ACCEPTED_TYPES.join(",")}
          className="sr-only"
          disabled={busy}
          aria-describedby={problem ? `${inputId}-problem` : undefined}
          onChange={(event) => {
            choose(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
      </label>

      {problem ? (
        <p id={`${inputId}-problem`} role="alert" className="text-sm text-alert">
          {problem}
        </p>
      ) : null}

      {selection ? (
        <figure className="overflow-hidden rounded-xl border border-line bg-surface shadow-xs">
          {previewFailed ? (
            <div className="flex h-32 flex-col items-center justify-center gap-1 bg-canvas text-center text-sm text-muted">
              <Icon name="image" className="h-6 w-6" />
              <span>This browser cannot display the file. The server will still check it.</span>
            </div>
          ) : (
            <div className="bg-canvas">
              <img
                src={selection.previewUrl}
                alt={`Preview of ${selection.file.name}`}
                className="mx-auto max-h-80 w-auto object-contain"
                onError={() => {
                  setPreviewFailed(true);
                }}
              />
            </div>
          )}
          <figcaption className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-4 py-3 text-sm">
            <span className="min-w-0 truncate text-muted">
              <span className="font-medium text-ink">{selection.file.name}</span> ·{" "}
              {bytes(selection.file.size)} · preview only, the image is not stored
            </span>
            <button
              type="button"
              onClick={() => {
                onAnalyze(selection.file);
              }}
              disabled={busy}
              className={BUTTON.primary}
            >
              {busy ? "Analysing…" : "Analyse image"}
            </button>
          </figcaption>
        </figure>
      ) : null}
    </div>
  );
}
