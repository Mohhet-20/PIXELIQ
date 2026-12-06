import { useEffect, useId, useRef, useState, type DragEvent } from "react";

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
        <figure className="overflow-hidden rounded-xl border border-line bg-surface">
          <img
            src={selection.previewUrl}
            alt={`Preview of ${selection.file.name}`}
            className="mx-auto max-h-80 w-auto object-contain"
          />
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
              className="rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-accent/90 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {busy ? "Analysing…" : "Analyse image"}
            </button>
          </figcaption>
        </figure>
      ) : null}
    </div>
  );
}
