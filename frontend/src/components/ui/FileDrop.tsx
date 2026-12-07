import { useId, useRef, useState, type DragEvent, type ReactNode } from "react";

import { ACCEPTED_TYPES } from "../../lib/upload";
import { Icon } from "./Icon";

interface FileDropProps {
  /** The visible instruction; also the accessible name of the file input. */
  title: string;
  hint: ReactNode;
  multiple?: boolean;
  disabled?: boolean;
  onFiles: (files: File[]) => void;
  describedBy?: string | undefined;
  compact?: boolean;
  testId?: string;
}

/**
 * A drop zone that is also the label of a visually hidden file input, so it works with a mouse, by drag and
 * drop, and from the keyboard (Tab to it, Enter or Space opens the file chooser). The keyboard focus ring is
 * drawn on the zone itself because the input is not visible.
 */
export function FileDrop({
  title,
  hint,
  multiple = false,
  disabled = false,
  onFiles,
  describedBy,
  compact = false,
  testId,
}: FileDropProps) {
  const inputId = useId();
  const [dragging, setDragging] = useState(false);
  // dragenter/dragleave also fire when the pointer crosses child elements; count them to avoid flicker.
  const depth = useRef(0);

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault();
    depth.current = 0;
    setDragging(false);
    if (!disabled) onFiles(Array.from(event.dataTransfer.files));
  }

  return (
    <label
      htmlFor={inputId}
      onDragEnter={(event) => {
        event.preventDefault();
        depth.current += 1;
        if (!disabled) setDragging(true);
      }}
      onDragOver={(event) => {
        event.preventDefault();
      }}
      onDragLeave={() => {
        depth.current = Math.max(0, depth.current - 1);
        if (depth.current === 0) setDragging(false);
      }}
      onDrop={onDrop}
      data-testid={testId}
      data-dragging={dragging || undefined}
      aria-disabled={disabled || undefined}
      className={`group flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 text-center transition-colors duration-150 has-[input:focus-visible]:outline-2 has-[input:focus-visible]:outline-offset-2 has-[input:focus-visible]:outline-accent ${
        compact ? "min-h-32 py-6" : "min-h-44 py-8"
      } ${dragging ? "border-accent bg-accent-soft" : "border-line bg-surface hover:border-accent/60 hover:bg-accent-soft/30"} ${
        disabled ? "cursor-not-allowed opacity-60" : ""
      }`}
    >
      <span
        className={`mb-1 flex h-10 w-10 items-center justify-center rounded-full bg-accent-soft text-accent transition-transform duration-150 ${
          dragging ? "scale-110" : ""
        }`}
      >
        <Icon name="upload" />
      </span>
      <span className="text-sm font-semibold text-ink">{dragging ? "Release to add" : title}</span>
      <span className="text-xs text-muted">{hint}</span>
      <input
        id={inputId}
        type="file"
        multiple={multiple}
        accept={ACCEPTED_TYPES.join(",")}
        className="sr-only"
        disabled={disabled}
        aria-label={title}
        aria-describedby={describedBy}
        onChange={(event) => {
          onFiles(Array.from(event.target.files ?? []));
          event.target.value = "";
        }}
      />
    </label>
  );
}
