import { bytes } from "./format";

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const ACCEPTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];
const DEFAULT_MAX_BYTES = 15 * 1024 * 1024;

/** Mirrors the server's default PIXELIQ_MAX_UPLOAD_BYTES; set VITE_MAX_UPLOAD_BYTES when the server limit changes. */
export const MAX_UPLOAD_BYTES: number = (() => {
  const configured = Number(import.meta.env.VITE_MAX_UPLOAD_BYTES);
  return Number.isFinite(configured) && configured > 0 ? configured : DEFAULT_MAX_BYTES;
})();

/** Quick client-side checks for immediate feedback. The server re-validates everything from the file contents. */
export function checkFile(file: File, maxBytes = MAX_UPLOAD_BYTES): string | null {
  const name = file.name.toLowerCase();
  const typeOk = ACCEPTED_TYPES.includes(file.type) || ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
  if (!typeOk) return "This file does not look like a JPEG, PNG, WebP or BMP image.";
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxBytes) return `The file is ${bytes(file.size)}; the limit is ${bytes(maxBytes)}.`;
  return null;
}

/** Mirror the server's default PIXELIQ_MAX_BATCH_FILES / PIXELIQ_MAX_BATCH_BYTES (VITE_ variables override). */
export const MAX_BATCH_FILES: number = (() => {
  const configured = Number(import.meta.env.VITE_MAX_BATCH_FILES);
  return Number.isInteger(configured) && configured > 0 ? configured : 10;
})();
export const MAX_BATCH_BYTES: number = (() => {
  const configured = Number(import.meta.env.VITE_MAX_BATCH_BYTES);
  return Number.isFinite(configured) && configured > 0 ? configured : 50 * 1024 * 1024;
})();

/** Problems with the selection as a whole; per-file problems come from `checkFile`. */
export function checkBatch(
  files: File[],
  maxFiles = MAX_BATCH_FILES,
  maxBytes = MAX_BATCH_BYTES,
): string | null {
  if (files.length === 0) return "Choose at least one image.";
  if (files.length > maxFiles)
    return `${String(files.length)} files chosen; a batch can contain at most ${String(maxFiles)}.`;
  const total = files.reduce((sum, file) => sum + file.size, 0);
  if (total > maxBytes) return `The files total ${bytes(total)}; a batch can be at most ${bytes(maxBytes)}.`;
  return null;
}
