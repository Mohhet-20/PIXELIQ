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
