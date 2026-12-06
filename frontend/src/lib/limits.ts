import { bytes } from "./format";

/**
 * A sentence naming the limit an upload broke, built from the `details` of a server error, so the message shows
 * the limits the server actually enforces (they are configurable) rather than the client's defaults.
 * Returns null when the details carry no limit.
 */
export function limitText(details: Record<string, unknown> | null | undefined): string | null {
  if (!details) return null;
  const number = (key: string): number | null => {
    const value = details[key];
    return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
  };
  const parts: string[] = [];
  const maxBytes = number("max_upload_bytes");
  if (maxBytes !== null) parts.push(`The largest accepted file is ${bytes(maxBytes)}.`);
  const minSide = number("min_side");
  if (minSide !== null) parts.push(`Both sides must be at least ${String(minSide)} px.`);
  const maxPixels = number("max_pixels");
  if (maxPixels !== null) {
    const megapixels = maxPixels / 1_000_000;
    parts.push(
      `The image can have at most ${Number.isInteger(megapixels) ? String(megapixels) : megapixels.toFixed(1)} megapixels (${maxPixels.toLocaleString("en-US")} pixels).`,
    );
  }
  const aspect = number("max_aspect_ratio");
  if (aspect !== null) parts.push(`The longer side can be at most ${String(aspect)} times the shorter side.`);
  const formats = details.allowed_formats;
  if (Array.isArray(formats) && formats.length > 0 && formats.every((f) => typeof f === "string")) {
    parts.push(`Accepted formats: ${formats.map((f) => f.toUpperCase()).join(", ")}.`);
  }
  const maxFiles = number("max_batch_files");
  if (maxFiles !== null) parts.push(`A batch can contain at most ${String(maxFiles)} files.`);
  const maxBatchBytes = number("max_batch_bytes");
  if (maxBatchBytes !== null) parts.push(`A batch can be at most ${bytes(maxBatchBytes)} in total.`);
  return parts.length > 0 ? parts.join(" ") : null;
}
