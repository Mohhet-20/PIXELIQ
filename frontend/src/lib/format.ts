import type { DefectType, QualityClass, ReliabilityStatus, SeverityLabel } from "../api/types";

export const DEFECT_NAMES: Record<DefectType, string> = {
  blur: "Blur",
  underexposure: "Underexposure",
  overexposure: "Overexposure",
  noise: "Noise",
  compression: "Compression artifacts",
  corruption: "Corruption / severe degradation",
};

/** One line per defect, describing what the training data contained for it (ml/data_engineering). */
export const DEFECT_DESCRIPTIONS: Record<DefectType, string> = {
  blur: "Lost fine detail: defocus, camera shake or motion.",
  underexposure: "Too dark, with shadow detail lost.",
  overexposure: "Too bright, with highlights clipped.",
  noise: "Random grain, as from low light or high ISO.",
  compression: "JPEG blocking and ringing from strong compression.",
  corruption: "Damaged data: missing bands, shuffled blocks, a dropped channel, a truncated file.",
};

export const QUALITY_NAMES: Record<QualityClass, string> = {
  ACCEPTABLE: "Acceptable",
  DEGRADED: "Degraded",
  DEFECTIVE: "Defective",
};

export const SEVERITY_NAMES: Record<SeverityLabel, string> = {
  none: "None",
  mild: "Mild",
  moderate: "Moderate",
  severe: "Severe",
};

export const RELIABILITY_NAMES: Record<ReliabilityStatus, string> = {
  supported: "Within training conditions",
  limited: "Outside some training conditions",
  out_of_distribution: "Out of distribution",
};

/** The 0–100 quality score, rounded to a whole number for display. */
export function qualityScore(value: number): string {
  return `${Math.round(value)}`;
}

/** A probability as a percentage. Values that would round to 0 or 100 without being exactly 0 or 1 are shown as
 * "<0.1%" or ">99.9%", so a small probability is never presented as an exact zero. */
export function percent(value: number, digits = 1): string {
  const step = 10 ** -digits;
  const scaled = value * 100;
  if (value > 0 && scaled < step / 2) return `<${step.toFixed(digits)}%`;
  if (value < 1 && scaled >= 100 - step / 2) return `>${(100 - step).toFixed(digits)}%`;
  return `${scaled.toFixed(digits)}%`;
}

/** A measurement with sensible precision: small and large magnitudes in compact scientific-free form. */
export function measurement(value: number): string {
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 1000) return value.toFixed(0);
  if (magnitude >= 1) return value.toPrecision(4).replace(/\.?0+$/, "");
  if (magnitude >= 0.001) return value.toPrecision(3);
  return value.toExponential(2);
}

export function bytes(value: number): string {
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KiB`;
  return `${(value / (1024 * 1024)).toFixed(2)} MiB`;
}

export function milliseconds(value: number): string {
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(0)} ms`;
}

export function dateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "medium" }).format(date);
}

export function shortHash(hash: string, length = 12): string {
  return hash.slice(0, length);
}

/** A signed change in percentage points, e.g. "−42.1 pp"; changes below 0.05 pp read "no change". */
export function pointChange(change: number): string {
  const points = change * 100;
  if (Math.abs(points) < 0.05) return "no change";
  return `${points > 0 ? "+" : "−"}${Math.abs(points).toFixed(1)} pp`;
}

const MODEL_FAMILIES: Record<string, string> = {
  hist_gradient_boosting: "Histogram gradient boosting",
};

/** A readable name for a scikit-learn model family identifier; unknown identifiers are shown unchanged. */
export function modelFamily(id: string): string {
  return MODEL_FAMILIES[id] ?? id;
}

/** The text with its first letter in upper case (for sentences that come from machine-readable metadata). */
export function sentenceCase(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
