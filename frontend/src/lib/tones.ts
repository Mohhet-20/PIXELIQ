import type { QualityClass, ReliabilityStatus } from "../api/types";
import type { Tone } from "../components/ui/Badge";

export const QUALITY_TONE: Record<QualityClass, Tone> = {
  ACCEPTABLE: "ok",
  DEGRADED: "warn",
  DEFECTIVE: "alert",
};

export const RELIABILITY_TONE: Record<ReliabilityStatus, Tone> = {
  supported: "ok",
  limited: "warn",
  out_of_distribution: "ood",
};
