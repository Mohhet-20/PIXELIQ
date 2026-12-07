// Types of the PIXELIQ API. They mirror the backend Pydantic schemas (backend/src/pixeliq/schemas/), whose
// OpenAPI document is snapshotted in ./openapi.json; a backend test fails when that snapshot is stale.

export const DEFECTS = [
  "blur",
  "underexposure",
  "overexposure",
  "noise",
  "compression",
  "corruption",
] as const;
export type DefectType = (typeof DEFECTS)[number];

export const SEVERITY_LABELS = ["none", "mild", "moderate", "severe"] as const;
export type SeverityLabel = (typeof SEVERITY_LABELS)[number];

export const QUALITY_CLASSES = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"] as const;
export type QualityClass = (typeof QUALITY_CLASSES)[number];

export type ReliabilityStatus = "supported" | "limited" | "out_of_distribution";
export type AgreementStatus =
  "consistent_present" | "consistent_absent" | "presence_without_severity" | "severity_without_presence";

export interface ImageInfo {
  filename: string | null;
  format: string;
  file_size_bytes: number;
  sha256: string;
  width: number;
  height: number;
  stored_width: number;
  stored_height: number;
  exif_orientation: number;
  analysis_width: number;
  analysis_height: number;
  analysis_scale: number;
  has_alpha: boolean;
  alpha_transparent_fraction: number;
  grayscale_content: boolean;
  n_frames: number;
}

export interface QualityResult {
  source: "ml_model";
  predicted_class: QualityClass;
  probabilities: Record<QualityClass, number>;
  calibrated: true;
  calibration_method: string;
  /**
   * 100 × probabilities.ACCEPTABLE + 50 × probabilities.DEGRADED (the expected quality class; older stored
   * results used 100 × probabilities.ACCEPTABLE, see score_definition). A model output on a 0–100 scale, not a
   * perceptual rating.
   */
  score: number;
  score_definition: string;
}

export interface PresenceResult {
  source: "ml_model";
  probability: number;
  threshold: number;
  detected: boolean;
  calibrated: true;
  calibration_method: string;
}

export interface SeverityResult {
  source: "ml_model";
  level: 0 | 1 | 2 | 3;
  label: SeverityLabel;
  probabilities: Record<SeverityLabel, number>;
  calibrated: false;
}

export interface Agreement {
  status: AgreementStatus;
  consistent: boolean;
  message: string;
}

export interface ReferenceRange {
  n: number;
  p05?: number | null;
  p50?: number | null;
  p95?: number | null;
}

export interface EvidenceItem {
  source: "measurement";
  feature: string;
  family: string;
  unit: string;
  description: string;
  value: number;
  global_importance: number;
  train_without_defect: ReferenceRange;
  train_with_defect: ReferenceRange;
}

export interface SensitivityChange {
  features: string[];
  values: number[];
  reference_values: number[];
  probability: number;
  change: number;
  detected: boolean;
}

/** How this image's presence probability responds to its evidence measurements. Not a causal explanation. */
export interface PresenceSensitivity {
  source: "ml_model";
  method: string;
  note: string;
  single: SensitivityChange[];
  combined: SensitivityChange | null;
}

export interface DefectResult {
  type: DefectType;
  presence: PresenceResult;
  severity: SeverityResult;
  agreement: Agreement;
  evidence: EvidenceItem[];
  /** Absent (null) in results stored before it existed. */
  sensitivity?: PresenceSensitivity | null;
  limitations: string[];
}

export interface FeatureValue {
  source: "measurement";
  name: string;
  family: string;
  unit: string;
  value: number;
  training_low: number;
  training_high: number;
  outside_training_range: boolean;
}

export interface OutsideFeature {
  name: string;
  value: number;
  low: number;
  high: number;
  direction: "below" | "above";
}

export interface ReliabilityCondition {
  code: string;
  level: "warning" | "info";
  message: string;
}

export interface Reliability {
  source: "reference";
  status: ReliabilityStatus;
  features_outside_training_range: OutsideFeature[];
  out_of_distribution_threshold: number;
  validation_flag_rate: number;
  conditions: ReliabilityCondition[];
  notes: string[];
}

export type RegionalMapName = "sharpness" | "brightness" | "highlight_clip" | "shadow_clip" | "noise";
export type RegionalRuleName =
  "low_detail" | "dark_region" | "bright_region" | "clipped_highlights" | "crushed_shadows" | "noisy_region";

export interface RegionalMap {
  name: RegionalMapName;
  unit: string;
  description: string;
  feature_link: string;
  /** One value per tile, row-major. */
  values: number[];
  /** Percentiles (p01, p05, p50, p95, p99) over all tiles of clean training images. */
  clean_train_tiles: Record<string, number>;
}

export interface RegionalRule {
  name: RegionalRuleName;
  map: RegionalMapName;
  direction: "low" | "high";
  label: string;
  related_defects: DefectType[];
  threshold: number;
  train_clean_flag_rate: number;
  clean_validation_flag_rate: number;
}

export interface RegionalFlag {
  rule: RegionalRuleName;
  map: RegionalMapName;
  tile: number;
  row: number;
  col: number;
  value: number;
  threshold: number;
}

/** Per-tile measurements with thresholds from clean training images. Not model outputs, not detections. */
export interface RegionalAnalysis {
  source: "measurement";
  grid: number;
  analysis_width: number;
  analysis_height: number;
  /** [x0, y0, x1, y1] in analysis pixels, row-major. */
  tiles: number[][];
  maps: RegionalMap[];
  rules: RegionalRule[];
  flags: RegionalFlag[];
  train_clean_any_flag_rate: number;
  clean_validation_any_flag_rate: number;
  notes: string[];
}

export interface ModelInfo {
  version: string;
  model_sha256: string;
  feature_schema_version: string;
  feature_fingerprint: string;
  presence_model: string;
  severity_model: string;
  quality_model: string;
}

export interface AnalysisResult {
  id: string;
  created_at: string;
  status: "completed";
  image: ImageInfo;
  quality: QualityResult;
  defects: DefectResult[];
  summary: { detected_defects: DefectType[]; disagreements: DefectType[] };
  features: FeatureValue[];
  reliability: Reliability;
  /** Absent (null) in results stored before regional maps existed. */
  regions?: RegionalAnalysis | null;
  model: ModelInfo;
  processing_time_ms: number;
  timings_ms: Record<string, number>;
}

export interface BatchItem {
  index: number;
  filename: string | null;
  status: "completed" | "failed";
  result: AnalysisResult | null;
  error: { code: string; message: string; details: Record<string, unknown> } | null;
}

/** Response of POST /api/v1/analyze/batch: one item per file, in upload order. */
export interface BatchResult {
  total: number;
  completed: number;
  failed: number;
  items: BatchItem[];
}

export interface HistoryItem {
  id: string;
  created_at: string;
  filename: string | null;
  image_format: string;
  width: number;
  height: number;
  quality_class: QualityClass;
  quality_probability: number;
  quality_score: number;
  detected_defects: DefectType[];
  disagreement_count: number;
  reliability_status: ReliabilityStatus;
  model_version: string;
  processing_time_ms: number;
}

export interface HistoryPage {
  items: HistoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export type HistorySort = "-created_at" | "created_at";

export interface HistoryQuery {
  limit: number;
  offset: number;
  /** Newest first ("-created_at", the API's default) or oldest first. */
  sort?: HistorySort | undefined;
  quality_class?: QualityClass | undefined;
  defect?: DefectType | undefined;
  reliability?: ReliabilityStatus | undefined;
}

export interface ModelCard {
  model_version: string;
  created_at: string;
  model_sha256: string;
  feature_schema_version: string;
  feature_fingerprint: string;
  presence: {
    family: string;
    calibration: string;
    thresholds: Record<DefectType, number>;
    threshold_objective: string;
  };
  severity: { family: string; approach: string; levels: string[]; calibrated: false; decision: string };
  quality: { family: string; calibration: string; classes: QualityClass[]; decision: string };
  validation_summary: Record<string, unknown>;
  reliability_rule: { method: string; k: number; validation_flag_rate: number; k_selection: string };
  training_conditions: Record<string, unknown>;
  notes: string[];
}

export interface ApiErrorBody {
  error: { code: string; message: string; details: Record<string, unknown>; request_id: string };
}
