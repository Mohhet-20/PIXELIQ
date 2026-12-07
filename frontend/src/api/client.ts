import type {
  AnalysisResult,
  ApiErrorBody,
  BatchResult,
  HistoryPage,
  HistoryQuery,
  ModelCard,
} from "./types";

export const API_BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

/** An API failure. `code` is the backend's stable error code, or a client-side code for network failures. */
export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId: string | null;
  readonly details: Record<string, unknown>;

  constructor(
    message: string,
    code: string,
    status: number,
    requestId: string | null,
    details: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.requestId = requestId;
    this.details = details;
  }
}

/** Whether retrying the same request might succeed: the service was unreachable, busy or failed internally. */
export function isTransient(error: unknown): boolean {
  if (!(error instanceof ApiError)) return true;
  return error.status === 0 || error.status === 429 || error.status >= 500;
}

function isErrorBody(value: unknown): value is ApiErrorBody {
  if (typeof value !== "object" || value === null || !("error" in value)) return false;
  const error = value.error;
  return (
    typeof error === "object" &&
    error !== null &&
    typeof (error as { code?: unknown }).code === "string" &&
    typeof (error as { message?: unknown }).message === "string"
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(
      "The PIXELIQ service could not be reached. Check that the backend is running.",
      "NETWORK_ERROR",
      0,
      null,
    );
  }
  const requestId = response.headers.get("x-request-id");
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    if (isErrorBody(body)) {
      const { code, message, details, request_id } = body.error;
      throw new ApiError(message, code, response.status, request_id || requestId, details);
    }
    throw new ApiError(
      `The service answered with HTTP ${response.status}.`,
      "HTTP_ERROR",
      response.status,
      requestId,
    );
  }
  return body as T;
}

export function analyzeImage(file: File, signal?: AbortSignal): Promise<AnalysisResult> {
  const form = new FormData();
  form.append("file", file, file.name);
  return request<AnalysisResult>("/analyze", { method: "POST", body: form, signal });
}

export function analyzeBatch(files: File[], signal?: AbortSignal): Promise<BatchResult> {
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  return request<BatchResult>("/analyze/batch", { method: "POST", body: form, signal });
}

export function getAnalysis(id: string, signal?: AbortSignal): Promise<AnalysisResult> {
  return request<AnalysisResult>(`/analyses/${encodeURIComponent(id)}`, { signal });
}

export function listAnalyses(query: HistoryQuery, signal?: AbortSignal): Promise<HistoryPage> {
  const params = new URLSearchParams({ limit: String(query.limit), offset: String(query.offset) });
  if (query.sort && query.sort !== "-created_at") params.set("sort", query.sort);
  if (query.quality_class) params.set("quality_class", query.quality_class);
  if (query.defect) params.set("defect", query.defect);
  if (query.reliability) params.set("reliability", query.reliability);
  return request<HistoryPage>(`/analyses?${params.toString()}`, { signal });
}

export function getModelCard(signal?: AbortSignal): Promise<ModelCard> {
  return request<ModelCard>("/model", { signal });
}
