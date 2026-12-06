import { describe, expect, it } from "vitest";

import { imageFile, jsonResponse, mockFetch } from "../test/render";
import disagreement from "./__fixtures__/analysis_disagreement.json";
import { ApiError, analyzeImage, listAnalyses } from "./client";

async function caught(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("expected the request to fail");
}

describe("API client", () => {
  it("posts the file as multipart form data and returns the result", async () => {
    const fetchMock = mockFetch(() => jsonResponse(disagreement, 201));
    const result = await analyzeImage(imageFile("scene.png"));
    expect(result.id).toBe(disagreement.id);
    const [url, init] = fetchMock.mock.calls[0] ?? [];
    expect(url).toBe("/api/v1/analyze");
    expect(init?.method).toBe("POST");
    const body = init?.body;
    expect(body).toBeInstanceOf(FormData);
    expect((body as FormData).get("file")).toBeInstanceOf(File);
  });

  it("turns the error envelope into an ApiError with code and request id", async () => {
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "IMAGE_DECODE_FAILED",
            message: "The file could not be decoded as an image.",
            details: {},
            request_id: "req-123",
          },
        },
        422,
      ),
    );
    const error = await caught(analyzeImage(imageFile()));
    expect(error.code).toBe("IMAGE_DECODE_FAILED");
    expect(error.status).toBe(422);
    expect(error.requestId).toBe("req-123");
    expect(error.message).toBe("The file could not be decoded as an image.");
  });

  it("falls back to HTTP_ERROR for a non-envelope failure", async () => {
    mockFetch(
      () => new Response("<html>bad gateway</html>", { status: 502, headers: { "x-request-id": "edge-1" } }),
    );
    const error = await caught(listAnalyses({ limit: 20, offset: 0 }));
    expect(error.code).toBe("HTTP_ERROR");
    expect(error.status).toBe(502);
    expect(error.requestId).toBe("edge-1");
  });

  it("reports an unreachable service as NETWORK_ERROR", async () => {
    mockFetch(() => Promise.reject(new TypeError("Failed to fetch")));
    const error = await caught(listAnalyses({ limit: 20, offset: 0 }));
    expect(error.code).toBe("NETWORK_ERROR");
    expect(error.status).toBe(0);
  });

  it("sends only the filters that are set", async () => {
    const fetchMock = mockFetch(() => jsonResponse({ items: [], total: 0, limit: 20, offset: 40 }));
    await listAnalyses({ limit: 20, offset: 40, defect: "blur" });
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/v1/analyses?limit=20&offset=40&defect=blur");
  });
});
