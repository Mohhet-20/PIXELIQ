import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import batchMixed from "../../api/__fixtures__/batch_mixed.json";
import type { BatchResult } from "../../api/types";
import { checkBatch } from "../../lib/upload";
import { imageFile, jsonResponse, mockFetch, renderAt } from "../../test/render";
import { BatchPage } from "./BatchPage";

const BATCH = batchMixed as BatchResult;

describe("BatchPage", () => {
  it("sends every chosen file and shows one row per file, failures included", async () => {
    // The file dialog's type filter can be switched to "All files", so a non-image can still be chosen.
    const user = userEvent.setup({ applyAccept: false });
    const fetchMock = mockFetch(() => jsonResponse(BATCH));
    renderAt(<BatchPage />);
    await user.upload(screen.getByLabelText(/choose images/i), [
      imageFile("small.png"),
      imageFile("notes.txt", "text/plain"),
      imageFile("scene_q30.jpg", "image/jpeg"),
    ]);
    expect(within(screen.getByRole("list", { name: "Chosen files" })).getAllByRole("listitem")).toHaveLength(
      3,
    );
    expect(screen.getByText(/does not look like a JPEG/)).toBeInTheDocument(); // warned, still sent
    await user.click(screen.getByRole("button", { name: "Analyse 3 images" }));

    const [url, init] = fetchMock.mock.calls[0] ?? [];
    expect(url).toBe("/api/v1/analyze/batch");
    expect((init?.body as FormData).getAll("files")).toHaveLength(3);

    const results = await screen.findByRole("region", { name: "Batch results" });
    expect(
      within(results).getByText("2 of 3 analysed, 1 failed. Results are stored in the history."),
    ).toBeInTheDocument();
    const rows = within(results).getAllByTestId("batch-row");
    expect(rows).toHaveLength(3);
    const failed = BATCH.items[1];
    expect(rows[1]).toHaveTextContent("Failed");
    expect(rows[1]).toHaveTextContent(failed?.error?.code ?? "missing");
    expect(rows[1]).toHaveTextContent(/Accepted formats: JPEG, PNG, WEBP, BMP\./);
    const first = BATCH.items[0]?.result;
    expect(within(rows[0] as HTMLElement).getByRole("link", { name: "Open result" })).toHaveAttribute(
      "href",
      `/analyses/${first?.id ?? "missing"}`,
    );
    expect(rows[0]).toHaveTextContent(String(Math.round(first?.quality.score ?? -1)));
  });

  it("blocks a selection over the batch limits before uploading", async () => {
    const user = userEvent.setup();
    const fetchMock = mockFetch(() => jsonResponse(BATCH));
    renderAt(<BatchPage />);
    const many = Array.from({ length: 11 }, (_, i) => imageFile(`${String(i)}.png`));
    await user.upload(screen.getByLabelText(/choose images/i), many);
    expect(screen.getByRole("alert")).toHaveTextContent("11 files chosen; a batch can contain at most 10.");
    expect(screen.getByRole("button", { name: "Analyse 11 images" })).toBeDisabled();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows a request-level error from the server", async () => {
    const user = userEvent.setup();
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "FILE_TOO_LARGE",
            message: "The upload exceeds the maximum allowed size.",
            details: {},
            request_id: "r1",
          },
        },
        413,
      ),
    );
    renderAt(<BatchPage />);
    await user.upload(screen.getByLabelText(/choose images/i), [imageFile("a.png")]);
    await user.click(screen.getByRole("button", { name: "Analyse 1 image" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The upload exceeds the maximum allowed size.",
    );
  });

  it("shows the server's batch size limit when the request is too large", async () => {
    const user = userEvent.setup();
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "FILE_TOO_LARGE",
            message: "The upload exceeds the maximum allowed size.",
            details: { max_batch_bytes: 20 * 1024 * 1024 },
            request_id: "r2",
          },
        },
        413,
      ),
    );
    renderAt(<BatchPage />);
    await user.upload(screen.getByLabelText(/choose images/i), [imageFile("a.png")]);
    await user.click(screen.getByRole("button", { name: "Analyse 1 image" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("A batch can be at most 20.00 MiB in total.");
  });
});

describe("checkBatch", () => {
  it("checks the count and the combined size", () => {
    expect(checkBatch([])).toBe("Choose at least one image.");
    expect(checkBatch([imageFile("a.png", "image/png", 600)], 10, 1000)).toBeNull();
    expect(
      checkBatch([imageFile("a.png", "image/png", 600), imageFile("b.png", "image/png", 600)], 10, 1000),
    ).toMatch(/a batch can be at most/);
  });
});
