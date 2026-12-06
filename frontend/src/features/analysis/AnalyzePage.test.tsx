import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import { imageFile, jsonResponse, mockFetch, renderAt, stubObjectUrls } from "../../test/render";
import { AnalyzePage } from "./AnalyzePage";

async function chooseAndAnalyse() {
  const user = userEvent.setup();
  await user.upload(screen.getByLabelText(/drop an image here/i), imageFile("scene.png"));
  await user.click(screen.getByRole("button", { name: "Analyse image" }));
}

describe("AnalyzePage", () => {
  it("shows a loading state, then the full result with the disagreement disclosed", async () => {
    stubObjectUrls();
    let answer: (response: Response) => void = () => undefined;
    mockFetch(
      () =>
        new Promise<Response>((resolve) => {
          answer = resolve;
        }),
    );
    renderAt(<AnalyzePage />);
    await chooseAndAnalyse();

    expect(screen.getByRole("status")).toHaveTextContent(/Uploading and analysing… \d+ s/);
    expect(screen.getByRole("button", { name: "Analysing…" })).toBeDisabled();

    answer(jsonResponse(disagreement, 201));

    const view = await screen.findByTestId("analysis-view");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(within(view).getByRole("note", { name: "Model disagreement" })).toHaveTextContent(/Blur/);
    expect(within(view).getByText("The presence models detected no defect.")).toBeInTheDocument();
    expect(within(view).getByRole("link", { name: "Open saved result" })).toHaveAttribute(
      "href",
      `/analyses/${disagreement.id}`,
    );
    // The preview is shown right after upload; nothing is fetched back from the server.
    expect(within(view).getByRole("img", { name: "Analysed image scene.png" })).toBeInTheDocument();
  });

  it("shows the server's error code and request id when the analysis is rejected", async () => {
    stubObjectUrls();
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "IMAGE_TOO_SMALL",
            message: "The image is smaller than the minimum of 64 pixels per side.",
            details: { min_side: 64 },
            request_id: "req-42",
          },
        },
        422,
      ),
    );
    renderAt(<AnalyzePage />);
    await chooseAndAnalyse();

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The image could not be analysed");
    expect(alert).toHaveTextContent("smaller than the minimum of 64 pixels");
    expect(alert).toHaveTextContent("IMAGE_TOO_SMALL");
    expect(alert).toHaveTextContent("req-42");
    expect(screen.queryByTestId("analysis-view")).not.toBeInTheDocument();
  });
});
