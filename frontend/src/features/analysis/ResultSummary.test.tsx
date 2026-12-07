import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import jpeg from "../../api/__fixtures__/analysis_jpeg.json";
import outOfDistribution from "../../api/__fixtures__/analysis_out_of_distribution.json";
import type { AnalysisResult } from "../../api/types";
import { percent, qualityScore } from "../../lib/format";
import { renderAt } from "../../test/render";
import { AnalysisView } from "./AnalysisView";

const JPEG = jpeg as AnalysisResult;
const OOD = outOfDistribution as AnalysisResult;
const NONE = disagreement as AnalysisResult;

describe("Result summary", () => {
  it("states the class, score and the classifier's own probability first", () => {
    renderAt(<AnalysisView result={JPEG} />);
    const summary = screen.getByTestId("result-summary");
    expect(within(summary).getByRole("heading", { level: 2, name: "Defective" })).toBeInTheDocument();
    expect(summary).toHaveTextContent(`${qualityScore(JPEG.quality.score)} / 100 score`);
    expect(summary).toHaveTextContent(
      `Classifier probability ${percent(JPEG.quality.probabilities.DEFECTIVE)}, calibrated on synthetic`,
    );
  });

  it("lists each detected defect with its probability and an uncalibrated severity", () => {
    renderAt(<AnalysisView result={JPEG} />);
    const list = screen.getByRole("list", { name: "Detected defects" });
    const items = within(list).getAllByRole("listitem");
    expect(items.map((item) => item.textContent)).toEqual(
      JPEG.defects
        .filter((d) => d.presence.detected)
        .map((d) => expect.stringContaining(percent(d.presence.probability)) as unknown),
    );
    expect(screen.getByRole("heading", { name: "2 of 6 defects detected" })).toBeInTheDocument();
  });

  it("never presents confidence as accuracy", () => {
    renderAt(<AnalysisView result={JPEG} />);
    expect(screen.getByTestId("result-summary")).toHaveTextContent(
      /Probabilities are model outputs, not guarantees.*accuracy on real photographs has not been measured/,
    );
    // Even a supported result is described as usable, not as certainly correct.
    expect(screen.getByText(/makes the result usable, not certainly correct/)).toBeInTheDocument();
  });

  it("puts an out-of-distribution warning in the summary", () => {
    renderAt(<AnalysisView result={OOD} />);
    const summary = screen.getByTestId("result-summary");
    expect(summary).toHaveTextContent("Out of distribution");
    expect(summary).toHaveTextContent(/predictions below are unsupported/);
  });

  it("says a defect can still be missed when none is detected, and links to each section", () => {
    renderAt(<AnalysisView result={NONE} />);
    expect(screen.getByRole("heading", { name: "No defect detected" })).toBeInTheDocument();
    expect(screen.getByText(/A defect can still be missed/)).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Result sections" });
    for (const link of within(nav).getAllByRole("link")) {
      const target = link.getAttribute("href")?.slice(1) ?? "";
      expect(document.getElementById(target)).not.toBeNull();
    }
  });

  it("orders detected defect cards first", () => {
    renderAt(<AnalysisView result={JPEG} />);
    const cards = screen.getAllByTestId(/^defect-/).map((card) => card.dataset.testid);
    expect(cards.slice(0, 2)).toEqual(["defect-blur", "defect-compression"]);
    expect(cards).toHaveLength(6);
  });

  it("opens the analysed image at full size in a dialog and closes it", async () => {
    const user = userEvent.setup();
    renderAt(<AnalysisView result={JPEG} previewUrl="blob:preview" />);
    const dialog = screen.getByRole("dialog", { hidden: true });
    expect(dialog).not.toHaveAttribute("open");
    await user.click(screen.getByRole("button", { name: "View full size" }));
    expect(dialog).toHaveAttribute("open");
    expect(within(dialog).getByRole("img")).toHaveAttribute("src", "blob:preview");
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(dialog).not.toHaveAttribute("open");
  });
});
