import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import jpegGap from "../../api/__fixtures__/analysis_jpeg_gap.json";
import outOfDistribution from "../../api/__fixtures__/analysis_out_of_distribution.json";
import small from "../../api/__fixtures__/analysis_small.json";
import type { AnalysisResult } from "../../api/types";
import { jsonResponse, mockFetch, renderAt } from "../../test/render";
import { AnalysisDetailPage } from "./AnalysisDetailPage";
import { AnalysisView } from "./AnalysisView";

const DISAGREEMENT = disagreement as AnalysisResult;
const OOD = outOfDistribution as AnalysisResult;
const LIMITED = small as AnalysisResult;
const JPEG_GAP = jpegGap as AnalysisResult;

describe("AnalysisView", () => {
  it("renders all six defects with presence and severity kept separate", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    for (const defect of DISAGREEMENT.defects) {
      const card = screen.getByTestId(`defect-${defect.type}`);
      expect(within(card).getByText(/calibrated \(/)).toBeInTheDocument();
      expect(within(card).getByText(/uncalibrated scores/)).toBeInTheDocument();
    }
  });

  it("discloses the presence/severity disagreement on the affected defect only", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    const blur = screen.getByTestId("defect-blur");
    expect(within(blur).getByText("Models disagree")).toBeInTheDocument();
    expect(within(blur).getByText("Presence and severity disagree")).toBeInTheDocument();
    const noise = screen.getByTestId("defect-noise");
    expect(within(noise).queryByText("Models disagree")).not.toBeInTheDocument();
    expect(screen.getByRole("note", { name: "Model disagreement" })).toHaveTextContent("Blur");
  });

  it("shows the quality class from its own classifier with its probabilities", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    expect(screen.getByText(/Separate ML classifier, calibrated/)).toBeInTheDocument();
    expect(screen.getAllByRole("meter").length).toBeGreaterThanOrEqual(3);
    expect(
      screen.getByText(/can indicate a problem none of the presence models detects/),
    ).toBeInTheDocument();
  });

  it("shows the quality score as the expected quality class, described as a model output", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    const { score, probabilities } = DISAGREEMENT.quality;
    // from the real API fixture
    expect(score).toBeCloseTo(100 * probabilities.ACCEPTABLE + 50 * probabilities.DEGRADED, 9);
    expect(screen.getByLabelText("Quality score")).toHaveTextContent(`${String(Math.round(score))}/ 100`);
    expect(screen.getByText(/not a human rating of perceived quality/)).toBeInTheDocument();
    expect(screen.getByText(/chosen equal spacing of the three classes/)).toBeInTheDocument();
  });

  it("flags an out-of-distribution image and lists the measurements outside the training range", () => {
    renderAt(<AnalysisView result={OOD} />);
    expect(screen.getAllByText("Out of distribution").length).toBeGreaterThanOrEqual(1);
    const outside = OOD.reliability.features_outside_training_range[0];
    expect(outside).toBeDefined();
    if (outside) expect(screen.getAllByText(outside.name).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByRole("note", { name: "Model disagreement" })).not.toBeInTheDocument();
    // The rule is presented as a rule with its validation-split setting, never as a measured detector.
    expect(screen.getByText(/A rule, not a probability; .*has not been measured/)).toBeInTheDocument();
    expect(
      screen.getByText(/that rule flags 0\.8\d*% of validation images/, { exact: false }),
    ).toBeInTheDocument();
  });

  it("marks a valid image outside the training conditions as limited and says why", () => {
    renderAt(<AnalysisView result={LIMITED} />);
    expect(screen.getAllByText("Outside some training conditions").length).toBeGreaterThanOrEqual(1);
    const condition = LIMITED.reliability.conditions[0];
    expect(condition?.code).toBe("below_training_resolution");
    if (condition) expect(screen.getByText(condition.message)).toBeInTheDocument();
    expect(screen.getByText("Warning")).toBeInTheDocument();
    // Still a full result: limited reliability does not hide or alter the predictions.
    expect(screen.getAllByTestId(/^defect-/)).toHaveLength(6);
  });

  it("says the image is not stored when no preview is available", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    expect(screen.getByText(/The image itself is not stored/)).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: /Analysed image/ })).not.toBeInTheDocument();
  });
});

describe("AnalysisDetailPage", () => {
  it("loads a saved analysis by id", async () => {
    const fetchMock = mockFetch(() => jsonResponse(DISAGREEMENT));
    renderAt(<AnalysisDetailPage />, { path: `/analyses/${DISAGREEMENT.id}`, pattern: "/analyses/:id" });
    expect(await screen.findByTestId("analysis-view")).toBeInTheDocument();
    expect(fetchMock.mock.calls[0]?.[0]).toBe(`/api/v1/analyses/${DISAGREEMENT.id}`);
  });

  it.each([
    ["an unknown id", "00000000-0000-4000-8000-000000000000", 404, "NOT_FOUND"],
    ["an id that is not a UUID", "missing", 422, "VALIDATION_ERROR"],
  ])("shows a not-found state for %s", async (_label, id, status, code) => {
    mockFetch(() =>
      jsonResponse({ error: { code, message: "Rejected.", details: {}, request_id: "r1" } }, status),
    );
    renderAt(<AnalysisDetailPage />, { path: `/analyses/${id}`, pattern: "/analyses/:id" });
    expect(await screen.findByText("This analysis does not exist")).toBeInTheDocument();
  });

  it("shows other failures as errors, not as a missing analysis", async () => {
    mockFetch(() =>
      jsonResponse(
        { error: { code: "DATABASE_UNAVAILABLE", message: "Unavailable.", details: {}, request_id: "r2" } },
        503,
      ),
    );
    renderAt(<AnalysisDetailPage />, { path: `/analyses/${DISAGREEMENT.id}`, pattern: "/analyses/:id" });
    expect(await screen.findByRole("alert")).toHaveTextContent("DATABASE_UNAVAILABLE");
    expect(screen.queryByText("This analysis does not exist")).not.toBeInTheDocument();
  });
});

describe("AnalysisView with a JPEG between the training's compression bands", () => {
  it("marks only the compression card as uncertain and explains why, without hiding its result", () => {
    renderAt(<AnalysisView result={JPEG_GAP} />);
    const condition = JPEG_GAP.reliability.conditions.find(
      (c) => c.code === "jpeg_quality_between_training_bands",
    );
    expect(JPEG_GAP.reliability.status).toBe("limited");
    expect(condition).toBeDefined();
    if (condition) expect(screen.getByText(condition.message)).toBeInTheDocument();
    const compression = screen.getByTestId("defect-compression");
    expect(within(compression).getByText("Uncertain")).toBeInTheDocument();
    expect(within(compression).getByText(/extrapolated and may be unreliable/)).toBeInTheDocument();
    // The detection itself is still shown.
    expect(within(compression).getByText("Detected")).toBeInTheDocument();
    for (const other of ["blur", "noise", "corruption"]) {
      expect(within(screen.getByTestId(`defect-${other}`)).queryByText("Uncertain")).not.toBeInTheDocument();
    }
  });

  it("shows no compression caution without the condition", () => {
    renderAt(<AnalysisView result={DISAGREEMENT} />);
    expect(within(screen.getByTestId("defect-compression")).queryByText("Uncertain")).not.toBeInTheDocument();
  });
});
