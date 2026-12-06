import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import model from "../../api/__fixtures__/model.json";
import { DEFECTS, type ModelCard } from "../../api/types";
import { DEFECT_NAMES, percent, shortHash } from "../../lib/format";
import { jsonResponse, mockFetch, renderAt } from "../../test/render";
import { ModelPage } from "./ModelPage";

const CARD = model as ModelCard;

describe("ModelPage", () => {
  it("shows the frozen release as reported by the API", async () => {
    const fetchMock = mockFetch(() => jsonResponse(CARD));
    renderAt(<ModelPage />, { path: "/model", pattern: "/model" });

    expect(await screen.findByText(CARD.model_version)).toBeInTheDocument();
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/v1/model");
    // the severity row, not the notes
    expect(screen.getByText(new RegExp(`${CARD.severity.approach}, not calibrated;`))).toBeInTheDocument();
    // Frozen thresholds, rendered from the API values (blur 0.4911 -> 49.1%).
    expect(screen.getByText("49.1%")).toBeInTheDocument();
    // Validation figures are labelled as optimistic, and come from the API rather than the page.
    expect(screen.getByText(/these figures are optimistic/)).toBeInTheDocument();
    expect(screen.getByText(model.validation_summary.defects.macro_f1.toFixed(3))).toBeInTheDocument();
    expect(screen.getByText(/k = 10/)).toBeInTheDocument();
    for (const note of CARD.notes) expect(screen.getByText(note)).toBeInTheDocument();
  });

  it("shows the release identity, every defect head with its threshold, and the severity and quality heads", async () => {
    mockFetch(() => jsonResponse(CARD));
    renderAt(<ModelPage />, { path: "/model", pattern: "/model" });
    await screen.findByText(CARD.model_version);

    // The value cell (<dd>) next to a label cell (<dt>).
    const value = (label: string) => {
      const term = screen.getByText(label, { selector: "dt" });
      const cell = term.nextElementSibling;
      if (!(cell instanceof HTMLElement)) throw new Error(`no value for ${label}`);
      return cell;
    };

    expect(value("Model SHA-256")).toHaveTextContent(`${shortHash(CARD.model_sha256, 24)}…`);
    const schema = value("Feature schema");
    expect(schema).toHaveTextContent(CARD.feature_schema_version);
    expect(schema).toHaveTextContent(`${shortHash(CARD.feature_fingerprint, 24)}…`);
    // The fingerprint is the one the backend's /ready reports for the frozen Phase 2 schema.
    expect(CARD.feature_fingerprint.startsWith("4954989d7cd1")).toBe(true);

    expect(DEFECTS).toHaveLength(6);
    for (const defect of DEFECTS) {
      expect(value(DEFECT_NAMES[defect])).toHaveTextContent(percent(CARD.presence.thresholds[defect]));
    }

    const presence = value("Presence heads");
    expect(presence).toHaveTextContent(CARD.presence.family);
    expect(presence).toHaveTextContent(`calibrated (${CARD.presence.calibration})`);
    expect(presence).toHaveTextContent(CARD.presence.threshold_objective);

    const severity = value("Severity heads");
    expect(severity).toHaveTextContent(CARD.severity.family);
    expect(severity).toHaveTextContent(`${CARD.severity.approach}, not calibrated;`);
    expect(severity).toHaveTextContent(CARD.severity.decision);
    expect(severity).not.toHaveTextContent(/calibrated \(/); // severity never claims a calibrator

    const quality = value("Quality classifier");
    expect(quality).toHaveTextContent(CARD.quality.family);
    expect(quality).toHaveTextContent(`, calibrated (${CARD.quality.calibration})`);

    expect(
      screen.getByText(new RegExp(`flags ${percent(CARD.reliability_rule.validation_flag_rate)}`)),
    ).toBeInTheDocument();
  });

  it("shows a loading state, then an error with its code when the model card is unavailable", async () => {
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "MODEL_UNAVAILABLE",
            message: "The model is not loaded.",
            details: {},
            request_id: "m1",
          },
        },
        503,
      ),
    );
    renderAt(<ModelPage />, { path: "/model", pattern: "/model" });
    expect(screen.getByRole("status")).toHaveTextContent("Loading model information");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Model information is unavailable");
    expect(alert).toHaveTextContent("MODEL_UNAVAILABLE");
  });
});
