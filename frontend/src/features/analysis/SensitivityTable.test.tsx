import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import type { AnalysisResult, DefectResult } from "../../api/types";
import { pointChange } from "../../lib/format";
import { renderAt } from "../../test/render";
import { DefectCard } from "./DefectCard";

const RESULT = disagreement as AnalysisResult;

function defectOf(type: DefectResult["type"]): DefectResult {
  const defect = RESULT.defects.find((d) => d.type === type);
  if (!defect) throw new Error(`fixture has no ${type}`);
  return defect;
}

describe("Sensitivity in the defect card", () => {
  it("lists each evidence feature, the combined change, and the non-causal note", () => {
    const blur = defectOf("blur");
    const sensitivity = blur.sensitivity;
    if (!sensitivity) throw new Error("fixture has no sensitivity");
    renderAt(<DefectCard defect={blur} />);
    const table = screen.getByRole("table", {
      name: "Presence probability with evidence measurements replaced",
    });
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(1 + sensitivity.single.length + (sensitivity.combined ? 1 : 0));
    for (const change of sensitivity.single) {
      expect(within(table).getByRole("rowheader", { name: change.features[0] })).toBeInTheDocument();
    }
    expect(within(table).getByRole("rowheader", { name: "All together" })).toBeInTheDocument();
    expect(screen.getByText(/It is not a cause in the image/)).toBeInTheDocument();
  });

  it("is omitted for results stored before it existed", () => {
    renderAt(<DefectCard defect={{ ...defectOf("noise"), sensitivity: undefined }} />);
    expect(screen.queryByText("Sensitivity to the evidence")).not.toBeInTheDocument();
  });

  it("formats changes in percentage points", () => {
    expect(pointChange(-0.2843)).toBe("−28.4 pp");
    expect(pointChange(0.051)).toBe("+5.1 pp");
    expect(pointChange(0.0002)).toBe("no change");
  });
});
