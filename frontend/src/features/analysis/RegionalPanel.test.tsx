import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import outOfDistribution from "../../api/__fixtures__/analysis_out_of_distribution.json";
import type { AnalysisResult, RegionalAnalysis, RegionalMapName } from "../../api/types";
import { formatRegional } from "../../lib/regional";
import { renderAt } from "../../test/render";
import { AnalysisView } from "./AnalysisView";
import { RegionalPanel } from "./RegionalPanel";

function regionsOf(result: AnalysisResult): RegionalAnalysis {
  if (!result.regions) throw new Error("fixture has no regional maps");
  return result.regions;
}

function valueOf(regions: RegionalAnalysis, name: RegionalMapName, tile: number): number {
  const value = regions.maps.find((m) => m.name === name)?.values[tile];
  if (value === undefined) throw new Error(`no ${name} value for tile ${String(tile)}`);
  return value;
}

const CLEAN = disagreement as AnalysisResult;
const FLAGGED = outOfDistribution as AnalysisResult;

describe("RegionalPanel", () => {
  it("draws one tile per grid cell and says the maps are measurements, not detections", () => {
    const regions = regionsOf(CLEAN);
    renderAt(<RegionalPanel regions={regions} />);
    expect(screen.getAllByTestId("regional-tile")).toHaveLength(regions.grid * regions.grid);
    expect(screen.getByText(/not a learned localisation of defects/)).toBeInTheDocument();
    expect(screen.getByText(/No tile is beyond the clean-training thresholds/)).toBeInTheDocument();
  });

  it("lists every flagged tile in text and opens on the flagged map", () => {
    const regions = regionsOf(FLAGGED);
    renderAt(<RegionalPanel regions={regions} />);
    const list = screen.getByRole("list", { name: "Unusual tiles" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(regions.flags.length);
    expect(screen.getByRole("button", { name: /Noise \(16 unusual\)/ })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getAllByTestId("regional-tile")[0]).toHaveAttribute(
      "title",
      expect.stringContaining(formatRegional("noise", valueOf(regions, "noise", 0))),
    );
  });

  it("switches maps and offers every value in a table", async () => {
    const user = userEvent.setup();
    const regions = regionsOf(CLEAN);
    renderAt(<RegionalPanel regions={regions} />);
    await user.click(screen.getByRole("button", { name: "Brightness" }));
    expect(screen.getByRole("button", { name: "Brightness" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getAllByTestId("regional-tile")[5]).toHaveTextContent(
      formatRegional("brightness", valueOf(regions, "brightness", 5)),
    );
    const table = screen.getByRole("table", { name: "Regional measurements per tile" });
    expect(within(table).getAllByRole("row")).toHaveLength(1 + regions.grid * regions.grid);
  });

  it("is omitted for results stored before regional maps existed", () => {
    renderAt(<AnalysisView result={{ ...CLEAN, regions: undefined }} />);
    expect(screen.queryByRole("region", { name: "Regional measurements" })).not.toBeInTheDocument();
    renderAt(<AnalysisView result={CLEAN} />);
    expect(screen.getByRole("region", { name: "Regional measurements" })).toBeInTheDocument();
  });

  it("formats values by unit", () => {
    expect(formatRegional("highlight_clip", 0.25)).toBe("25.0%");
    expect(formatRegional("brightness", 13.567)).toBe("13.6");
    expect(formatRegional("sharpness", 12345.6)).toBe("12,346");
    expect(formatRegional("noise", 2.3456)).toBe("2.35");
  });
});
