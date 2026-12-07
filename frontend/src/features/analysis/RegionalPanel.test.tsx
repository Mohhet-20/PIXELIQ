import { fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import disagreement from "../../api/__fixtures__/analysis_disagreement.json";
import outOfDistribution from "../../api/__fixtures__/analysis_out_of_distribution.json";
import type { AnalysisResult, RegionalAnalysis, RegionalMapName } from "../../api/types";
import { formatRegional, moveTile } from "../../lib/regional";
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

  it("lets the keyboard move between tiles and reads the focused tile out", async () => {
    const user = userEvent.setup();
    const regions = regionsOf(FLAGGED);
    renderAt(<RegionalPanel regions={regions} />);
    const tiles = screen.getAllByTestId("regional-tile");
    // One tab stop for the whole map (roving focus), not sixteen.
    expect(tiles.filter((tile) => tile.tabIndex === 0)).toHaveLength(1);
    await user.click(tiles[0] as HTMLElement);
    await user.keyboard("{ArrowRight}{ArrowDown}");
    expect(tiles[regions.grid + 1]).toHaveFocus();
    const readout = screen.getByTestId("tile-readout");
    expect(readout).toHaveTextContent(
      `Row 2, column 2: ${formatRegional("noise", valueOf(regions, "noise", regions.grid + 1))}`,
    );
    expect(readout).toHaveTextContent(/Unusual:/);
    expect(tiles[regions.grid + 1]).toHaveAccessibleName(/, unusual$/);
    // The red marker is a separate element, not the outline the focus style replaces, so a focused
    // flagged tile still shows it; tiles that are not flagged have none.
    expect(tiles[regions.grid + 1]?.querySelector("[data-flag-marker]")).not.toBeNull();
  });

  it("marks only flagged tiles", () => {
    renderAt(<RegionalPanel regions={regionsOf(CLEAN)} />);
    const tiles = screen.getAllByTestId("regional-tile");
    expect(tiles.filter((tile) => tile.querySelector("[data-flag-marker]"))).toHaveLength(0);
  });

  it("draws a legend with the clean-training range and explains the outline", () => {
    const regions = regionsOf(CLEAN);
    renderAt(<RegionalPanel regions={regions} />);
    const sharpness = regions.maps.find((m) => m.name === "sharpness");
    expect(
      screen.getByText(formatRegional("sharpness", sharpness?.clean_train_tiles.p01 ?? 0)),
    ).toBeVisible();
    expect(
      screen.getByText(formatRegional("sharpness", sharpness?.clean_train_tiles.p99 ?? 0)),
    ).toBeVisible();
    expect(screen.getByText(/light = low, dark = high/)).toBeInTheDocument();
    expect(screen.getByText(/Red outline and “!” = unusual tile/)).toBeInTheDocument();
  });

  it("offers a map-opacity control only over the uploaded image, and can hide tile values", async () => {
    const user = userEvent.setup();
    const regions = regionsOf(CLEAN);
    const { unmount } = renderAt(<RegionalPanel regions={regions} />);
    expect(screen.queryByRole("slider", { name: /Map opacity/ })).not.toBeInTheDocument();
    unmount();

    renderAt(<RegionalPanel regions={regions} previewUrl="blob:preview" />);
    const slider = screen.getByRole("slider", { name: /Map opacity/ });
    expect(slider).toHaveValue("100");
    const tile = screen.getAllByTestId("regional-tile")[0] as HTMLElement;
    const alpha = () => Number(/rgba\(.*, ([\d.]+)\)/.exec(tile.style.backgroundColor)?.[1]);
    const full = alpha();
    fireEvent.change(slider, { target: { value: "0" } });
    expect(alpha()).toBe(0); // the original image alone, for comparison
    fireEvent.change(slider, { target: { value: "50" } });
    expect(alpha()).toBeCloseTo(full / 2, 2);
    await user.click(screen.getByRole("checkbox", { name: "Show values on tiles" }));
    const label = screen.getAllByTestId("regional-tile")[0]?.querySelector("span");
    expect(label).toHaveClass("sr-only"); // still read by screen readers
  });

  it("moves within the grid and stops at its edges", () => {
    expect(moveTile(0, "ArrowLeft", 4)).toBe(0);
    expect(moveTile(0, "ArrowUp", 4)).toBe(0);
    expect(moveTile(3, "ArrowRight", 4)).toBe(3);
    expect(moveTile(5, "ArrowDown", 4)).toBe(9);
    expect(moveTile(5, "ArrowUp", 4)).toBe(1);
    expect(moveTile(15, "ArrowDown", 4)).toBe(15);
    expect(moveTile(9, "Home", 4)).toBe(0);
    expect(moveTile(0, "End", 4)).toBe(15);
    expect(moveTile(0, "Enter", 4)).toBeNull();
  });
});
