import type { RegionalAnalysis, RegionalMap, RegionalMapName } from "../api/types";
import { percent } from "./format";

export const MAP_NAMES: Record<RegionalMapName, string> = {
  sharpness: "Sharpness",
  brightness: "Brightness",
  highlight_clip: "Clipped highlights",
  shadow_clip: "Crushed shadows",
  noise: "Noise",
};

/** Maps whose values span orders of magnitude are shaded on a log scale. */
export const LOG_SCALE: ReadonlySet<RegionalMapName> = new Set(["sharpness", "noise"]);

export function formatRegional(map: RegionalMapName, value: number): string {
  if (map === "highlight_clip" || map === "shadow_clip") return percent(value);
  if (map === "brightness") return value.toFixed(1);
  if (Math.abs(value) >= 1000) return Math.round(value).toLocaleString("en-US");
  return value.toPrecision(3);
}

/** 0..1 position of a value between the 1st and 99th percentile of clean training tiles (clamped). */
export function intensity(map: RegionalMap, value: number): number {
  const transform = LOG_SCALE.has(map.name)
    ? (v: number) => Math.log10(Math.max(v, 0) + 1)
    : (v: number) => v;
  const low = transform(map.clean_train_tiles.p01 ?? 0);
  const high = transform(map.clean_train_tiles.p99 ?? 1);
  if (!(high > low)) return 0;
  return Math.min(1, Math.max(0, (transform(value) - low) / (high - low)));
}

export function regionalMap(regions: RegionalAnalysis, name: RegionalMapName): RegionalMap | undefined {
  return regions.maps.find((m) => m.name === name);
}

/** The tile an arrow, Home or End key moves to from `index` in a `grid` × `grid` map, or null for other keys. */
export function moveTile(index: number, key: string, grid: number): number | null {
  const row = Math.floor(index / grid);
  const col = index % grid;
  switch (key) {
    case "ArrowLeft":
      return col > 0 ? index - 1 : index;
    case "ArrowRight":
      return col < grid - 1 ? index + 1 : index;
    case "ArrowUp":
      return row > 0 ? index - grid : index;
    case "ArrowDown":
      return row < grid - 1 ? index + grid : index;
    case "Home":
      return 0;
    case "End":
      return grid * grid - 1;
    default:
      return null;
  }
}
