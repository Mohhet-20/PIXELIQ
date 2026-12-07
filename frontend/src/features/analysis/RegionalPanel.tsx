import { useRef, useState } from "react";

import type { RegionalAnalysis, RegionalFlag, RegionalMapName } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { Section } from "../../components/ui/Section";
import { percent } from "../../lib/format";
import { LOG_SCALE, MAP_NAMES, formatRegional, intensity, moveTile, regionalMap } from "../../lib/regional";

function tileName(row: number, col: number): string {
  return `Row ${String(row + 1)}, column ${String(col + 1)}`;
}

interface RegionalPanelProps {
  regions: RegionalAnalysis;
  previewUrl?: string | null;
}

export function RegionalPanel({ regions, previewUrl = null }: RegionalPanelProps) {
  const firstFlagged = regions.flags[0]?.map;
  const [selected, setSelected] = useState<RegionalMapName>(firstFlagged ?? "sharpness");
  const [active, setActive] = useState<number | null>(null);
  const [opacity, setOpacity] = useState(100);
  const [showValues, setShowValues] = useState(true);
  const tileRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const map = regionalMap(regions, selected) ?? regions.maps[0];
  if (map === undefined) return null;
  const rules = Object.fromEntries(regions.rules.map((rule) => [rule.name, rule]));
  const flagsByTile = new Map<number, RegionalFlag[]>();
  for (const flag of regions.flags.filter((f) => f.map === map.name)) {
    flagsByTile.set(flag.tile, [...(flagsByTile.get(flag.tile) ?? []), flag]);
  }
  const overlay = previewUrl !== null;
  const low = map.clean_train_tiles.p01 ?? 0;
  const high = map.clean_train_tiles.p99 ?? 0;
  // The legend runs over the same alpha range as the tiles.
  const legendLow = overlay ? 0.05 : 0.08;
  const legendHigh = overlay ? 0.65 : 0.88;
  const activeValue = active === null ? undefined : map.values[active];

  return (
    <Section
      id="regional"
      title="Regional measurements"
      source={
        "Measurements per tile of a 4 × 4 grid, from the same code as the model's features. Not model " +
        "outputs and not a learned localisation of defects."
      }
    >
      <div className="space-y-4">
        <div role="group" aria-label="Measurement map" className="flex flex-wrap gap-2">
          {regions.maps.map((m) => {
            const count = regions.flags.filter((f) => f.map === m.name).length;
            return (
              <button
                key={m.name}
                type="button"
                aria-pressed={m.name === map.name}
                onClick={() => {
                  setSelected(m.name);
                }}
                className={`rounded-full border px-3 py-1 text-xs font-medium ${
                  m.name === map.name
                    ? "border-accent bg-accent text-white"
                    : "border-line bg-surface text-ink hover:border-accent"
                }`}
              >
                {MAP_NAMES[m.name]}
                {count > 0 ? ` (${count} unusual)` : ""}
              </button>
            );
          })}
        </div>

        <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <figure>
            <div
              className="relative w-full overflow-hidden rounded-lg bg-canvas"
              style={{
                aspectRatio: `${String(regions.analysis_width)} / ${String(regions.analysis_height)}`,
              }}
            >
              {overlay ? (
                <img src={previewUrl} alt="" className="absolute inset-0 h-full w-full object-fill" />
              ) : null}
              <div
                role="group"
                aria-label={`${MAP_NAMES[map.name]} map, ${String(regions.grid)} × ${String(regions.grid)} tiles. Arrow keys move between tiles.`}
                className="absolute inset-0 grid"
                style={{
                  gridTemplateColumns: `repeat(${String(regions.grid)}, minmax(0, 1fr))`,
                  gridTemplateRows: `repeat(${String(regions.grid)}, minmax(0, 1fr))`,
                }}
              >
                {map.values.map((value, index) => {
                  const t = intensity(map, value);
                  const flags = flagsByTile.get(index);
                  const row = Math.floor(index / regions.grid);
                  const col = index % regions.grid;
                  const alpha = (overlay ? 0.05 + 0.6 * t : 0.08 + 0.8 * t) * (opacity / 100);
                  const text = `${tileName(row, col)}: ${formatRegional(map.name, value)} ${map.unit}`;
                  return (
                    <button
                      key={index}
                      ref={(element) => {
                        tileRefs.current[index] = element;
                      }}
                      type="button"
                      data-testid="regional-tile"
                      title={text}
                      aria-label={`${text}${flags ? ", unusual" : ""}`}
                      aria-pressed={active === index}
                      tabIndex={index === (active ?? 0) ? 0 : -1}
                      onClick={() => {
                        setActive(index);
                      }}
                      onFocus={() => {
                        setActive(index);
                      }}
                      onMouseEnter={() => {
                        setActive(index);
                      }}
                      onKeyDown={(event) => {
                        const target = moveTile(index, event.key, regions.grid);
                        if (target === null) return;
                        event.preventDefault();
                        tileRefs.current[target]?.focus();
                      }}
                      className={`relative flex cursor-crosshair items-center justify-center transition-[background-color] duration-150 focus-visible:z-10 focus-visible:outline-3 focus-visible:-outline-offset-3 focus-visible:outline-ink ${
                        active === index ? "ring-2 ring-white ring-inset" : ""
                      }`}
                      style={{ backgroundColor: `rgba(31, 79, 209, ${alpha.toFixed(3)})` }}
                    >
                      {flags ? (
                        // Its own element inside the focus outline and the hover ring, so the red marker
                        // stays visible while the tile is focused or active.
                        <span
                          data-flag-marker=""
                          aria-hidden="true"
                          className="pointer-events-none absolute inset-1 rounded-[2px] border-2 border-alert"
                        />
                      ) : null}
                      <span
                        className={`tabular rounded bg-surface/85 px-1 text-[10px] text-ink ${
                          showValues || flags ? "" : "sr-only"
                        }`}
                      >
                        {flags ? "! " : ""}
                        {formatRegional(map.name, value)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <figcaption className="mt-3 space-y-3 text-xs text-muted">
              <div>
                <div className="flex items-center gap-2">
                  <span className="tabular w-14 shrink-0 text-right">{formatRegional(map.name, low)}</span>
                  <span
                    className="h-2.5 flex-1 rounded-full ring-1 ring-line ring-inset"
                    style={{
                      background: `linear-gradient(to right, rgba(31, 79, 209, ${(legendLow * opacity) / 100}), rgba(31, 79, 209, ${(legendHigh * opacity) / 100}))`,
                    }}
                    aria-hidden="true"
                  />
                  <span className="tabular w-14 shrink-0">{formatRegional(map.name, high)}</span>
                </div>
                <p className="mt-1 text-center">
                  {MAP_NAMES[map.name]} ({map.unit}): light = low, dark = high, scaled to the 1st–99th
                  percentile of tiles in clean training images{LOG_SCALE.has(map.name) ? ", log scale" : ""}.
                  Values beyond the range take the end colour.
                </p>
              </div>
              <p className="flex items-center justify-center gap-2">
                <span
                  className="inline-flex h-4 w-6 items-center justify-center rounded-sm bg-accent/20 text-[9px] font-semibold text-ink outline-2 -outline-offset-2 outline-alert outline-solid"
                  aria-hidden="true"
                >
                  !
                </span>
                Red outline and “!” = unusual tile (beyond a clean-training threshold)
              </p>
              <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-ink">
                {overlay ? (
                  <label className="flex items-center gap-2">
                    Map opacity
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={10}
                      value={opacity}
                      onChange={(event) => {
                        setOpacity(Number(event.target.value));
                      }}
                      className="w-28 accent-accent"
                    />
                    <span className="tabular w-9 text-muted">{opacity}%</span>
                  </label>
                ) : null}
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={showValues}
                    onChange={(event) => {
                      setShowValues(event.target.checked);
                    }}
                    className="h-4 w-4 accent-accent"
                  />
                  Show values on tiles
                </label>
              </div>
            </figcaption>

            <div
              className="mt-3 min-h-14 rounded-lg border border-line bg-canvas/60 px-3 py-2 text-xs"
              aria-live="polite"
              data-testid="tile-readout"
            >
              {activeValue === undefined || active === null ? (
                <p className="text-muted">
                  Point at a tile, or Tab to the map and use the arrow keys, to read its value here.
                </p>
              ) : (
                <>
                  <p className="font-semibold text-ink">
                    {tileName(Math.floor(active / regions.grid), active % regions.grid)}:{" "}
                    <span className="tabular">{formatRegional(map.name, activeValue)}</span> {map.unit}
                  </p>
                  <p className="mt-0.5 text-muted">
                    {activeValue < low
                      ? "Below the 1st percentile of clean training tiles."
                      : activeValue > high
                        ? "Above the 99th percentile of clean training tiles."
                        : "Within the 1st–99th percentile of clean training tiles."}
                    {(flagsByTile.get(active) ?? []).map(
                      (flag) => ` Unusual: ${rules[flag.rule]?.label ?? flag.rule}.`,
                    )}
                  </p>
                </>
              )}
            </div>
          </figure>

          <div className="space-y-3 text-sm">
            <p className="text-ink">{map.description}</p>
            <p className="text-xs text-muted">Relation to the model features: {map.feature_link}.</p>
            {regions.flags.length === 0 ? (
              <p className="text-ink">
                No tile is beyond the clean-training thresholds. That does not rule out a defect.
              </p>
            ) : (
              <div>
                <h3 className="mb-1 text-xs font-semibold text-ink">Unusual tiles (all maps)</h3>
                <ul className="space-y-1.5" aria-label="Unusual tiles">
                  {regions.flags.map((flag) => {
                    const rule = rules[flag.rule];
                    return (
                      <li key={`${flag.rule}-${flag.tile}`} className="flex items-start gap-2">
                        <span className="shrink-0">
                          <Badge tone="warn">Unusual</Badge>
                        </span>
                        <span className="text-ink">
                          {tileName(flag.row, flag.col)}: {rule?.label ?? flag.rule} (
                          {MAP_NAMES[flag.map].toLowerCase()} {formatRegional(flag.map, flag.value)},
                          threshold {rule?.direction === "low" ? "below" : "above"}{" "}
                          {formatRegional(flag.map, flag.threshold)})
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            )}
            <p className="text-xs text-muted">
              Each rule flags at most 1 % of clean training images; at least one rule fires on{" "}
              {percent(regions.clean_validation_any_flag_rate)} of clean validation images.
            </p>
            <ul className="list-disc space-y-1 pl-4 text-xs text-muted">
              {regions.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </div>
        </div>

        <details>
          <summary className="cursor-pointer text-sm font-medium text-accent">
            All tile values as a table
          </summary>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <caption className="sr-only">Regional measurements per tile</caption>
              <thead>
                <tr className="text-muted">
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Tile
                  </th>
                  {regions.maps.map((m) => (
                    <th key={m.name} scope="col" className="py-1 pr-3 font-medium">
                      {MAP_NAMES[m.name]} ({m.unit})
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {regions.tiles.map((_, index) => {
                  const row = Math.floor(index / regions.grid);
                  const col = index % regions.grid;
                  return (
                    <tr key={index} className="border-t border-line">
                      <th scope="row" className="py-1 pr-3 font-normal text-muted">
                        {tileName(row, col)}
                      </th>
                      {regions.maps.map((m) => {
                        const flagged = regions.flags.some((f) => f.map === m.name && f.tile === index);
                        return (
                          <td
                            key={m.name}
                            className={`tabular py-1 pr-3 ${flagged ? "font-semibold text-alert" : ""}`}
                          >
                            {m.values[index] === undefined ? "—" : formatRegional(m.name, m.values[index])}
                            {flagged ? " (unusual)" : ""}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </details>
      </div>
    </Section>
  );
}
