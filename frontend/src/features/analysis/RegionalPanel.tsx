import { useState } from "react";

import type { RegionalAnalysis, RegionalFlag, RegionalMapName } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { Section } from "../../components/ui/Section";
import { percent } from "../../lib/format";
import { LOG_SCALE, MAP_NAMES, formatRegional, intensity, regionalMap } from "../../lib/regional";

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
  const map = regionalMap(regions, selected) ?? regions.maps[0];
  if (map === undefined) return null;
  const rules = Object.fromEntries(regions.rules.map((rule) => [rule.name, rule]));
  const flagsByTile = new Map<number, RegionalFlag[]>();
  for (const flag of regions.flags.filter((f) => f.map === map.name)) {
    flagsByTile.set(flag.tile, [...(flagsByTile.get(flag.tile) ?? []), flag]);
  }
  const overlay = previewUrl !== null;

  return (
    <Section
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
              style={{ aspectRatio: `${regions.analysis_width} / ${regions.analysis_height}` }}
            >
              {overlay ? (
                <img src={previewUrl} alt="" className="absolute inset-0 h-full w-full object-fill" />
              ) : null}
              <div
                className="absolute inset-0 grid"
                style={{
                  gridTemplateColumns: `repeat(${regions.grid}, minmax(0, 1fr))`,
                  gridTemplateRows: `repeat(${regions.grid}, minmax(0, 1fr))`,
                }}
                aria-hidden="true"
              >
                {map.values.map((value, index) => {
                  const t = intensity(map, value);
                  const flags = flagsByTile.get(index);
                  const row = Math.floor(index / regions.grid);
                  const col = index % regions.grid;
                  const alpha = overlay ? 0.05 + 0.6 * t : 0.08 + 0.8 * t;
                  return (
                    <div
                      key={index}
                      data-testid="regional-tile"
                      title={`${tileName(row, col)}: ${formatRegional(map.name, value)} ${map.unit}`}
                      className={`relative flex items-center justify-center ${
                        flags ? "outline outline-2 -outline-offset-2 outline-alert" : ""
                      }`}
                      style={{ backgroundColor: `rgba(31, 79, 209, ${alpha.toFixed(3)})` }}
                    >
                      <span className="tabular rounded bg-surface/85 px-1 text-[10px] text-ink">
                        {flags ? "! " : ""}
                        {formatRegional(map.name, value)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
            <figcaption className="mt-2 text-xs text-muted">
              Darker blue = higher {MAP_NAMES[map.name].toLowerCase()}, relative to the 1st–99th percentile of
              tiles in clean training images ({formatRegional(map.name, map.clean_train_tiles.p01 ?? 0)} to{" "}
              {formatRegional(map.name, map.clean_train_tiles.p99 ?? 0)}
              {LOG_SCALE.has(map.name) ? ", log scale" : ""}). Red outline and “!” = unusual tile.
            </figcaption>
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
