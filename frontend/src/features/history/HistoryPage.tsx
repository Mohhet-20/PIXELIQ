import { useState } from "react";
import { Link } from "react-router";

import { useHistory } from "../../api/queries";
import type { DefectType, QualityClass, ReliabilityStatus } from "../../api/types";
import { DEFECTS, QUALITY_CLASSES } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { BUTTON } from "../../components/ui/button";
import { PageHeader } from "../../components/ui/PageHeader";
import { EmptyState, ErrorNotice, Spinner } from "../../components/ui/States";
import {
  DEFECT_NAMES,
  QUALITY_NAMES,
  RELIABILITY_NAMES,
  dateTime,
  milliseconds,
  qualityScore,
} from "../../lib/format";
import { QUALITY_TONE, RELIABILITY_TONE } from "../../lib/tones";

const PAGE_SIZE = 20;

function Select<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T | undefined;
  options: readonly { value: T; label: string }[];
  onChange: (value: T | undefined) => void;
}) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted">
      {label}
      <select
        className="min-w-40 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-sm text-ink shadow-xs"
        value={value ?? ""}
        onChange={(event) => {
          onChange(event.target.value === "" ? undefined : (event.target.value as T));
        }}
      >
        <option value="">All</option>
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function HistoryPage() {
  const [offset, setOffset] = useState(0);
  const [qualityClass, setQualityClass] = useState<QualityClass | undefined>();
  const [defect, setDefect] = useState<DefectType | undefined>();
  const [reliability, setReliability] = useState<ReliabilityStatus | undefined>();
  const query = useHistory({ limit: PAGE_SIZE, offset, quality_class: qualityClass, defect, reliability });
  const filtered = Boolean(qualityClass ?? defect ?? reliability);

  const page = query.data;
  const first = page && page.total > 0 ? page.offset + 1 : 0;
  const last = page ? page.offset + page.items.length : 0;

  return (
    <div className="space-y-6">
      <PageHeader title="History">
        Stored results, newest first. Images are not stored, only their measurements and predictions.
      </PageHeader>

      <div
        role="group"
        aria-label="Filters"
        className="flex flex-wrap items-end gap-4 rounded-xl border border-line bg-surface px-4 py-3 shadow-xs"
      >
        <Select
          label="Quality class"
          value={qualityClass}
          options={QUALITY_CLASSES.map((c) => ({ value: c, label: QUALITY_NAMES[c] }))}
          onChange={(value) => {
            setQualityClass(value);
            setOffset(0);
          }}
        />
        <Select
          label="Detected defect"
          value={defect}
          options={DEFECTS.map((d) => ({ value: d, label: DEFECT_NAMES[d] }))}
          onChange={(value) => {
            setDefect(value);
            setOffset(0);
          }}
        />
        <Select
          label="Reliability"
          value={reliability}
          options={(["supported", "limited", "out_of_distribution"] as const).map((r) => ({
            value: r,
            label: RELIABILITY_NAMES[r],
          }))}
          onChange={(value) => {
            setReliability(value);
            setOffset(0);
          }}
        />
      </div>

      {query.isPending ? <Spinner label="Loading history…" /> : null}
      {query.isError ? <ErrorNotice error={query.error} title="The history could not be loaded" /> : null}

      {page && page.items.length === 0 ? (
        <EmptyState title={filtered ? "No analyses match these filters" : "No analyses yet"}>
          {filtered ? (
            "Change or clear the filters."
          ) : (
            <Link to="/" className="font-medium text-accent hover:underline">
              Analyse an image
            </Link>
          )}
        </EmptyState>
      ) : null}

      {page && page.items.length > 0 ? (
        <ul aria-label="Stored analyses" className="space-y-3 sm:hidden">
          {page.items.map((item) => (
            <li
              key={item.id}
              className="rounded-xl border border-line bg-surface px-4 py-3 text-sm shadow-xs"
            >
              <Link to={`/analyses/${item.id}`} className="font-medium text-accent hover:underline">
                {dateTime(item.created_at)}
              </Link>
              <p className="mt-0.5 truncate text-xs text-muted">
                {item.filename ?? "—"} · {item.image_format} {item.width}×{item.height} ·{" "}
                {milliseconds(item.processing_time_ms)}
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                <Badge tone={QUALITY_TONE[item.quality_class]}>{QUALITY_NAMES[item.quality_class]}</Badge>
                <Badge tone="neutral">Score {qualityScore(item.quality_score)}</Badge>
                <Badge tone={RELIABILITY_TONE[item.reliability_status]}>
                  {RELIABILITY_NAMES[item.reliability_status]}
                </Badge>
                {item.disagreement_count > 0 ? (
                  <Badge tone="warn">
                    {item.disagreement_count} disagreement{item.disagreement_count === 1 ? "" : "s"}
                  </Badge>
                ) : null}
              </div>
              <p className="mt-2 text-xs text-muted">
                Detected:{" "}
                {item.detected_defects.length > 0
                  ? item.detected_defects.map((d) => DEFECT_NAMES[d]).join(", ")
                  : "none"}
              </p>
            </li>
          ))}
        </ul>
      ) : null}

      {page && page.items.length > 0 ? (
        <div className="hidden overflow-x-auto rounded-xl border border-line bg-surface shadow-xs sm:block">
          <table className="w-full min-w-[48rem] text-left text-sm">
            <thead className="border-b border-line bg-canvas/60 text-xs text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Analysed</th>
                <th className="px-4 py-2 font-medium">File</th>
                <th className="px-4 py-2 font-medium">Quality</th>
                <th className="px-4 py-2 text-right font-medium">Score</th>
                <th className="px-4 py-2 font-medium">Detected defects</th>
                <th className="px-4 py-2 font-medium">Reliability</th>
                <th className="px-4 py-2 text-right font-medium">Time</th>
              </tr>
            </thead>
            <tbody>
              {page.items.map((item) => (
                <tr key={item.id} className="border-t border-line first:border-t-0 hover:bg-canvas/60">
                  <td className="px-4 py-2 whitespace-nowrap">
                    <Link to={`/analyses/${item.id}`} className="font-medium text-accent hover:underline">
                      {dateTime(item.created_at)}
                    </Link>
                  </td>
                  <td className="max-w-52 truncate px-4 py-2 text-muted">
                    {item.filename ?? "—"}{" "}
                    <span className="text-xs">
                      · {item.image_format} {item.width}×{item.height}
                    </span>
                  </td>
                  <td className="px-4 py-2">
                    <Badge tone={QUALITY_TONE[item.quality_class]}>{QUALITY_NAMES[item.quality_class]}</Badge>
                  </td>
                  <td className="tabular px-4 py-2 text-right">{qualityScore(item.quality_score)}</td>
                  <td className="px-4 py-2 text-muted">
                    {item.detected_defects.length > 0
                      ? item.detected_defects.map((d) => DEFECT_NAMES[d]).join(", ")
                      : "None"}
                    {item.disagreement_count > 0 ? (
                      <span className="ml-2">
                        <Badge tone="warn">
                          {item.disagreement_count} disagreement{item.disagreement_count === 1 ? "" : "s"}
                        </Badge>
                      </span>
                    ) : null}
                  </td>
                  <td className="px-4 py-2">
                    <Badge tone={RELIABILITY_TONE[item.reliability_status]}>
                      {RELIABILITY_NAMES[item.reliability_status]}
                    </Badge>
                  </td>
                  <td className="tabular px-4 py-2 text-right text-muted">
                    {milliseconds(item.processing_time_ms)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      {page && page.total > 0 ? (
        <nav aria-label="Pagination" className="flex items-center justify-between text-sm">
          <p className="tabular text-muted">
            {first}–{last} of {page.total}
          </p>
          <div className="flex gap-2">
            <button
              type="button"
              className={BUTTON.secondary}
              disabled={offset === 0 || query.isFetching}
              onClick={() => {
                setOffset(Math.max(0, offset - PAGE_SIZE));
              }}
            >
              Previous
            </button>
            <button
              type="button"
              className={BUTTON.secondary}
              disabled={last >= page.total || query.isFetching}
              onClick={() => {
                setOffset(offset + PAGE_SIZE);
              }}
            >
              Next
            </button>
          </div>
        </nav>
      ) : null}
    </div>
  );
}
