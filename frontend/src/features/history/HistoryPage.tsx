import { Link, useSearchParams } from "react-router";

import { useHistory } from "../../api/queries";
import type { DefectType, HistorySort, QualityClass, ReliabilityStatus } from "../../api/types";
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
const RELIABILITY_STATUSES = ["supported", "limited", "out_of_distribution"] as const;
const SORTS: readonly { value: HistorySort; label: string }[] = [
  { value: "-created_at", label: "Newest first" },
  { value: "created_at", label: "Oldest first" },
];

/** A URL parameter if it is one of `allowed`, else undefined (a hand-edited URL cannot send an invalid query). */
function pick<T extends string>(value: string | null, allowed: readonly T[]): T | undefined {
  return allowed.find((option) => option === value);
}

function Select<T extends string>({
  label,
  value,
  options,
  onChange,
  allLabel = "All",
}: {
  label: string;
  value: T | undefined;
  options: readonly { value: T; label: string }[];
  onChange: (value: T | undefined) => void;
  /** The label of the empty choice; null when a value is always chosen. */
  allLabel?: string | null;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs font-medium text-muted">
      {label}
      <select
        className="w-full min-w-40 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-sm font-normal text-ink shadow-xs transition-colors hover:border-faint"
        value={value ?? ""}
        onChange={(event) => {
          onChange(event.target.value === "" ? undefined : (event.target.value as T));
        }}
      >
        {allLabel === null ? null : <option value="">{allLabel}</option>}
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function Disagreements({ count }: { count: number }) {
  if (count === 0) return null;
  return (
    <Badge tone="warn">
      {count} disagreement{count === 1 ? "" : "s"}
    </Badge>
  );
}

export function HistoryPage() {
  // Filters, sort and page live in the URL, so Back, reload and a shared link all keep the same view.
  const [params, setParams] = useSearchParams();
  const qualityClass = pick<QualityClass>(params.get("quality"), QUALITY_CLASSES);
  const defect = pick<DefectType>(params.get("defect"), DEFECTS);
  const reliability = pick<ReliabilityStatus>(params.get("reliability"), RELIABILITY_STATUSES);
  const sort = pick<HistorySort>(params.get("sort"), ["-created_at", "created_at"]) ?? "-created_at";
  const offset = Math.max(0, Math.floor(Number(params.get("offset")) || 0));
  const query = useHistory({
    limit: PAGE_SIZE,
    offset,
    sort,
    quality_class: qualityClass,
    defect,
    reliability,
  });
  const filtered = Boolean(qualityClass ?? defect ?? reliability);

  /** Change parameters; any change other than the page returns to the first page. */
  function update(changes: Record<string, string | undefined>) {
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        for (const [key, value] of Object.entries(changes)) {
          if (value === undefined || value === "") next.delete(key);
          else next.set(key, value);
        }
        if (!("offset" in changes)) next.delete("offset");
        return next;
      },
      { replace: !("offset" in changes) },
    );
  }

  const page = query.data;
  const first = page && page.total > 0 ? page.offset + 1 : 0;
  const last = page ? page.offset + page.items.length : 0;
  const pages = page ? Math.max(1, Math.ceil(page.total / PAGE_SIZE)) : 1;
  const current = Math.floor(offset / PAGE_SIZE) + 1;
  // Showing the previous page's rows while the next page loads (keepPreviousData).
  const stale = query.isPlaceholderData;

  return (
    <div className="space-y-6">
      <PageHeader title="History">
        Stored results. Images are not stored, only their measurements and predictions.
      </PageHeader>

      <div
        role="group"
        aria-label="Filters"
        className="grid gap-4 rounded-xl border border-line bg-surface px-4 py-3 shadow-xs sm:grid-cols-2 lg:flex lg:flex-wrap lg:items-end"
      >
        <Select
          label="Quality class"
          value={qualityClass}
          options={QUALITY_CLASSES.map((c) => ({ value: c, label: QUALITY_NAMES[c] }))}
          onChange={(value) => {
            update({ quality: value });
          }}
        />
        <Select
          label="Detected defect"
          value={defect}
          options={DEFECTS.map((d) => ({ value: d, label: DEFECT_NAMES[d] }))}
          onChange={(value) => {
            update({ defect: value });
          }}
        />
        <Select
          label="Reliability"
          value={reliability}
          options={RELIABILITY_STATUSES.map((r) => ({ value: r, label: RELIABILITY_NAMES[r] }))}
          onChange={(value) => {
            update({ reliability: value });
          }}
        />
        <Select
          label="Order"
          value={sort}
          options={SORTS}
          allLabel={null}
          onChange={(value) => {
            update({ sort: value === "-created_at" ? undefined : value });
          }}
        />
        {filtered ? (
          <button
            type="button"
            className={`${BUTTON.quiet} self-end sm:justify-self-start lg:mb-0.5`}
            onClick={() => {
              update({ quality: undefined, defect: undefined, reliability: undefined });
            }}
          >
            Clear filters
          </button>
        ) : null}
      </div>

      {query.isPending ? <Spinner label="Loading history…" /> : null}
      {query.isError ? <ErrorNotice error={query.error} title="The history could not be loaded" /> : null}

      {page && page.items.length === 0 ? (
        <EmptyState title={filtered ? "No analyses match these filters" : "No analyses yet"}>
          {filtered ? (
            <button
              type="button"
              className={BUTTON.quiet}
              onClick={() => {
                update({ quality: undefined, defect: undefined, reliability: undefined });
              }}
            >
              Clear the filters
            </button>
          ) : (
            <Link to="/" className="font-medium text-accent hover:underline">
              Analyse an image
            </Link>
          )}
        </EmptyState>
      ) : null}

      {page && page.items.length > 0 ? (
        <div
          aria-busy={stale || undefined}
          className={`transition-opacity duration-150 ${stale ? "opacity-60" : ""}`}
        >
          <ul aria-label="Stored analyses" className="space-y-3 sm:hidden">
            {page.items.map((item) => (
              <li
                key={item.id}
                className="relative rounded-xl border border-line bg-surface px-4 py-3 text-sm shadow-xs transition-colors has-[a:hover]:border-accent/50"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    {/* The link covers the whole card (after:inset-0), so the card is one large tap target. */}
                    <Link
                      to={`/analyses/${item.id}`}
                      className="font-medium text-accent after:absolute after:inset-0 after:rounded-xl hover:underline"
                    >
                      {dateTime(item.created_at)}
                    </Link>
                    <p className="mt-0.5 truncate text-xs text-muted">
                      {item.filename ?? "—"} · {item.image_format} {item.width}×{item.height} ·{" "}
                      {milliseconds(item.processing_time_ms)}
                    </p>
                  </div>
                  <p className="shrink-0 text-right">
                    <span className="tabular text-lg font-semibold text-ink">
                      {qualityScore(item.quality_score)}
                    </span>
                    <span className="block text-[11px] text-muted">score</span>
                  </p>
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  <Badge tone={QUALITY_TONE[item.quality_class]}>{QUALITY_NAMES[item.quality_class]}</Badge>
                  <Badge tone={RELIABILITY_TONE[item.reliability_status]}>
                    {RELIABILITY_NAMES[item.reliability_status]}
                  </Badge>
                  <Disagreements count={item.disagreement_count} />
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

          <div className="hidden overflow-x-auto rounded-xl border border-line bg-surface shadow-xs sm:block">
            <table className="w-full min-w-[48rem] text-left text-sm">
              <caption className="sr-only">
                Stored analyses, {sort === "created_at" ? "oldest" : "newest"} first
              </caption>
              <thead className="border-b border-line bg-canvas/60 text-xs text-muted">
                <tr>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Analysed
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    File
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Quality
                  </th>
                  <th scope="col" className="px-4 py-2.5 text-right font-medium">
                    Score
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Detected defects
                  </th>
                  <th scope="col" className="px-4 py-2.5 font-medium">
                    Reliability
                  </th>
                  <th scope="col" className="px-4 py-2.5 text-right font-medium">
                    Time
                  </th>
                </tr>
              </thead>
              <tbody>
                {page.items.map((item) => (
                  <tr
                    key={item.id}
                    className="border-t border-line transition-colors first:border-t-0 hover:bg-canvas/60"
                  >
                    <td className="px-4 py-2.5 whitespace-nowrap">
                      <Link to={`/analyses/${item.id}`} className="font-medium text-accent hover:underline">
                        {dateTime(item.created_at)}
                      </Link>
                    </td>
                    <td className="max-w-52 truncate px-4 py-2.5 text-ink" title={item.filename ?? undefined}>
                      {item.filename ?? "—"}{" "}
                      <span className="text-xs text-muted">
                        · {item.image_format} {item.width}×{item.height}
                      </span>
                    </td>
                    <td className="px-4 py-2.5">
                      <Badge tone={QUALITY_TONE[item.quality_class]}>
                        {QUALITY_NAMES[item.quality_class]}
                      </Badge>
                    </td>
                    <td className="tabular px-4 py-2.5 text-right font-medium text-ink">
                      {qualityScore(item.quality_score)}
                    </td>
                    <td className="px-4 py-2.5 text-muted">
                      {item.detected_defects.length > 0
                        ? item.detected_defects.map((d) => DEFECT_NAMES[d]).join(", ")
                        : "None"}
                      {item.disagreement_count > 0 ? (
                        <span className="ml-2">
                          <Disagreements count={item.disagreement_count} />
                        </span>
                      ) : null}
                    </td>
                    <td className="px-4 py-2.5">
                      <Badge tone={RELIABILITY_TONE[item.reliability_status]}>
                        {RELIABILITY_NAMES[item.reliability_status]}
                      </Badge>
                    </td>
                    <td className="tabular px-4 py-2.5 text-right text-muted">
                      {milliseconds(item.processing_time_ms)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      {page && page.total > 0 ? (
        <nav aria-label="Pagination" className="flex flex-wrap items-center justify-between gap-3 text-sm">
          <p className="text-muted">
            <span className="tabular">
              {first}–{last} of {page.total}
            </span>
            {pages > 1 ? (
              <span className="tabular">
                {" "}
                · page {Math.min(current, pages)} of {pages}
              </span>
            ) : null}
          </p>
          <div className="flex gap-2">
            <button
              type="button"
              className={BUTTON.secondary}
              disabled={offset === 0 || query.isFetching}
              onClick={() => {
                const previous = Math.max(0, offset - PAGE_SIZE);
                update({ offset: previous === 0 ? undefined : String(previous) });
              }}
            >
              Previous
            </button>
            <button
              type="button"
              className={BUTTON.secondary}
              disabled={last >= page.total || query.isFetching}
              onClick={() => {
                update({ offset: String(offset + PAGE_SIZE) });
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
