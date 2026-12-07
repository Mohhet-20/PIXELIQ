import { useState } from "react";
import { Link } from "react-router";

import { isTransient } from "../../api/client";
import { useAnalyzeBatch } from "../../api/queries";
import type { BatchItem, BatchResult } from "../../api/types";
import { QUALITY_CLASSES } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { BUTTON } from "../../components/ui/button";
import { FileDrop } from "../../components/ui/FileDrop";
import { Icon } from "../../components/ui/Icon";
import { PageHeader } from "../../components/ui/PageHeader";
import { Section } from "../../components/ui/Section";
import { ErrorNotice, Spinner } from "../../components/ui/States";
import { DEFECT_NAMES, QUALITY_NAMES, RELIABILITY_NAMES, bytes, qualityScore } from "../../lib/format";
import { limitText } from "../../lib/limits";
import { QUALITY_TONE, RELIABILITY_TONE } from "../../lib/tones";
import { MAX_BATCH_BYTES, MAX_BATCH_FILES, checkBatch, checkFile } from "../../lib/upload";
import { useElapsedSeconds } from "../../lib/useElapsedSeconds";

/** Same name, size and modification time: the same file chosen twice. */
function sameFile(a: File, b: File): boolean {
  return a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
}

function ResultRow({ item }: { item: BatchItem }) {
  const name = item.filename ?? `File ${String(item.index + 1)}`;
  if (item.status === "failed" || !item.result) {
    const limit = limitText(item.error?.details);
    return (
      <tr className="border-t border-line align-top" data-testid="batch-row">
        <td className="max-w-48 py-2.5 pr-3 break-words text-ink">{name}</td>
        <td className="py-2.5 pr-3">
          <Badge tone="alert">Failed</Badge>
        </td>
        <td className="py-2.5 pr-3 text-ink" colSpan={4}>
          {item.error?.message ?? "This file was not analysed."} {limit ? <>{limit} </> : null}
          <span className="font-mono text-xs text-muted">{item.error?.code}</span>
        </td>
      </tr>
    );
  }
  const { quality, summary, reliability } = item.result;
  return (
    <tr
      className="border-t border-line align-top transition-colors hover:bg-canvas/60"
      data-testid="batch-row"
    >
      <td className="max-w-48 py-2.5 pr-3 break-words text-ink">{name}</td>
      <td className="py-2.5 pr-3">
        <Badge tone="ok">Analysed</Badge>
      </td>
      <td className="tabular py-2.5 pr-3 whitespace-nowrap text-ink">
        <span className="mr-1.5 font-semibold">{qualityScore(quality.score)}</span>
        <Badge tone={QUALITY_TONE[quality.predicted_class]}>{QUALITY_NAMES[quality.predicted_class]}</Badge>
      </td>
      <td className="py-2.5 pr-3 text-ink">
        {summary.detected_defects.length > 0
          ? summary.detected_defects.map((d) => DEFECT_NAMES[d]).join(", ")
          : "None detected"}
        {summary.disagreements.length > 0 ? (
          <span className="block text-xs text-warn">Models disagree: {summary.disagreements.length}</span>
        ) : null}
      </td>
      <td className="py-2.5 pr-3">
        <Badge tone={RELIABILITY_TONE[reliability.status]}>{RELIABILITY_NAMES[reliability.status]}</Badge>
      </td>
      <td className="py-2.5 whitespace-nowrap">
        <Link to={`/analyses/${item.result.id}`} className="text-sm font-medium text-accent hover:underline">
          Open result
        </Link>
      </td>
    </tr>
  );
}

/** Counts taken directly from the batch response: how many images fell in each class, and how many to doubt. */
function BatchSummary({ batch }: { batch: BatchResult }) {
  const analysed = batch.items.flatMap((item) => (item.result ? [item.result] : []));
  const outside = analysed.filter((r) => r.reliability.status !== "supported").length;
  const withDefects = analysed.filter((r) => r.summary.detected_defects.length > 0).length;
  return (
    <dl className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6" aria-label="Batch summary">
      {QUALITY_CLASSES.map((cls) => (
        <div key={cls} className="rounded-lg border border-line bg-canvas/50 px-3 py-2">
          <dt className="text-xs text-muted">{QUALITY_NAMES[cls]}</dt>
          <dd className="tabular text-lg font-semibold text-ink">
            {analysed.filter((r) => r.quality.predicted_class === cls).length}
          </dd>
        </div>
      ))}
      <div className="rounded-lg border border-line bg-canvas/50 px-3 py-2">
        <dt className="text-xs text-muted">With a detected defect</dt>
        <dd className="tabular text-lg font-semibold text-ink">{withDefects}</dd>
      </div>
      <div className="rounded-lg border border-line bg-canvas/50 px-3 py-2">
        <dt className="text-xs text-muted">Outside training conditions</dt>
        <dd className="tabular text-lg font-semibold text-ink">{outside}</dd>
      </div>
      <div
        className={`rounded-lg border px-3 py-2 ${batch.failed > 0 ? "border-alert/30 bg-alert-soft" : "border-line bg-canvas/50"}`}
      >
        <dt className={`text-xs ${batch.failed > 0 ? "text-alert" : "text-muted"}`}>Not analysed</dt>
        <dd className="tabular text-lg font-semibold text-ink">{batch.failed}</dd>
      </div>
    </dl>
  );
}

export function BatchPage() {
  const batch = useAnalyzeBatch();
  const [files, setFiles] = useState<File[]>([]);
  const [startedAt, setStartedAt] = useState(() => Date.now());
  const elapsed = useElapsedSeconds(batch.isPending, startedAt);
  const problems = files.map((file) => checkFile(file));
  const batchProblem = files.length > 0 ? checkBatch(files) : null;
  const ready = files.length > 0 && !batchProblem && !batch.isPending;
  // The current selection has already been analysed: a further click must be a deliberate "Analyse again".
  const alreadyAnalysed = batch.isSuccess && batch.variables === files;

  const buttonLabel = alreadyAnalysed
    ? "Analyse again"
    : files.length === 0
      ? "Analyse images"
      : `Analyse ${String(files.length)} ${files.length === 1 ? "image" : "images"}`;

  function change(next: File[]) {
    setFiles(next);
    batch.reset();
  }

  function start() {
    if (batch.isPending) return;
    setStartedAt(Date.now());
    batch.mutate(files);
  }

  return (
    <div className="space-y-8">
      <PageHeader title="Analyse several images">
        Up to {MAX_BATCH_FILES} images ({bytes(MAX_BATCH_BYTES)} in total). Each image is analysed with the
        same model as a single upload and stored in the history. A file that cannot be analysed is reported on
        its own row; the others are still analysed.
      </PageHeader>

      <div className="max-w-3xl space-y-4">
        <FileDrop
          title="Choose images"
          hint="Drop images here or click to choose · JPEG, PNG, WebP or BMP · checked again by the server"
          multiple
          compact
          disabled={batch.isPending}
          onFiles={(chosen) => {
            // New choices are added to the list; a file chosen twice is kept once.
            change([...files, ...chosen.filter((file) => !files.some((kept) => sameFile(kept, file)))]);
          }}
        />

        {files.length > 0 ? (
          <div className="overflow-hidden rounded-xl border border-line bg-surface shadow-xs">
            <div className="flex items-center justify-between gap-3 border-b border-line bg-canvas/50 px-4 py-2 text-xs text-muted">
              <span className="tabular">
                {files.length} file{files.length === 1 ? "" : "s"} ·{" "}
                {bytes(files.reduce((sum, file) => sum + file.size, 0))} of {bytes(MAX_BATCH_BYTES)}
              </span>
              <button
                type="button"
                className={BUTTON.quiet}
                disabled={batch.isPending}
                onClick={() => {
                  change([]);
                }}
              >
                Clear all
              </button>
            </div>
            <ul className="divide-y divide-line text-sm" aria-label="Chosen files">
              {files.map((file, index) => (
                <li
                  key={`${file.name}-${String(file.size)}-${String(file.lastModified)}`}
                  className="flex items-center gap-3 px-4 py-2"
                >
                  <span className="flex min-w-0 flex-1 flex-wrap gap-x-3 gap-y-0.5">
                    <span className="min-w-0 truncate text-ink">{file.name}</span>
                    <span className="tabular text-muted">{bytes(file.size)}</span>
                    {problems[index] ? (
                      <span className="flex basis-full items-start gap-1 text-xs text-warn">
                        <Icon name="warning" className="h-3.5 w-3.5 shrink-0 translate-y-px" />
                        {problems[index]} The server will report it.
                      </span>
                    ) : null}
                  </span>
                  <button
                    type="button"
                    className="shrink-0 rounded-md p-1 text-muted transition-colors hover:bg-canvas hover:text-ink disabled:opacity-60"
                    aria-label={`Remove ${file.name}`}
                    disabled={batch.isPending}
                    onClick={() => {
                      change(files.filter((_, i) => i !== index));
                    }}
                  >
                    <Icon name="close" className="h-4 w-4" />
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        {batchProblem ? (
          <p
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-alert/30 bg-alert-soft px-3 py-2 text-sm text-alert"
          >
            <Icon name="warning" className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{batchProblem}</span>
          </p>
        ) : null}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!ready}
            onClick={start}
            className={alreadyAnalysed ? BUTTON.secondary : BUTTON.primary}
          >
            {buttonLabel}
          </button>
          {alreadyAnalysed ? (
            <span className="flex items-center gap-1 text-xs text-ok">
              <Icon name="check" className="h-4 w-4" />
              Results shown below
            </span>
          ) : null}
        </div>
        {batch.isPending ? (
          <div className="rounded-lg border border-line bg-surface px-4 py-3 shadow-xs">
            <Spinner label={`Uploading and analysing ${String(files.length)} images… ${String(elapsed)} s`} />
            <p className="mt-1 pl-7 text-xs text-muted">
              The server answers once every image is done; it reports no per-image progress.
            </p>
          </div>
        ) : null}
        {batch.isError ? (
          <ErrorNotice
            error={batch.error}
            title="The batch could not be analysed"
            action={
              isTransient(batch.error) ? (
                <button type="button" className={BUTTON.secondary} onClick={start}>
                  Try again
                </button>
              ) : null
            }
          />
        ) : null}
      </div>

      {batch.data ? (
        <Section
          className="animate-enter"
          title="Batch results"
          source={`${String(batch.data.completed)} of ${String(batch.data.total)} analysed, ${String(batch.data.failed)} failed. Results are stored in the history.`}
        >
          <BatchSummary batch={batch.data} />
          <div className="-mx-5 overflow-x-auto px-5">
            <table className="w-full min-w-[44rem] text-left text-sm">
              <caption className="sr-only">Result per file, in upload order</caption>
              <thead>
                <tr className="text-xs text-muted">
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    File
                  </th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    Status
                  </th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    Quality score / class
                  </th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    Defects detected
                  </th>
                  <th scope="col" className="py-1.5 pr-3 font-medium">
                    Reliability
                  </th>
                  <th scope="col" className="py-1.5 font-medium">
                    <span className="sr-only">Link</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {batch.data.items.map((item) => (
                  <ResultRow key={item.index} item={item} />
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      ) : null}
    </div>
  );
}
