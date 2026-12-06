import { useId, useState } from "react";
import { Link } from "react-router";

import { useAnalyzeBatch } from "../../api/queries";
import type { BatchItem } from "../../api/types";
import { Badge } from "../../components/ui/Badge";
import { BUTTON } from "../../components/ui/button";
import { Icon } from "../../components/ui/Icon";
import { PageHeader } from "../../components/ui/PageHeader";
import { Section } from "../../components/ui/Section";
import { ErrorNotice, Spinner } from "../../components/ui/States";
import { DEFECT_NAMES, QUALITY_NAMES, RELIABILITY_NAMES, bytes, qualityScore } from "../../lib/format";
import { limitText } from "../../lib/limits";
import { QUALITY_TONE, RELIABILITY_TONE } from "../../lib/tones";
import { ACCEPTED_TYPES, MAX_BATCH_BYTES, MAX_BATCH_FILES, checkBatch, checkFile } from "../../lib/upload";

function ResultRow({ item }: { item: BatchItem }) {
  const name = item.filename ?? `File ${String(item.index + 1)}`;
  if (item.status === "failed" || !item.result) {
    const limit = limitText(item.error?.details);
    return (
      <tr className="border-t border-line align-top" data-testid="batch-row">
        <td className="py-2 pr-3 text-ink">{name}</td>
        <td className="py-2 pr-3">
          <Badge tone="alert">Failed</Badge>
        </td>
        <td className="py-2 pr-3 text-ink" colSpan={4}>
          {item.error?.message ?? "This file was not analysed."} {limit ? <>{limit} </> : null}
          <span className="font-mono text-xs text-muted">{item.error?.code}</span>
        </td>
      </tr>
    );
  }
  const { quality, summary, reliability } = item.result;
  return (
    <tr className="border-t border-line align-top" data-testid="batch-row">
      <td className="py-2 pr-3 text-ink">{name}</td>
      <td className="py-2 pr-3">
        <Badge tone="ok">Analysed</Badge>
      </td>
      <td className="tabular py-2 pr-3 text-ink">
        {qualityScore(quality.score)}{" "}
        <Badge tone={QUALITY_TONE[quality.predicted_class]}>{QUALITY_NAMES[quality.predicted_class]}</Badge>
      </td>
      <td className="py-2 pr-3 text-ink">
        {summary.detected_defects.length > 0
          ? summary.detected_defects.map((d) => DEFECT_NAMES[d]).join(", ")
          : "None detected"}
        {summary.disagreements.length > 0 ? (
          <span className="block text-xs text-warn">Models disagree: {summary.disagreements.length}</span>
        ) : null}
      </td>
      <td className="py-2 pr-3">
        <Badge tone={RELIABILITY_TONE[reliability.status]}>{RELIABILITY_NAMES[reliability.status]}</Badge>
      </td>
      <td className="py-2">
        <Link to={`/analyses/${item.result.id}`} className="text-sm font-medium text-accent hover:underline">
          Open result
        </Link>
      </td>
    </tr>
  );
}

export function BatchPage() {
  const inputId = useId();
  const batch = useAnalyzeBatch();
  const [files, setFiles] = useState<File[]>([]);
  const problems = files.map((file) => checkFile(file));
  const batchProblem = files.length > 0 ? checkBatch(files) : null;
  const ready = files.length > 0 && !batchProblem && !batch.isPending;

  return (
    <div className="space-y-8">
      <PageHeader title="Analyse several images">
        Up to {MAX_BATCH_FILES} images ({bytes(MAX_BATCH_BYTES)} in total). Each image is analysed with the
        same model as a single upload and stored in the history. A file that cannot be analysed is reported on
        its own row; the others are still analysed.
      </PageHeader>

      <div className="max-w-3xl space-y-4">
        <label
          htmlFor={inputId}
          className="flex min-h-32 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-line bg-surface px-6 py-6 text-center transition-colors hover:border-accent/60"
        >
          <span className="mb-1 flex h-10 w-10 items-center justify-center rounded-full bg-accent-soft text-accent">
            <Icon name="upload" />
          </span>
          <span className="text-sm font-semibold text-ink">Choose images</span>
          <span className="text-xs text-muted">JPEG, PNG, WebP or BMP · checked again by the server</span>
          <input
            id={inputId}
            type="file"
            multiple
            accept={ACCEPTED_TYPES.join(",")}
            className="sr-only"
            disabled={batch.isPending}
            onChange={(event) => {
              setFiles(Array.from(event.target.files ?? []));
              batch.reset();
              event.target.value = "";
            }}
          />
        </label>

        {files.length > 0 ? (
          <ul
            className="divide-y divide-line rounded-xl border border-line bg-surface text-sm shadow-xs"
            aria-label="Chosen files"
          >
            {files.map((file, index) => (
              <li key={`${file.name}-${String(index)}`} className="flex flex-wrap gap-x-3 gap-y-1 px-4 py-2">
                <span className="text-ink">{file.name}</span>
                <span className="tabular text-muted">{bytes(file.size)}</span>
                {problems[index] ? (
                  <span className="text-warn">{problems[index]} The server will report it.</span>
                ) : null}
              </li>
            ))}
          </ul>
        ) : null}
        {batchProblem ? (
          <p role="alert" className="text-sm text-alert">
            {batchProblem}
          </p>
        ) : null}

        <button
          type="button"
          disabled={!ready}
          onClick={() => {
            batch.mutate(files);
          }}
          className={BUTTON.primary}
        >
          Analyse {files.length > 0 ? `${String(files.length)} ` : ""}
          {files.length === 1 ? "image" : "images"}
        </button>
        {batch.isPending ? (
          <Spinner label={`Uploading and analysing ${String(files.length)} images…`} />
        ) : null}
        {batch.isError ? <ErrorNotice error={batch.error} title="The batch could not be analysed" /> : null}
      </div>

      {batch.data ? (
        <Section
          title="Batch results"
          source={`${String(batch.data.completed)} of ${String(batch.data.total)} analysed, ${String(batch.data.failed)} failed. Results are stored in the history.`}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Result per file, in upload order</caption>
              <thead>
                <tr className="text-xs text-muted">
                  <th scope="col" className="py-1 pr-3 font-medium">
                    File
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Status
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Quality score / class
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Defects detected
                  </th>
                  <th scope="col" className="py-1 pr-3 font-medium">
                    Reliability
                  </th>
                  <th scope="col" className="py-1 font-medium">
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
