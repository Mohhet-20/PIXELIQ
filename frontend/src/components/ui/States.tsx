import type { ReactNode } from "react";

import { ApiError } from "../../api/client";

export function Spinner({ label }: { label: string }) {
  return (
    <div role="status" aria-live="polite" className="flex items-center gap-3 text-sm text-muted">
      <span
        className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-accent"
        aria-hidden="true"
      />
      {label}
    </div>
  );
}

export function ErrorNotice({ error, title = "Something went wrong" }: { error: unknown; title?: string }) {
  const apiError = error instanceof ApiError ? error : null;
  const message = apiError?.message ?? (error instanceof Error ? error.message : "Unknown error.");
  return (
    <div
      role="alert"
      className="rounded-lg border border-alert/30 bg-alert-soft px-4 py-3 text-sm text-alert"
    >
      <p className="font-semibold">{title}</p>
      <p className="mt-1 text-ink">{message}</p>
      {apiError ? (
        <p className="mt-1 text-xs text-muted">
          Code <span className="font-mono">{apiError.code}</span>
          {apiError.requestId ? (
            <>
              {" "}
              · request <span className="font-mono">{apiError.requestId}</span>
            </>
          ) : null}
        </p>
      ) : null}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-xl border border-dashed border-line bg-surface px-6 py-10 text-center">
      <p className="font-semibold text-ink">{title}</p>
      {children ? <div className="mt-2 text-sm text-muted">{children}</div> : null}
    </div>
  );
}
