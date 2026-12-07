import type { ReactNode } from "react";

import { ApiError } from "../../api/client";
import { limitText } from "../../lib/limits";
import { Icon } from "./Icon";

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

interface ErrorNoticeProps {
  error: unknown;
  title?: string;
  /** An optional recovery action, such as a retry button. */
  action?: ReactNode;
}

export function ErrorNotice({ error, title = "Something went wrong", action }: ErrorNoticeProps) {
  const apiError = error instanceof ApiError ? error : null;
  const message = apiError?.message ?? (error instanceof Error ? error.message : "Unknown error.");
  const limit = limitText(apiError?.details);
  return (
    <div
      role="alert"
      className="animate-enter rounded-lg border border-alert/30 bg-alert-soft px-4 py-3 text-sm text-alert"
    >
      <p className="flex items-center gap-2 font-semibold">
        <Icon name="warning" className="h-4 w-4 shrink-0" />
        {title}
      </p>
      <p className="mt-1 text-ink">{message}</p>
      {limit ? <p className="mt-1 text-ink">{limit}</p> : null}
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
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-xl border border-dashed border-line bg-surface px-6 py-12 text-center">
      <p className="font-semibold text-ink">{title}</p>
      {children ? <div className="mt-2 text-sm text-muted">{children}</div> : null}
    </div>
  );
}
