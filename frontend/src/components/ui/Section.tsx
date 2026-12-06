import type { ReactNode } from "react";

interface SectionProps {
  title: string;
  /** Where the numbers in this section come from, shown under the title. */
  source?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function Section({ title, source, actions, children, className = "" }: SectionProps) {
  return (
    <section className={`rounded-xl border border-line bg-surface shadow-xs ${className}`} aria-label={title}>
      <header className="flex flex-wrap items-start justify-between gap-2 border-b border-line px-5 py-3.5">
        <div>
          <h2 className="text-sm font-semibold tracking-tight text-ink">{title}</h2>
          {source ? <p className="mt-0.5 text-xs text-muted">{source}</p> : null}
        </div>
        {actions}
      </header>
      <div className="px-5 py-4">{children}</div>
    </section>
  );
}
