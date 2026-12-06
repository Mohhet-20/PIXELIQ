import type { ReactNode } from "react";

/** The title block every page starts with: one h1 and a short description of what the page shows. */
export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="max-w-3xl">
      <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[1.65rem]">{title}</h1>
      {children ? <div className="mt-2 text-sm leading-6 text-muted">{children}</div> : null}
    </header>
  );
}
