import type { ReactNode } from "react";
import { useDocumentTitle } from "../../lib/useDocumentTitle";

/**
 * The title block every page starts with: one h1 and a short description of what the page shows. The h1
 * also names the browser tab.
 */
export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  useDocumentTitle(title);
  return (
    <header className="max-w-3xl">
      <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[1.65rem]">{title}</h1>
      {children ? <div className="mt-2 text-sm leading-6 text-muted">{children}</div> : null}
    </header>
  );
}
