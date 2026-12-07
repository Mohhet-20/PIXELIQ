import { useEffect } from "react";

export const APP_NAME = "PIXELIQ";

/**
 * Give each page its own browser-tab title, "<page> · PIXELIQ" (WCAG 2.4.2 Page Titled). A screen reader
 * announces the title after client-side navigation, and the tab and history entries name the page.
 */
export function useDocumentTitle(page: string): void {
  useEffect(() => {
    document.title = `${page} · ${APP_NAME}`;
  }, [page]);
}
