/** Shared button styles, so every primary and secondary action looks and behaves the same. */
const BASE =
  "inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold " +
  "transition-[background-color,border-color,color,box-shadow] duration-150 " +
  "disabled:cursor-not-allowed disabled:opacity-60";

export const BUTTON = {
  primary: `${BASE} bg-accent text-white shadow-xs hover:bg-accent-strong active:bg-accent-strong`,
  secondary: `${BASE} border border-line bg-surface text-ink shadow-xs hover:border-faint hover:bg-canvas`,
  /** A quiet text action inside a panel (remove, clear, reset). */
  quiet:
    "inline-flex items-center gap-1 rounded-md px-2 py-1 text-sm font-medium text-accent " +
    "transition-colors hover:bg-accent-soft disabled:cursor-not-allowed disabled:opacity-60",
} as const;
