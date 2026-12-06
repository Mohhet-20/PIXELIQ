/** Shared button styles, so every primary and secondary action looks and behaves the same. */
const BASE =
  "inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition-colors " +
  "disabled:cursor-not-allowed disabled:opacity-60";

export const BUTTON = {
  primary: `${BASE} bg-accent text-white shadow-xs hover:bg-accent-strong`,
  secondary: `${BASE} border border-line bg-surface text-ink shadow-xs hover:bg-canvas`,
} as const;
