/** A few 20 px line icons (decorative: always next to a text label, so hidden from assistive technology). */
const PATHS = {
  upload: "M10 13V4m0 0L6.5 7.5M10 4l3.5 3.5M4 13v2a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1v-2",
  image: "M4 5h12v10H4zM4 13l3.5-3.5L11 13m-1.5-1.5L12 10l4 4M12.5 7.5h.01",
  warning: "M10 4 3 16h14L10 4Zm0 5v3m0 2.5h.01",
  info: "M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14Zm0-7.5V14m0-7.5h.01",
  check: "M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14Zm-3-7 2 2 4-4",
  close: "M6 6l8 8M14 6l-8 8",
  expand: "M4 8V4h4M16 12v4h-4M4 4l5 5M16 16l-5-5",
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name, className = "h-5 w-5" }: { name: IconName; className?: string }) {
  return (
    <svg
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
      focusable="false"
    >
      <path d={PATHS[name]} />
    </svg>
  );
}
