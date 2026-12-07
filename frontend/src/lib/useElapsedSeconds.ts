import { useEffect, useState } from "react";

/**
 * Whole seconds since `startedAt`, ticking while `active`. A real elapsed time, not a progress estimate: the
 * API answers only when an analysis is complete, so the interface never shows a percentage it cannot know.
 */
export function useElapsedSeconds(active: boolean, startedAt: number): number {
  const [now, setNow] = useState(startedAt);
  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 500);
    return () => {
      window.clearInterval(timer);
    };
  }, [active]);
  return Math.max(0, Math.floor((now - startedAt) / 1000));
}
