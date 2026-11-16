import { useEffect, useRef, useState } from "react";

/** Poll a JSON endpoint on an interval. Never throws: on failure `up` goes
 * false and polling continues (restart-friendly UI contract). */
export function useJsonPoll<T>(url: string, intervalMs: number): {
  data: T | null;
  up: boolean;
} {
  const [data, setData] = useState<T | null>(null);
  const [up, setUp] = useState(false);
  const alive = useRef(true);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    alive.current = true;
    const tick = async () => {
      try {
        const r = await fetch(url);
        if (r.ok) {
          const d = (await r.json()) as T;
          if (alive.current) {
            setData(d);
            setUp(true);
          }
        } else if (alive.current) {
          setUp(false);
        }
      } catch {
        if (alive.current) setUp(false);
      }
      if (alive.current) timer.current = window.setTimeout(tick, intervalMs);
    };
    tick();
    return () => {
      alive.current = false;
      if (timer.current) clearTimeout(timer.current);
    };
  }, [url, intervalMs]);

  return { data, up };
}
