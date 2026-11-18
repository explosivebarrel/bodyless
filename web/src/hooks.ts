import { useEffect, useRef, useState } from "react";
import { WS_STATUS_URL } from "./api";

export function useStatusSocket<T>(): { data: T | null; up: boolean } {
  const [data, setData] = useState<T | null>(null);
  const [up, setUp] = useState(false);
  const alive = useRef(true);
  const wsRef = useRef<WebSocket | null>(null);
  const retryTimer = useRef<number | undefined>(undefined);
  const attempt = useRef(0);

  useEffect(() => {
    alive.current = true;

    const connect = () => {
      if (!alive.current) return;
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${protocol}://${window.location.host}${WS_STATUS_URL}`);
      wsRef.current = ws;

      ws.onopen = () => {
        attempt.current = 0;
        if (alive.current) setUp(true);
      };
      ws.onclose = () => {
        if (alive.current) setUp(false);
        // reconnect with capped backoff so the tab survives server restarts
        if (alive.current) {
          const delay = Math.min(1000 * 2 ** attempt.current, 5000);
          attempt.current += 1;
          retryTimer.current = window.setTimeout(connect, delay);
        }
      };
      ws.onmessage = (e) => {
        if (!alive.current) return;
        try {
          setData(JSON.parse(e.data));
        } catch {
          // malformed frame — keep the previous data
        }
      };
    };

    connect();
    return () => {
      alive.current = false;
      if (retryTimer.current) clearTimeout(retryTimer.current);
      wsRef.current?.close();
    };
  }, []);

  return { data, up };
}
