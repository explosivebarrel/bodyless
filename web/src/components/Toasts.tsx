import { useEffect, useState } from "react";
import { subscribeToasts, type Toast } from "../toast";

export function Toasts() {
  const [items, setItems] = useState<Toast[]>([]);
  useEffect(() => {
    const unsub = subscribeToasts(setItems);
    return () => { unsub(); };
  }, []);
  return (
    <div className="toasts">
      {items.map((t) => (
        <div key={t.id} className={`toast ${t.kind}`}>{t.msg}</div>
      ))}
    </div>
  );
}
