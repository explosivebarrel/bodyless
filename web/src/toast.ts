export type ToastKind = "ok" | "error" | "info";

export interface Toast {
  id: number;
  msg: string;
  kind: ToastKind;
}

type Listener = (toasts: Toast[]) => void;

let items: Toast[] = [];
let nextId = 1;
const listeners = new Set<Listener>();

function emit() {
  for (const l of listeners) l([...items]);
}

/** Show a short notification; errors stay longer. */
export function toast(msg: string, kind: ToastKind = "info") {
  const t: Toast = { id: nextId++, msg, kind };
  items = [...items.slice(-4), t];
  emit();
  window.setTimeout(() => {
    items = items.filter((x) => x.id !== t.id);
    emit();
  }, kind === "error" ? 8000 : 4000);
}

export function subscribeToasts(l: Listener) {
  listeners.add(l);
  l([...items]);
  return () => listeners.delete(l);
}
