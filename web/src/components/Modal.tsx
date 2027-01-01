import { type ReactNode, useEffect } from "react";
import { Icon } from "./Icon";

export function Modal({
  title, onClose, children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <span className="panel-title">{title}</span>
          <button className="chip" onClick={onClose} title="close"><Icon name="close" size={14} /></button>
        </div>
        {children}
      </div>
    </div>
  );
}
