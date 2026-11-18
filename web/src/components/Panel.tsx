import { type ReactNode, useState } from "react";

export function Panel({
  title, children, collapsible = false, defaultOpen = true,
}: {
  title: string;
  children: ReactNode;
  collapsible?: boolean;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const toggle = collapsible ? () => setOpen(!open) : undefined;
  return (
    <div className={`panel${collapsible ? " collapsible" : ""}`}>
      <div
        className="panel-title"
        onClick={toggle}
        role={toggle ? "button" : undefined}
      >
        {collapsible && <span className="chev">{open ? "▾" : "▸"}</span>}
        {title}
      </div>
      {/* hidden, not unmounted: collapsing keeps input state alive and the
          MJPEG preview connected */}
      {collapsible
        ? <div style={{ display: open ? undefined : "none" }}>{children}</div>
        : children}
    </div>
  );
}
