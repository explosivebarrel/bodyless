import { type ReactNode, useState } from "react";
import { Icon } from "./Icon";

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
        style={collapsible ? { display: "flex", alignItems: "center", gap: 6, marginBottom: open ? 12 : 0 } : undefined}
      >
        {collapsible && (
          <Icon
            name={open ? "expand_more" : "chevron_right"}
            size={18}
            style={{ color: "var(--md-sys-color-on-surface-variant)" }}
          />
        )}
        <span>{title}</span>
      </div>
      {/* hidden, not unmounted: collapsing keeps input state alive and the
          MJPEG preview connected */}
      {collapsible
        ? <div style={{ display: open ? undefined : "none" }}>{children}</div>
        : children}
    </div>
  );
}
