import type { CSSProperties } from "react";

export function Icon({
  name,
  size = 18,
  filled = false,
  className = "",
  style,
  title,
}: {
  name: string;
  size?: number;
  filled?: boolean;
  className?: string;
  style?: CSSProperties;
  title?: string;
}) {
  return (
    <span
      className={`ms-icon ${filled ? "filled" : ""} ${className}`.trim()}
      aria-hidden="true"
      title={title}
      style={{
        fontSize: size,
        width: size,
        height: size,
        lineHeight: `${size}px`,
        fontVariationSettings: filled ? "'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 20" : "'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 20",
        ...style,
      }}
    >
      {name}
    </span>
  );
}
