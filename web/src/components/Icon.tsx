import type { CSSProperties } from "react";

export function Icon({
  name,
  size = 18,
  className = "",
  style,
  title,
}: {
  name: string;
  size?: number;
  className?: string;
  style?: CSSProperties;
  title?: string;
}) {
  return (
    <span
      className={`ms-icon ${className}`.trim()}
      aria-hidden="true"
      title={title}
      style={{
        fontSize: size,
        width: size,
        height: size,
        lineHeight: `${size}px`,
        ...style,
      }}
    >
      {name}
    </span>
  );
}
