import { memo } from "react";
import { Panel } from "./Panel";
import type { SolveStatus, Tracker } from "../api";

/** Live tracker positions — a fast-changing display isolated from the
 * settings panels (re-renders at stream rate, contains no inputs). */
export const TrackersPanel = memo(function TrackersPanel({
  trackers, scaleM, yawDeg, depthMode, defaultOpen = false,
}: {
  trackers: Tracker[];
  scaleM?: number;
  yawDeg?: number;
  depthMode?: string;
  defaultOpen?: boolean;
}) {
  return (
    <Panel title="Trackers" collapsible defaultOpen={defaultOpen}>
      <table className="segments">
        <tbody>
          {trackers.map((t) => (
            <tr key={t.name}>
              <td>{t.name}</td>
              <td>{t.x.toFixed(3)}</td>
              <td>{t.y.toFixed(3)}</td>
              <td>{t.z.toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="hint">
        {scaleM != null
          ? `scale ${scaleM} · yaw ${yawDeg}° · depth ${depthMode}`
          : ""}
      </div>
    </Panel>
  );
});
