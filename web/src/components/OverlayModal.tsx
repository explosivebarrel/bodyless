import { useState } from "react";
import { api, type OverlayStyle } from "../api";
import { toast } from "../toast";
import { Modal } from "./Modal";

/** Overlay style editor (accessibility): colors, line widths, dash pattern
 * and the anchor mark style — shared by the camera preview overlay and the
 * iso view. Changes POST to /api/config/overlay (persisted in
 * config.overlay) and flow back through the status socket. */
export function OverlayModal({
  overlay, onClose, onApplied,
}: {
  overlay: OverlayStyle;
  onClose: () => void;
  onApplied: (o: OverlayStyle) => void;
}) {
  // draft initialized on mount only: status.overlay is a fresh object every
  // WS frame (20 Hz) — syncing from props would wipe the user's edits
  // before they can hit Apply
  const [draft, setDraft] = useState<OverlayStyle>(overlay);
  const [busy, setBusy] = useState(false);

  const set = (k: keyof OverlayStyle, v: string | number) =>
    setDraft((d) => ({ ...d, [k]: v }));

  const apply = async () => {
    setBusy(true);
    try {
      const res = await api.setOverlay(draft);
      onApplied(res.overlay);
      toast("overlay style applied", "ok");
    } catch (e) {
      toast(String(e), "error");
    } finally {
      setBusy(false);
    }
  };

  const ColorRow = ({ label, k }: { label: string;
                                    k: keyof OverlayStyle }) => (
    <label className="row" style={{ justifyContent: "space-between" }}>
      <span>{label}</span>
      <input type="color" value={String(draft[k])}
             onChange={(e) => set(k, e.target.value)} />
    </label>
  );

  const NumRow = ({ label, k, lo, hi, step = 1 }: {
    label: string; k: keyof OverlayStyle; lo: number; hi: number; step?: number;
  }) => (
    <label className="row" style={{ justifyContent: "space-between" }}>
      <span>{label}</span>
      <input type="range" min={lo} max={hi} step={step}
             value={Number(draft[k])}
             onChange={(e) => set(k, Number(e.target.value))} />
      <span style={{ width: 28, textAlign: "right" }}>{Number(draft[k])}</span>
    </label>
  );

  return (
    <Modal title="Overlay style" onClose={onClose}>
      <div style={{ display: "grid", gap: 6 }}>
        <ColorRow label="skeleton" k="skel_color" />
        <NumRow label="skeleton width" k="skel_width" lo={1} hi={6} />
        <ColorRow label="anchor" k="anchor_color" />
        <NumRow label="anchor size, cm" k="anchor_size_cm" lo={5} hi={40} />
        <label className="row" style={{ justifyContent: "space-between" }}>
          <span>anchor style</span>
          <select value={draft.anchor_style}
                  onChange={(e) => set("anchor_style", e.target.value)}>
            <option value="circle">circle on floor</option>
            <option value="axes">axes</option>
          </select>
        </label>
        <ColorRow label="floor line" k="floor_color" />
        <NumRow label="floor line width" k="floor_width" lo={1} hi={5} />
        <NumRow label="dash on, px (0 = solid)" k="floor_dash_on" lo={0}
                hi={12} />
        <NumRow label="dash off, px" k="floor_dash_off" lo={0} hi={12} />
        <ColorRow label="iso camera" k="iso_camera_color" />
        <ColorRow label="iso skeleton" k="iso_skel_color" />
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <button onClick={apply} disabled={busy}>
          {busy ? "applying…" : "Apply"}
        </button>
      </div>
    </Modal>
  );
}
