import { memo, useState } from "react";
import { api, type OverlayStyle } from "../api";
import { toast } from "../toast";
import { Modal } from "./Modal";

type Field = {
  k: string;
  label: string;
  type: "color" | "range" | "select";
  lo?: number;
  hi?: number;
};

const VIEW_FIELDS: Field[] = [
  { k: "skel_color", label: "skeleton", type: "color" },
  { k: "skel_width", label: "skeleton width", type: "range", lo: 1, hi: 6 },
  { k: "anchor_style", label: "anchor style", type: "select" },
  { k: "anchor_color", label: "anchor", type: "color" },
  { k: "anchor_size_cm", label: "anchor size, cm", type: "range", lo: 5, hi: 40 },
  { k: "floor_color", label: "floor line", type: "color" },
  { k: "floor_width", label: "floor line width", type: "range", lo: 1, hi: 5 },
  { k: "floor_dash_on", label: "dash on, px (0 = solid)", type: "range",
    lo: 0, hi: 12 },
  { k: "floor_dash_off", label: "dash off, px", type: "range", lo: 0, hi: 12 },
];

const CAM_FIELDS = VIEW_FIELDS.map((f) => ({ ...f, k: "cam_" + f.k }));
const ISO_FIELDS = [
  ...VIEW_FIELDS.map((f) => ({ ...f, k: "iso_" + f.k })),
  { k: "iso_camera_color", label: "camera body", type: "color" as const },
];

function fieldRow(f: Field, draft: OverlayStyle,
                  set: (k: keyof OverlayStyle, v: string | number) => void) {
  const key = f.k as keyof OverlayStyle;
  const head = <span className="hint">{f.label}</span>;
  if (f.type === "color") {
    return (
      <label className="row" style={{ justifyContent: "space-between",
                                      marginTop: 2 }}>
        {head}
        <input type="color" value={String(draft[key])}
               onChange={(e) => set(key, e.target.value)} />
      </label>
    );
  }
  if (f.type === "select") {
    return (
      <label className="row" style={{ justifyContent: "space-between",
                                      marginTop: 2 }}>
        {head}
        <select value={String(draft[key])}
                onChange={(e) => set(key, e.target.value)}>
          <option value="circle">circle on floor</option>
          <option value="axes">axes</option>
        </select>
      </label>
    );
  }
  return (
    <label className="row" style={{ justifyContent: "space-between",
                                    marginTop: 2 }}>
      {head}
      <input type="range" min={f.lo} max={f.hi} step={1}
             value={Number(draft[key])}
             onChange={(e) => set(key, Number(e.target.value))} />
      <span style={{ width: 26, textAlign: "right" }}>{Number(draft[key])}</span>
    </label>
  );
}

/** Overlay style editor (accessibility): colors, line widths, dash pattern
 * and the anchor mark style — with SEPARATE settings for the camera
 * preview and the isometric view. Changes POST to /api/config/overlay
 * (persisted in config.overlay) and flow back through the status socket.
 *
 * Rows are rendered as plain JSX (NOT inner function components): the
 * status socket re-renders this modal at 20 Hz, and component types
 * recreated per render remount every input, killing native drag/color
 * interactions mid-gesture. memo compares the overlay JSON — re-renders
 * happen only when the persisted style actually changes. */
export const OverlayModal = memo(function OverlayModal({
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

  const section = (title: string, fields: Field[]) => (
    <div>
      <h4>{title}</h4>
      {fields.map((f) => fieldRow(f, draft, set))}
    </div>
  );

  return (
    <Modal title="Overlay style" onClose={onClose}>
      <div className="overlay-grid">
        {section("Camera preview", CAM_FIELDS)}
        {section("Isometric view", ISO_FIELDS)}
      </div>
      <div className="row" style={{ marginTop: 10 }}>
        <button onClick={apply} disabled={busy}>
          {busy ? "applying…" : "Apply"}
        </button>
      </div>
    </Modal>
  );
}, (a, b) => JSON.stringify(a.overlay) === JSON.stringify(b.overlay));
