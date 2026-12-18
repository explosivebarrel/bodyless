import { useState } from "react";
import { api, type OverlayStyle } from "../api";
import { toast } from "../toast";
import { Modal } from "./Modal";

export function PrivacyModal({
  overlay,
  onClose,
}: {
  overlay: OverlayStyle;
  onClose: () => void;
}) {
  const [blurBody, setBlurBody] = useState(overlay.privacy_blur_body ?? true);
  const [blurHead, setBlurHead] = useState(overlay.privacy_blur_head ?? true);
  const [mosaicPx, setMosaicPx] = useState(overlay.privacy_mosaic_px ?? 16);
  const [posterizeLv, setPosterizeLv] = useState(overlay.privacy_posterize_levels ?? 4);
  const [contoursEdge, setContoursEdge] = useState(overlay.privacy_contours_edge ?? 45);
  const [busy, setBusy] = useState(false);

  const push = (patch: Partial<OverlayStyle>) => {
    setBusy(true);
    api
      .setOverlay(patch)
      .then(() => toast("Настройки приватности обновлены", "ok"))
      .catch((e) => toast(String(e), "error"))
      .finally(() => setBusy(false));
  };

  return (
    <Modal title="Настройки приватности (Privacy)" onClose={onClose}>
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="muted" style={{ fontSize: 12 }}>
          Для <b>Body Mosaic</b> можно оставить блюр только на голове/лице, отключив блюр тела (если человек потеряется в кадре, failsafe всё равно скроет весь кадр).
        </div>

        <label className="check">
          <input
            type="checkbox"
            checked={blurHead}
            disabled={busy}
            onChange={(e) => {
              const v = e.target.checked;
              setBlurHead(v);
              push({ privacy_blur_head: v });
            }}
          />
          Блюрить голову и лицо (Body Mosaic)
        </label>

        <label className="check">
          <input
            type="checkbox"
            checked={blurBody}
            disabled={busy}
            onChange={(e) => {
              const v = e.target.checked;
              setBlurBody(v);
              push({ privacy_blur_body: v });
            }}
          />
          Блюрить тело и конечности (Body Mosaic)
        </label>

        <label className="row" style={{ justifyContent: "space-between", gap: 10 }}>
          <span className="hint">Размер пикселей мозаики ({mosaicPx} px)</span>
          <input
            type="range"
            min={6}
            max={48}
            step={2}
            value={mosaicPx}
            onChange={(e) => setMosaicPx(Number(e.target.value))}
            onMouseUp={() => push({ privacy_mosaic_px: mosaicPx })}
            onTouchEnd={() => push({ privacy_mosaic_px: mosaicPx })}
          />
        </label>

        <label className="row" style={{ justifyContent: "space-between", gap: 10 }}>
          <span className="hint">Уровни Posterize ({posterizeLv})</span>
          <input
            type="range"
            min={2}
            max={8}
            step={1}
            value={posterizeLv}
            onChange={(e) => setPosterizeLv(Number(e.target.value))}
            onMouseUp={() => push({ privacy_posterize_levels: posterizeLv })}
            onTouchEnd={() => push({ privacy_posterize_levels: posterizeLv })}
          />
        </label>

        <label className="row" style={{ justifyContent: "space-between", gap: 10 }}>
          <span className="hint">Чувствительность Contours ({contoursEdge})</span>
          <input
            type="range"
            min={15}
            max={120}
            step={5}
            value={contoursEdge}
            onChange={(e) => setContoursEdge(Number(e.target.value))}
            onMouseUp={() => push({ privacy_contours_edge: contoursEdge })}
            onTouchEnd={() => push({ privacy_contours_edge: contoursEdge })}
          />
        </label>
      </div>
    </Modal>
  );
}
