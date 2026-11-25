import { memo, useEffect, useRef, useState } from "react";
import { MJPEG_URL } from "../api";

const FPS_CAPS = ["0", "5", "10", "15", "30"];

const load = (key: string, fallback: string) =>
  localStorage.getItem(key) ?? fallback;

/** MJPEG stream with automatic reconnection when the server restarts.
 * Pauses while the tab is hidden — the raw stream is ~1.3 MB/s and would
 otherwise burn gigabytes in a background tab. Scale/fps caps are per viewer
 (localStorage) and carried as query params the server honors (dedup +
 rate limit happen server-side). */
/** memo: the parent re-renders at stream rate (frame-timing display);
 * this component renders only from its own state, so memo skips the
 * reconciliation entirely and the MJPEG <img> is never touched. */
export const CameraPreview = memo(function CameraPreview({
  url = MJPEG_URL,
  storagePrefix = "preview",
}: {
  url?: string;
  storagePrefix?: string;
}) {
  const [failed, setFailed] = useState(false);
  const [paused, setPaused] = useState(document.hidden);
  const [nonce, setNonce] = useState(0);
  const [scale, setScale] = useState(() => load(`${storagePrefix}_scale`, "1"));
  const [fps, setFps] = useState(() => load(`${storagePrefix}_fps`, "0"));
  const retryTimer = useRef<number | undefined>(undefined);

  useEffect(() => {
    setFailed(false);
    setNonce((n) => n + 1);
  }, [url]);

  useEffect(() => {
    const onVis = () => setPaused(document.hidden);
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  useEffect(() => {
    if (!failed || paused) return;
    retryTimer.current = window.setTimeout(() => setNonce((n) => n + 1), 2000);
    return () => clearTimeout(retryTimer.current);
  }, [failed, nonce, paused]);

  const pick = (key: string, v: string) => {
    localStorage.setItem(`${storagePrefix}_${key}`, v);
    if (key === "scale") setScale(v);
    else setFps(v);
    setNonce((n) => n + 1); // reattach the stream with the new params
  };

  return (
    <>
      {failed && <div className="stream-dead">camera stream offline — retrying…</div>}
      {paused ? (
        <div className="cam stream-paused">preview paused (tab hidden)</div>
      ) : (
        <img
          className="cam"
          alt="camera"
          src={`${url}?scale=${scale}&fps=${fps}&ts=${nonce}`}
          onError={() => setFailed(true)}
          onLoad={() => setFailed(false)}
        />
      )}
      <div className="row">
        <span className="hint">preview</span>
        <select value={scale} onChange={(e) => pick("scale", e.target.value)}
                title="preview resolution">
          <option value="1">full</option>
          <option value="0.5">½</option>
          <option value="0.25">¼</option>
        </select>
        <select value={fps} onChange={(e) => pick("fps", e.target.value)}
                title="max preview fps">
          {FPS_CAPS.map((f) => (
            <option key={f} value={f}>
              {f === "0" ? "fps: all" : `${f} fps`}
            </option>
          ))}
        </select>
      </div>
    </>
  );
});
