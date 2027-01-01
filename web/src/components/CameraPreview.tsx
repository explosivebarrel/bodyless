import { CSSProperties, memo, useEffect, useRef, useState } from "react";
import { MJPEG_URL } from "../api";

const FPS_CAPS = ["0", "5", "10", "15", "30"];
export const PREVIEW_RESOLUTIONS = [
  "native",
  "1080p",
  "720p",
  "480p",
  "360p",
  "144p",
  "72p",
] as const;

const load = (key: string, fallback: string) =>
  localStorage.getItem(key) ?? fallback;

/** MJPEG <img> that synchronously aborts its HTTP multipart stream on unmount or src change. */
export function MjpegImg({
  src,
  alt,
  className,
  style,
  onError,
  onLoad,
}: {
  src: string;
  alt: string;
  className?: string;
  style?: CSSProperties;
  onError?: () => void;
  onLoad?: () => void;
}) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [hidden, setHidden] = useState(document.hidden);
  const [broken, setBroken] = useState(false);

  useEffect(() => {
    setBroken(false);
  }, [src]);

  useEffect(() => {
    const onVis = () => setHidden(document.hidden);
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  useEffect(() => {
    if (hidden) return;
    const el = imgRef.current;
    return () => {
      if (el) {
        el.src = "";
        el.removeAttribute("src");
      }
    };
  }, [src, hidden]);

  if (hidden) {
    return (
      <div className={className ? `${className} stream-paused` : "stream-paused"} style={style}>
        preview paused (tab hidden)
      </div>
    );
  }

  return (
    <img
      key={src}
      ref={imgRef}
      className={className}
      alt={alt}
      src={src}
      style={broken ? { ...style, display: "none" } : style}
      onError={() => {
        setBroken(true);
        onError?.();
      }}
      onLoad={() => {
        setBroken(false);
        onLoad?.();
      }}
    />
  );
}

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
  const [loaded, setLoaded] = useState(false);
  const [paused, setPaused] = useState(document.hidden);
  const [nonce, setNonce] = useState(0);
  const [res, setRes] = useState(() => load(`${storagePrefix}_res`, "480p"));
  const [fps, setFps] = useState(() => load(`${storagePrefix}_fps`, "0"));
  const retryTimer = useRef<number | undefined>(undefined);

  useEffect(() => {
    setFailed(false);
    setLoaded(false);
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
    if (key === "res") setRes(v);
    else setFps(v);
    setNonce((n) => n + 1); // reattach the stream with the new params
  };

  return (
    <>
      {failed && <div className="stream-dead">camera stream offline — retrying…</div>}
      {paused ? (
        <div className="cam stream-paused">preview paused (tab hidden)</div>
      ) : (
        <MjpegImg
          className="cam"
          alt="camera"
          src={`${url}?res=${res}&fps=${fps}&ts=${nonce}`}
          style={failed || !loaded ? { display: "none" } : undefined}
          onError={() => {
            setFailed(true);
            setLoaded(false);
          }}
          onLoad={() => {
            setFailed(false);
            setLoaded(true);
          }}
        />
      )}
      <div className="row">
        <span className="hint">preview</span>
        <select value={res} onChange={(e) => pick("res", e.target.value)}
                title="preview resolution">
          {PREVIEW_RESOLUTIONS.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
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
