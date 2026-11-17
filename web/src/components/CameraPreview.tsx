import { useEffect, useRef, useState } from "react";

/** MJPEG stream with automatic reconnection when the server restarts.
 * Pauses while the tab is hidden — the raw stream is ~1.3 MB/s and would
 otherwise burn gigabytes in a background tab. */
export function CameraPreview() {
  const [failed, setFailed] = useState(false);
  const [paused, setPaused] = useState(document.hidden);
  const [nonce, setNonce] = useState(0);
  const retryTimer = useRef<number | undefined>(undefined);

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

  return (
    <>
      {failed && <div className="stream-dead">camera stream offline — retrying…</div>}
      {paused ? (
        <div className="cam stream-paused">preview paused (tab hidden)</div>
      ) : (
        <img
          className="cam"
          alt="camera"
          src={`/video.mjpeg?ts=${nonce}`}
          onError={() => setFailed(true)}
          onLoad={() => setFailed(false)}
        />
      )}
    </>
  );
}
