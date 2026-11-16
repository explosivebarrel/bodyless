import { useEffect, useRef, useState } from "react";

/** MJPEG stream with automatic reconnection when the server restarts. */
export function CameraPreview() {
  const [failed, setFailed] = useState(false);
  const [nonce, setNonce] = useState(0);
  const retryTimer = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!failed) return;
    retryTimer.current = window.setTimeout(() => setNonce((n) => n + 1), 2000);
    return () => clearTimeout(retryTimer.current);
  }, [failed, nonce]);

  return (
    <>
      {failed && <div className="stream-dead">camera stream offline — retrying…</div>}
      <img
        className="cam"
        alt="camera"
        src={`/video.mjpeg?ts=${nonce}`}
        onError={() => setFailed(true)}
        onLoad={() => setFailed(false)}
      />
    </>
  );
}
