import { useCallback, useEffect, useRef, useState } from "react";

export default function WebcamCapture({ onFrame, onError, onLiveChange }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const inFlightRef = useRef(false);
  const [stream, setStream] = useState(null);
  const [liveMode, setLiveMode] = useState(false);

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream]);

  useEffect(
    () => () => {
      streamRef.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  const captureFrame = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.9),
      );
      if (!blob) throw new Error("Could not capture a frame from the camera.");
      await onFrame(blob);
    } catch (error) {
      onError(error.message);
    } finally {
      inFlightRef.current = false;
    }
  }, [onError, onFrame]);

  useEffect(() => {
    if (!liveMode || !stream) return undefined;
    const intervalId = window.setInterval(captureFrame, 400);
    return () => window.clearInterval(intervalId);
  }, [captureFrame, liveMode, stream]);

  async function startCamera() {
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access is not available in this browser.");
      }
      const nextStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "environment" },
      });
      streamRef.current = nextStream;
      setStream(nextStream);
      onError("");
    } catch (error) {
      const message =
        error.name === "NotAllowedError" || error.name === "PermissionDeniedError"
          ? "Camera permission was denied. Allow camera access in your browser settings."
          : error.message || "Could not start the camera.";
      onError(message);
    }
  }

  function stopCamera() {
    setLiveMode(false);
    onLiveChange(false);
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setStream(null);
    if (videoRef.current) videoRef.current.srcObject = null;
  }

  function changeLiveMode(enabled) {
    setLiveMode(enabled);
    onLiveChange(enabled);
  }

  return (
    <section className="space-y-4" aria-label="Webcam capture">
      <div className="relative overflow-hidden rounded-2xl border border-line bg-black">
        {stream ? (
          <video
            ref={videoRef}
            autoPlay
            className="aspect-video w-full scale-x-[-1] object-cover"
            muted
            playsInline
          />
        ) : (
          <div className="grid aspect-video place-items-center px-6 text-center text-sm text-slate-500">
            Start the camera to inspect a live frame.
          </div>
        )}
        {liveMode && (
          <span className="absolute left-3 top-3 inline-flex items-center gap-2 rounded-full bg-red-500/90 px-3 py-1 text-xs font-semibold text-white">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
            LIVE
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-3">
        {stream ? (
          <>
            <button
              className="rounded-xl bg-slate-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-600"
              onClick={stopCamera}
              type="button"
            >
              Stop camera
            </button>
            <button
              className="rounded-xl bg-mint px-4 py-2.5 text-sm font-bold text-ink hover:bg-emerald-300 disabled:opacity-50"
              disabled={liveMode}
              onClick={captureFrame}
              type="button"
            >
              Capture frame
            </button>
            <label className="ml-auto flex cursor-pointer items-center gap-2 text-sm text-slate-300">
              <input
                checked={liveMode}
                className="accent-emerald-400"
                onChange={(event) => changeLiveMode(event.target.checked)}
                type="checkbox"
              />
              Live mode · every 400 ms
            </label>
          </>
        ) : (
          <button
            className="rounded-xl bg-mint px-4 py-2.5 text-sm font-bold text-ink hover:bg-emerald-300"
            onClick={startCamera}
            type="button"
          >
            Start camera
          </button>
        )}
      </div>
    </section>
  );
}
