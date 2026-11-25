import { useCallback, useEffect, useRef, useState } from "react";
import BoundingBoxCanvas from "./components/BoundingBoxCanvas.jsx";
import ComplianceBanner from "./components/ComplianceBanner.jsx";
import ConfidenceBars from "./components/ConfidenceBars.jsx";
import ConfidenceSlider from "./components/ConfidenceSlider.jsx";
import Dropzone from "./components/Dropzone.jsx";
import ExampleGallery from "./components/ExampleGallery.jsx";
import HealthBadge from "./components/HealthBadge.jsx";
import LatencyBadge from "./components/LatencyBadge.jsx";
import ModelInfoPanel from "./components/ModelInfoPanel.jsx";
import WebcamCapture from "./components/WebcamCapture.jsx";
import { predict } from "./services/api.js";

const tabs = ["Upload", "Gallery", "Webcam"];

export default function App() {
  const [activeTab, setActiveTab] = useState("Upload");
  const [confidence, setConfidence] = useState(0.4);
  const [media, setMedia] = useState(null);
  const [result, setResult] = useState(null);
  const [clientLatencyMs, setClientLatencyMs] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [liveMode, setLiveMode] = useState(false);
  const [fps, setFps] = useState(0);
  const mediaRef = useRef(null);
  const hasResultRef = useRef(false);
  const confidenceRef = useRef(confidence);
  const requestIdRef = useRef(0);
  const runPredictionRef = useRef(null);
  const objectUrlsRef = useRef(new Set());
  const lastFrameAtRef = useRef(0);

  confidenceRef.current = confidence;

  useEffect(
    () => () => {
      objectUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
    },
    [],
  );

  const selectMedia = useCallback((blob, name, source) => {
    const imageSrc =
      typeof blob === "string" ? blob : URL.createObjectURL(blob);
    if (typeof blob !== "string") objectUrlsRef.current.add(imageSrc);
    const nextMedia = { blob, imageSrc, name, source };
    requestIdRef.current += 1;
    mediaRef.current = nextMedia;
    hasResultRef.current = false;
    setMedia(nextMedia);
    setResult(null);
    setClientLatencyMs(0);
    setError("");
    return nextMedia;
  }, []);

  const runPrediction = useCallback(async (nextMedia, threshold, saveToHistory = true) => {
    if (!nextMedia) return;
    const requestId = ++requestIdRef.current;
    setLoading(true);
    setError("");
    try {
      const prediction = await predict(nextMedia.blob, threshold);
      if (requestId !== requestIdRef.current) return;
      setResult(prediction.data);
      setClientLatencyMs(prediction.clientLatencyMs);
      hasResultRef.current = true;
      if (nextMedia.source === "webcam" && liveMode) {
        const now = performance.now();
        if (lastFrameAtRef.current > 0) {
          setFps(1000 / (now - lastFrameAtRef.current));
        }
        lastFrameAtRef.current = now;
      }
      if (saveToHistory) {
        const entry = {
          id: requestId,
          name: nextMedia.name,
          blob: nextMedia.blob,
          imageSrc: nextMedia.imageSrc,
          result: prediction.data,
          clientLatencyMs: prediction.clientLatencyMs,
          createdAt: new Date(),
        };
        setHistory((items) => [entry, ...items].slice(0, 5));
      }
    } catch (requestError) {
      if (requestId === requestIdRef.current) setError(requestError.message);
    } finally {
      if (requestId === requestIdRef.current) setLoading(false);
    }
  }, [liveMode]);

  runPredictionRef.current = runPrediction;

  const firstConfidenceEffect = useRef(true);
  useEffect(() => {
    if (firstConfidenceEffect.current) {
      firstConfidenceEffect.current = false;
      return undefined;
    }
    if (!mediaRef.current || !hasResultRef.current) return undefined;
    const timerId = window.setTimeout(() => {
      runPredictionRef.current?.(mediaRef.current, confidence, false);
    }, 300);
    return () => window.clearTimeout(timerId);
  }, [confidence]);

  function handleFileSelect(file) {
    selectMedia(file, file.name, "upload");
  }

  async function handleExample(src, name) {
    try {
      const response = await fetch(src);
      if (!response.ok) throw new Error("Example image could not be loaded.");
      const blob = await response.blob();
      const imageFile = new File([blob], `${name.toLowerCase().replaceAll(" ", "-")}.jpg`, {
        type: blob.type || "image/jpeg",
      });
      const nextMedia = selectMedia(imageFile, name, "gallery");
      await runPredictionRef.current?.(nextMedia, confidenceRef.current);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  const handleWebcamFrame = useCallback((blob) => {
    const nextMedia = selectMedia(blob, "Webcam capture", "webcam");
    return runPredictionRef.current?.(nextMedia, confidenceRef.current);
  }, [selectMedia]);

  const handleLiveChange = useCallback((enabled) => {
    setLiveMode(enabled);
    if (!enabled) {
      lastFrameAtRef.current = 0;
      setFps(0);
    }
  }, []);

  function showHistoryItem(item) {
    requestIdRef.current += 1;
    mediaRef.current = {
      blob: item.blob,
      imageSrc: item.imageSrc,
      name: item.name,
      source: "history",
    };
    hasResultRef.current = true;
    setMedia(mediaRef.current);
    setResult(item.result);
    setClientLatencyMs(item.clientLatencyMs);
    setError("");
  }

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line/80 bg-ink/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6 lg:px-8">
          <a className="flex items-center gap-3" href="#" aria-label="Sentinel PPE home">
            <span className="grid h-10 w-10 place-items-center rounded-xl bg-mint text-lg font-black text-ink shadow-glow">
              S
            </span>
            <span>
              <span className="block text-sm font-bold tracking-wide text-white">
                SENTINEL <span className="text-mint">PPE</span>
              </span>
              <span className="block text-[10px] uppercase tracking-[0.2em] text-slate-500">
                Safety intelligence
              </span>
            </span>
          </a>
          <div className="flex flex-wrap items-center gap-4">
            <HealthBadge />
            <ConfidenceSlider value={confidence} onChange={setConfidence} />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-14 pt-8 sm:px-6 lg:px-8">
        <section className="mb-8 flex flex-col justify-between gap-5 md:flex-row md:items-end">
          <div>
            <p className="mb-2 text-xs font-bold uppercase tracking-[0.22em] text-mint">
              Computer vision · PPE monitoring
            </p>
            <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
              Compliance, at a glance.
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
              Inspect a site image or camera frame. Review detected equipment, worker-level
              violations, and model confidence in one place.
            </p>
          </div>
          <div className="rounded-xl border border-line bg-panel/70 px-4 py-3 text-xs text-slate-400">
            <span className="font-mono text-mint">MODEL</span>
            <span className="ml-2">YOLO · ONNX Runtime</span>
          </div>
        </section>

        <nav
          aria-label="Inspection mode"
          className="mb-5 flex w-fit gap-1 rounded-xl border border-line bg-panel/70 p-1"
        >
          {tabs.map((tab) => (
            <button
              aria-current={activeTab === tab ? "page" : undefined}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                activeTab === tab
                  ? "bg-mint text-ink"
                  : "text-slate-400 hover:text-white"
              }`}
              key={tab}
              onClick={() => setActiveTab(tab)}
              type="button"
            >
              {tab}
            </button>
          ))}
        </nav>

        <div className="grid gap-5 lg:grid-cols-12">
          <section className="space-y-5 lg:col-span-8">
            <div className="rounded-2xl border border-line bg-panel/70 p-4 sm:p-5">
              {activeTab === "Upload" && (
                <div className="space-y-4">
                  <Dropzone onError={setError} onFileSelect={handleFileSelect} />
                  {media?.source === "upload" && (
                    <button
                      className="inline-flex items-center gap-2 rounded-xl bg-mint px-5 py-3 text-sm font-bold text-ink transition hover:bg-emerald-300 disabled:cursor-wait disabled:opacity-60"
                      disabled={loading}
                      onClick={() => runPrediction(mediaRef.current, confidence)}
                      type="button"
                    >
                      {loading ? <span className="spinner h-4 w-4 rounded-full border-2 border-ink/30 border-t-ink" /> : "▶"}
                      {loading ? "Analyzing image…" : "Analyze image"}
                    </button>
                  )}
                </div>
              )}
              {activeTab === "Gallery" && <ExampleGallery onAnalyze={handleExample} />}
              {activeTab === "Webcam" && (
                <WebcamCapture
                  onError={setError}
                  onFrame={handleWebcamFrame}
                  onLiveChange={handleLiveChange}
                />
              )}
            </div>

            {media && (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0">
                    <h2 className="truncate font-semibold text-white">{media.name}</h2>
                    <p className="mt-1 text-xs text-slate-500">
                      {result
                        ? `${result.detections.length} detections · ${result.image_width} × ${result.image_height}`
                        : "Ready for inspection"}
                    </p>
                  </div>
                  {result && (
                    <LatencyBadge
                      clientLatencyMs={clientLatencyMs}
                      fps={fps}
                      liveMode={liveMode}
                      result={result}
                    />
                  )}
                </div>
                <BoundingBoxCanvas imageSrc={media.imageSrc} result={result} />
              </div>
            )}
          </section>

          <aside className="space-y-5 lg:col-span-4">
            {result ? (
              <>
                <ComplianceBanner compliance={result.compliance} />
                <ConfidenceBars detections={result.detections} />
              </>
            ) : (
              <div className="rounded-2xl border border-line bg-panel p-5">
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Inspection status
                </p>
                <p className="mt-2 text-lg font-semibold text-slate-300">
                  {loading ? "Analyzing image…" : "Waiting for an image"}
                </p>
                <p className="mt-2 text-sm leading-6 text-slate-500">
                  Upload an image, choose an example, or connect a webcam to begin.
                </p>
              </div>
            )}
            <ModelInfoPanel />
          </aside>
        </div>

        {history.length > 0 && (
          <section className="mt-8">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="font-semibold text-white">Recent inspections</h2>
              <span className="text-xs text-slate-500">Last {history.length} results</span>
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {history.map((item) => (
                <button
                  className="flex items-center gap-3 rounded-xl border border-line bg-panel/70 p-3 text-left transition hover:border-slate-500"
                  key={item.id}
                  onClick={() => showHistoryItem(item)}
                  type="button"
                >
                  <img
                    alt=""
                    className="h-12 w-14 rounded-lg object-cover"
                    src={item.imageSrc}
                  />
                  <span className="min-w-0">
                    <span className="block truncate text-xs font-semibold text-slate-200">
                      {item.name}
                    </span>
                    <span
                      className={`mt-1 block text-[11px] ${
                        item.result.compliance.compliant ? "text-emerald-300" : "text-red-300"
                      }`}
                    >
                      {item.result.compliance.compliant ? "Compliant" : "Violation"}
                    </span>
                  </span>
                </button>
              ))}
            </div>
          </section>
        )}

        <footer className="mt-10 border-t border-line pt-5 text-xs text-slate-600">
          PPE detection is a decision-support tool. Confirm critical safety decisions with
          on-site inspection.
        </footer>
      </main>

      {error && (
        <div
          className="fixed bottom-5 right-5 z-50 flex max-w-sm items-start gap-3 rounded-xl border border-red-400/30 bg-slate-950 px-4 py-3 shadow-2xl"
          role="alert"
        >
          <span className="text-red-300">!</span>
          <p className="flex-1 text-sm text-slate-200">{error}</p>
          <button
            aria-label="Dismiss error"
            className="text-slate-500 hover:text-white"
            onClick={() => setError("")}
            type="button"
          >
            ×
          </button>
        </div>
      )}
    </div>
  );
}
