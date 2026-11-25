export default function LatencyBadge({ result, clientLatencyMs, fps, liveMode }) {
  if (!result) return null;
  const breakdown = `Preprocess ${result.preprocess_ms.toFixed(1)} ms · Postprocess ${result.postprocess_ms.toFixed(1)} ms`;

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span
        className="rounded-full border border-line bg-panel px-3 py-1.5 text-slate-300"
        title={breakdown}
      >
        Round trip <b className="font-mono text-white">{clientLatencyMs.toFixed(0)} ms</b>
      </span>
      <span
        className="rounded-full border border-line bg-panel px-3 py-1.5 text-slate-300"
        title={breakdown}
      >
        Server <b className="font-mono text-white">{result.inference_ms.toFixed(1)} ms</b>
      </span>
      {liveMode && (
        <span className="rounded-full border border-mint/20 bg-mint/10 px-3 py-1.5 text-mint">
          {fps.toFixed(1)} FPS
        </span>
      )}
      <span className="sr-only">{breakdown}</span>
    </div>
  );
}
