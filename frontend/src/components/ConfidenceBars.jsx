export default function ConfidenceBars({ detections = [] }) {
  const confidenceByClass = new Map();
  detections.forEach((detection) => {
    const current = confidenceByClass.get(detection.class_name) || 0;
    confidenceByClass.set(
      detection.class_name,
      Math.max(current, detection.confidence),
    );
  });
  const classes = [...confidenceByClass.entries()].sort((first, second) => second[1] - first[1]);

  return (
    <section className="rounded-2xl border border-line bg-panel p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="font-semibold text-white">Top confidence by class</h2>
        <span className="text-xs text-slate-500">{classes.length} classes</span>
      </div>
      {classes.length ? (
        <div className="space-y-4">
          {classes.map(([className, confidence]) => (
            <div key={className}>
              <div className="mb-1.5 flex justify-between gap-3 text-xs">
                <span className="capitalize text-slate-300">{className.replaceAll("_", " ")}</span>
                <span className="font-mono text-slate-400">
                  {(confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="meter-fill h-full rounded-full bg-gradient-to-r from-emerald-500 to-mint"
                  style={{ width: `${Math.min(100, Math.max(0, confidence * 100))}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      ) : (
        <p className="text-sm text-slate-500">No objects were detected in this image.</p>
      )}
    </section>
  );
}
