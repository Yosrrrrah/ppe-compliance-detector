export default function ModelQualityBanner({ mAP50_95 }) {
  const hasMetric = mAP50_95 !== undefined && mAP50_95 !== null && mAP50_95 !== "";
  const score = Number(mAP50_95);
  if (!hasMetric || !Number.isFinite(score) || score >= 0.1) return null;

  return (
    <div
      className="mt-4 rounded-xl border border-amber-400/40 bg-amber-400/10 px-4 py-3 text-sm font-semibold text-amber-200"
      role="alert"
    >
      Model quality is low (mAP50-95 below 10%)
    </div>
  );
}
