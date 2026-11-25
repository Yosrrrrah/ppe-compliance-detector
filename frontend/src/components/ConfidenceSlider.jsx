export default function ConfidenceSlider({ value, onChange }) {
  return (
    <label className="flex min-w-48 flex-col gap-1.5">
      <span className="flex justify-between text-[11px] font-medium uppercase tracking-wider text-slate-400">
        Confidence threshold
        <span className="font-mono text-mint">{value.toFixed(2)}</span>
      </span>
      <input
        aria-label="Confidence threshold"
        className="h-1.5 w-full cursor-pointer accent-emerald-400"
        max="0.95"
        min="0.05"
        onChange={(event) => onChange(Number(event.target.value))}
        step="0.01"
        type="range"
        value={value}
      />
      <span className="flex justify-between text-[10px] text-slate-600">
        <span>0.05</span>
        <span>0.95</span>
      </span>
    </label>
  );
}
