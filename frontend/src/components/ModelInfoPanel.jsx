import { useEffect, useState } from "react";
import { getMetadata } from "../services/api.js";
import ModelQualityBanner from "./ModelQualityBanner.jsx";

function percentage(value) {
  return `${(Math.max(0, Math.min(1, Number(value) || 0)) * 100).toFixed(1)}%`;
}

export default function ModelInfoPanel() {
  const [metadata, setMetadata] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    getMetadata()
      .then((data) => {
        if (active) setMetadata(data);
      })
      .catch((requestError) => {
        if (active) setError(requestError.message);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <section className="rounded-2xl border border-line bg-panel p-5">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <h2 className="font-semibold text-white">Model card</h2>
          <p className="mt-1 text-xs text-slate-500">Production model metadata</p>
        </div>
        <span className="rounded-lg border border-line px-2 py-1 font-mono text-xs text-mint">
          {metadata ? `v${metadata.version}` : "—"}
        </span>
      </div>
      {metadata ? (
        <>
          <dl className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <dt className="text-slate-500">Name</dt>
              <dd className="mt-1 font-medium text-slate-200">{metadata.name}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Architecture</dt>
              <dd className="mt-1 font-medium text-slate-200">{metadata.architecture}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Training run</dt>
              <dd className="mt-1 font-medium text-slate-200">{metadata.run_name}</dd>
            </div>
            <div>
              <dt className="text-slate-500">Epochs trained</dt>
              <dd className="mt-1 font-medium text-slate-200">{metadata.trained_epochs}</dd>
            </div>
          </dl>
          <ModelQualityBanner mAP50_95={metadata.metrics.mAP50_95} />
          <div className="mt-4 rounded-xl bg-slate-950/50 p-3">
            <span className="text-xs text-slate-400">Test mAP50–95</span>
            <strong className="mt-1 block text-2xl text-white">
              {percentage(metadata.metrics.mAP50_95)}
            </strong>
          </div>
          <div className="mt-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Per-class AP
            </h3>
            {metadata.classes
              .map((className) => ({
                className,
                score: metadata.metrics[`AP_${className}`],
              }))
              .filter(
                ({ score }) =>
                  score !== undefined &&
                  score !== null &&
                  score !== "" &&
                  Number.isFinite(Number(score)),
              )
              .map(({ className, score }) => {
                return (
                  <div key={className}>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="capitalize text-slate-300">
                        {className.replaceAll("_", " ")}
                      </span>
                      <span className="font-mono text-slate-500">{percentage(score)}</span>
                    </div>
                    <div className="h-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="meter-fill h-full rounded-full bg-sky-400"
                        style={{ width: percentage(score) }}
                      />
                    </div>
                  </div>
                );
              })}
          </div>
        </>
      ) : (
        <p className="text-sm text-slate-500">{error || "Loading model metadata…"}</p>
      )}
    </section>
  );
}
