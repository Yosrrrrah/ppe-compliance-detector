import { useState } from "react";

const examples = Array.from({ length: 6 }, (_, index) => ({
  name: `Example ${String(index + 1).padStart(2, "0")}`,
  src: `/examples/example-${index + 1}.jpg`,
}));

export default function ExampleGallery({ onAnalyze }) {
  const [availability, setAvailability] = useState({});

  return (
    <section aria-label="Example image gallery">
      <div className="mb-4 flex items-end justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-white">Example gallery</h2>
          <p className="mt-1 text-sm text-slate-400">
            Choose an image to run an inspection.
          </p>
        </div>
        <span className="text-xs text-slate-500">6 examples</span>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {examples.map((example) => {
          const available = availability[example.src] !== false;
          return (
            <article
              className="overflow-hidden rounded-xl border border-line bg-slate-950/40"
              key={example.src}
            >
              {available ? (
                <img
                  alt={example.name}
                  className="aspect-[4/3] w-full object-cover"
                  onError={() =>
                    setAvailability((current) => ({ ...current, [example.src]: false }))
                  }
                  onLoad={() =>
                    setAvailability((current) => ({ ...current, [example.src]: true }))
                  }
                  src={example.src}
                />
              ) : (
                <div className="grid aspect-[4/3] place-items-center bg-slate-900 px-3 text-center text-xs text-slate-500">
                  Add an image to public/examples
                </div>
              )}
              <div className="flex items-center justify-between gap-2 p-3">
                <span className="text-xs font-medium text-slate-300">{example.name}</span>
                <button
                  className="rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-semibold text-slate-300 transition hover:bg-mint hover:text-ink disabled:cursor-not-allowed disabled:opacity-40"
                  disabled={!available}
                  onClick={() => onAnalyze(example.src, example.name)}
                  type="button"
                >
                  Analyze
                </button>
              </div>
            </article>
          );
        })}
      </div>
      {Object.values(availability).every((available) => !available) && (
        <p className="mt-3 text-xs text-slate-500">
          No examples found yet. Copy six test images into public/examples to enable this
          gallery.
        </p>
      )}
    </section>
  );
}
