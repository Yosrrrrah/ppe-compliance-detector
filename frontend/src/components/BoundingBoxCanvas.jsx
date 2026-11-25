import { useEffect, useRef, useState } from "react";

const COLORS = {
  person: "#4b8cff",
  violation: "#ff5b61",
  forklift: "#ff9f43",
  equipment: "#48d597",
};

export function getCanvasScale(displayedWidth, imageWidth) {
  return displayedWidth > 0 && imageWidth > 0 ? displayedWidth / imageWidth : 1;
}

function colorFor(detection) {
  if (detection.class_id === 5 || detection.class_name === "Person") return COLORS.person;
  if (detection.class_id === 10 || detection.class_name === "forklift") {
    return COLORS.forklift;
  }
  if (detection.class_name.startsWith("no_")) return COLORS.violation;
  return COLORS.equipment;
}

export default function BoundingBoxCanvas({ imageSrc, result }) {
  const canvasRef = useRef(null);
  const [showLabels, setShowLabels] = useState(true);
  const [tooltip, setTooltip] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageSrc || !result) return undefined;
    const image = new Image();
    const context = canvas.getContext("2d");
    const render = () => {
      const width = canvas.parentElement.clientWidth;
      if (width <= 0) return;
      const scale = getCanvasScale(width, result.image_width);
      const height = result.image_height * scale;
      const pixelRatio = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      context.clearRect(0, 0, width, height);
      context.drawImage(image, 0, 0, width, height);

      result.detections.forEach((detection) => {
        const { x1, y1, x2, y2 } = detection.bbox;
        const left = x1 * scale;
        const top = y1 * scale;
        const boxWidth = (x2 - x1) * scale;
        const boxHeight = (y2 - y1) * scale;
        const color = colorFor(detection);
        context.strokeStyle = color;
        context.lineWidth = Math.max(2, width / 500);
        context.strokeRect(left, top, boxWidth, boxHeight);
        if (showLabels) {
          const label = `${detection.class_name} ${(detection.confidence * 100).toFixed(0)}%`;
          context.font = "600 12px ui-sans-serif, system-ui";
          const labelWidth = context.measureText(label).width + 12;
          const labelTop = Math.max(0, top - 23);
          context.fillStyle = color;
          context.fillRect(left, labelTop, labelWidth, 21);
          context.fillStyle = "#07111f";
          context.fillText(label, left + 6, labelTop + 15);
        }
      });
    };
    image.onload = render;
    image.src = imageSrc;
    const observer = new ResizeObserver(render);
    observer.observe(canvas.parentElement);
    return () => {
      image.onload = null;
      observer.disconnect();
    };
  }, [imageSrc, result, showLabels]);

  function showDetection(event) {
    if (!result || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const scale = getCanvasScale(rect.width, result.image_width);
    const x = (event.clientX - rect.left) / scale;
    const y = (event.clientY - rect.top) / scale;
    const detection = result.detections.find(({ bbox }) =>
      x >= bbox.x1 && x <= bbox.x2 && y >= bbox.y1 && y <= bbox.y2,
    );
    setTooltip(
      detection
        ? {
            x: event.clientX - rect.left,
            y: event.clientY - rect.top,
            text: `${detection.class_name} · ${(detection.confidence * 100).toFixed(1)}%`,
          }
        : null,
    );
  }

  if (!imageSrc || !result) {
    return (
      <div className="grid min-h-64 place-items-center rounded-2xl border border-line bg-slate-950/40 text-sm text-slate-500">
        Detection preview will appear here.
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-2xl border border-line bg-black">
      <div className="flex items-center justify-between border-b border-line bg-panel px-4 py-3">
        <span className="text-xs font-medium uppercase tracking-[0.16em] text-slate-400">
          Detection overlay
        </span>
        <button
          aria-pressed={showLabels}
          className="text-xs font-semibold text-mint hover:text-white"
          onClick={() => setShowLabels((visible) => !visible)}
          type="button"
        >
          {showLabels ? "Hide labels" : "Show labels"}
        </button>
      </div>
      <div className="relative w-full" onMouseLeave={() => setTooltip(null)} onMouseMove={showDetection}>
        <canvas
          ref={canvasRef}
          aria-label="Image with PPE detection bounding boxes"
          className="block h-auto w-full"
          role="img"
        />
        {tooltip && (
          <span
            className="canvas-tooltip absolute z-10 rounded-lg bg-white px-2.5 py-1.5 text-xs font-semibold text-ink shadow-lg"
            style={{ left: tooltip.x, top: tooltip.y }}
          >
            {tooltip.text}
          </span>
        )}
      </div>
    </div>
  );
}
