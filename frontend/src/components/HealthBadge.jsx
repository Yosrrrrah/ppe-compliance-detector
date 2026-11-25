import { useEffect, useState } from "react";
import { getHealth } from "../services/api.js";

export default function HealthBadge() {
  const [health, setHealth] = useState({ state: "checking", label: "Checking API" });

  useEffect(() => {
    let active = true;
    async function refresh() {
      try {
        const data = await getHealth();
        if (active) {
          setHealth({
            state: data.model_loaded ? "healthy" : "degraded",
            label: data.model_loaded ? "API online" : "Model unavailable",
          });
        }
      } catch {
        if (active) setHealth({ state: "offline", label: "API unreachable" });
      }
    }
    refresh();
    const intervalId = window.setInterval(refresh, 15000);
    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const colors = {
    checking: "bg-slate-400",
    healthy: "bg-emerald-400",
    degraded: "bg-amber-400",
    offline: "bg-red-400",
  };

  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-line bg-panel px-3 py-2 text-xs text-slate-300">
      <span className={`h-2 w-2 rounded-full ${colors[health.state]}`} />
      {health.label}
    </span>
  );
}
