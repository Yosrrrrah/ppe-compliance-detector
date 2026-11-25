const API_BASE = (import.meta.env.VITE_API_URL || "/api").replace(/\/+$/, "");

export function formatApiError(error) {
  if (error?.status === 400) return "Not a valid image";
  if (error?.status === 503) return "Model not loaded";
  if (error?.name === "TypeError" || error?.networkError) {
    return "Cannot connect to the PPE API. Check that the backend is running.";
  }
  return error?.message || "The request could not be completed.";
}

async function requestJson(path, options) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch (error) {
    throw new Error(formatApiError(error));
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(formatApiError({ status: response.status, message: body.detail }));
  }
  return response.json();
}

function createFormData(file) {
  const formData = new FormData();
  formData.append("file", file, file.name || "capture.jpg");
  return formData;
}

export async function predict(file, conf = 0.25) {
  const started = performance.now();
  const data = await requestJson(`/predict?conf=${encodeURIComponent(conf)}`, {
    method: "POST",
    body: createFormData(file),
  });
  return { data, clientLatencyMs: performance.now() - started };
}

export async function visualize(file, conf = 0.25) {
  const started = performance.now();
  let response;
  try {
    response = await fetch(
      `${API_BASE}/predict/visualize?conf=${encodeURIComponent(conf)}`,
      { method: "POST", body: createFormData(file) },
    );
  } catch (error) {
    throw new Error(formatApiError(error));
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(formatApiError({ status: response.status, message: body.detail }));
  }
  return {
    data: await response.blob(),
    clientLatencyMs: performance.now() - started,
    inferenceMs: Number(response.headers.get("X-Inference-Ms") || 0),
    compliant: response.headers.get("X-Compliant") === "true",
    violations: response.headers.get("X-Violations")?.split(",").filter(Boolean) || [],
  };
}

export function getHealth() {
  return requestJson("/health");
}

export function getMetadata() {
  return requestJson("/model/metadata");
}
