import { beforeEach, describe, expect, it, vi } from "vitest";
import { formatApiError, predict } from "./api.js";

describe("API error messages", () => {
  it("explains invalid images and an unloaded model", () => {
    expect(formatApiError({ status: 400 })).toBe("Not a valid image");
    expect(formatApiError({ status: 503 })).toBe("Model not loaded");
  });

  it("turns fetch failures into a backend connection message", () => {
    expect(formatApiError(new TypeError("fetch failed"))).toContain(
      "backend is running",
    );
  });
});

describe("predict", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });

  it("returns the response and measured client latency", async () => {
    const payload = { detections: [], compliance: { compliant: true } };
    fetch.mockResolvedValue({
      ok: true,
      json: async () => payload,
    });

    const result = await predict(new Blob(["image"]), 0.4);

    expect(result.data).toEqual(payload);
    expect(result.clientLatencyMs).toBeGreaterThanOrEqual(0);
    expect(fetch.mock.calls[0][0]).toContain("/predict?conf=0.4");
  });

  it("maps a backend 503 response to a readable error", async () => {
    fetch.mockResolvedValue({
      ok: false,
      status: 503,
      json: async () => ({ detail: "Model not loaded" }),
    });

    await expect(predict(new Blob(["image"]))).rejects.toThrow("Model not loaded");
  });
});
