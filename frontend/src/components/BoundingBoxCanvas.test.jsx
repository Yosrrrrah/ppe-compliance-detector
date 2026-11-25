import { describe, expect, it } from "vitest";
import { getCanvasScale } from "./BoundingBoxCanvas.jsx";

describe("getCanvasScale", () => {
  it("scales image coordinates to the displayed canvas width", () => {
    expect(getCanvasScale(400, 800)).toBe(0.5);
  });

  it("returns a safe scale for zero-sized images", () => {
    expect(getCanvasScale(400, 0)).toBe(1);
  });
});
