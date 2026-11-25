import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import ModelQualityBanner from "./ModelQualityBanner.jsx";

afterEach(cleanup);

describe("ModelQualityBanner", () => {
  it("warns when test mAP50-95 is below ten percent", () => {
    render(<ModelQualityBanner mAP50_95={0.099} />);

    expect(screen.getByRole("alert").textContent).toBe(
      "Model quality is low (mAP50-95 below 10%)",
    );
  });

  it("does not warn at ten percent or when the metric is missing", () => {
    const { rerender } = render(<ModelQualityBanner mAP50_95={0.1} />);
    expect(screen.queryByRole("alert")).toBeNull();

    rerender(<ModelQualityBanner />);
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
