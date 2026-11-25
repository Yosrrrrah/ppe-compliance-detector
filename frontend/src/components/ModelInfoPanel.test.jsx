import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getMetadata } from "../services/api.js";
import ModelInfoPanel from "./ModelInfoPanel.jsx";

vi.mock("../services/api.js", () => ({
  getMetadata: vi.fn(),
}));

afterEach(cleanup);

describe("ModelInfoPanel", () => {
  it("shows architecture, training run, and trained epoch metadata", async () => {
    getMetadata.mockResolvedValue({
      name: "ppe-detector",
      architecture: "yolo11s",
      run_name: "tuned_aug",
      trained_epochs: 100,
      version: "1.0.0",
      classes: ["helmet", "gloves"],
      metrics: {
        mAP50_95: 0.4,
        AP_helmet: 0.2,
      },
    });

    render(<ModelInfoPanel />);

    await waitFor(() => {
      expect(screen.getByText("yolo11s")).toBeTruthy();
      expect(screen.getByText("tuned_aug")).toBeTruthy();
      expect(screen.getByText("100")).toBeTruthy();
    });
    expect(screen.getByText("helmet")).toBeTruthy();
    expect(screen.queryByText("gloves")).toBeNull();
  });
});
