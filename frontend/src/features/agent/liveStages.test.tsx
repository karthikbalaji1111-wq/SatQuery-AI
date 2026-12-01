/** The progress strip while a run is in flight: only what the server said. */
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { RunProgress } from "../../api/types";
import { LiveStages } from "./AgentPanel";

const step = (
  stage: RunProgress["stage"],
  message: string,
  done: number | null = null,
  total: number | null = null,
): RunProgress => ({ stage, message, done, total, bbox: null });

function states(container: HTMLElement) {
  return [...container.querySelectorAll(".live-stages li")].map((li) => [
    li.querySelector(".live-stage-name")?.textContent,
    li.getAttribute("data-state"),
    li.querySelector(".live-stage-detail")?.textContent,
  ]);
}

describe("LiveStages", () => {
  it("before any report, claims no stage", () => {
    const { container } = render(<LiveStages progress={[]} />);
    expect(screen.getByRole("status")).toHaveTextContent("Sending the question");
    expect(states(container).map(([, state]) => state)).toEqual([
      "pending", "pending", "pending", "pending", "pending",
    ]);
  });

  it("marks earlier stages done, the latest now, and counts tiles", () => {
    const { container } = render(
      <LiveStages
        progress={[
          step("question", "Reading the question"),
          step("location", "Finding Kuttanad, Kerala"),
          step("location", "Located Kuttanad, Alappuzha, Kerala, India"),
          step("scenes", "2 Sentinel-1 radar scenes found, 28 Jul 2018"),
          step("measurement", "Reading both radar dates, tile by tile", 4, 9),
        ]}
      />,
    );
    expect(states(container)).toEqual([
      ["Question", "done", "Reading the question"],
      ["Location", "done", "Located Kuttanad, Alappuzha, Kerala, India"],
      ["Scenes", "done", "2 Sentinel-1 radar scenes found, 28 Jul 2018"],
      ["Measurement", "now", "Reading both radar dates, tile by tile · 4 of 9 tiles"],
      ["Answer", "pending", ""],
    ]);
    expect(screen.getByRole("status")).toHaveTextContent(
      "Reading both radar dates, tile by tile",
    );
  });
});
