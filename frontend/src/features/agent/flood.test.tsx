/**
 * Radar flood maps in the workspace: the card, the plain-language reading, the
 * technical record and the map layer - from the real Kerala 2018 result.
 */
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AgentAnswerPanel } from "./AgentPanel";
import { interpretResult, technicalDetails } from "./interpretation";
import { FLOOD_KUTTANAD } from "./m6Fixtures";
import { resultSummary, runStages } from "./resultModel";

describe("flood result model", () => {
  it("reads the flood map from the evidence", () => {
    const body = resultSummary(FLOOD_KUTTANAD);
    expect(body.kind).toBe("flood");
    if (body.kind !== "flood") return;
    expect(body.reading.mode).toBe("pair");
    expect(body.reading.flooded).toBeCloseTo(41.0469);
    expect(body.reading.permanent).toBeCloseTo(163.6012);
    expect(body.reading.threshold).toBe(-12.6);
    expect(body.reading.before.acquired).toBe("2018-07-28");
    expect(body.reading.after.acquired).toBe("2018-08-21");
  });

  it("names the flood map in the progress stages", () => {
    const analysis = runStages(FLOOD_KUTTANAD).find((stage) => stage.name === "Run analysis");
    expect(analysis?.detail).toContain("flood map");
  });
});

describe("flood card", () => {
  it("shows the newly flooded area first, then water on both dates and the area analysed", () => {
    render(<AgentAnswerPanel result={FLOOD_KUTTANAD} asked={null} />);
    const answer = screen.getByRole("heading", { name: "Answer" }).closest("section") as HTMLElement;
    const card = answer.querySelector('.result-card[data-kind="flood"]') as HTMLElement;
    expect(card).not.toBeNull();
    expect(within(card).getByText("Newly flooded")).toBeInTheDocument();
    expect(within(card).getByText("41.05 km²")).toBeInTheDocument();
    expect(within(card).getByText("163.6 km²")).toBeInTheDocument();
    expect(within(card).getByText("356.9 km²")).toBeInTheDocument();
    expect(within(card).getByText(/red is newly flooded/)).toBeInTheDocument();
    expect(within(answer).getByText(/Sentinel-1 · 28 July 2018 → 21 August 2018/)).toBeInTheDocument();
  });
});

describe("flood interpretation", () => {
  it("says what was newly under water, between which dates, in plain words", () => {
    const reading = interpretResult(FLOOD_KUTTANAD);
    expect(reading?.headline).toBe("About 41.05 km² was newly under water on the second date.");
    expect(reading?.explanation).toContain("taken on 28 July 2018 and 21 August 2018");
    expect(reading?.explanation).toContain("163.6 km² was water on both dates");
    expect(reading?.caveat).toContain("not a confirmed flood map");
    expect(reading?.howWeKnow).toContain("set automatically");
  });

  it("never states a cause or a judgement", () => {
    const reading = interpretResult(FLOOD_KUTTANAD);
    const text = [reading?.headline, reading?.explanation, reading?.howWeKnow].join(" ").toLowerCase();
    for (const word of ["caused by", "because of the rain", "disaster", "severe", "dam"]) {
      expect(text).not.toContain(word);
    }
  });

  it("keeps the method and exact values in technical details", () => {
    const rows = technicalDetails(FLOOD_KUTTANAD) ?? [];
    const labels = rows.map((row) => row.label);
    expect(labels).toEqual(expect.arrayContaining(["Method", "Water threshold", "Before", "After", "Newly flooded"]));
    expect(rows.find((row) => row.label === "Method")?.value).toContain("Otsu");
  });
});
