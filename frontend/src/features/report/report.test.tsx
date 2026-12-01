/**
 * The officials' report: a valid PDF, made only from a measured result, saying
 * only what the result says.
 */
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { AgentObservationPanel } from "../agent/AgentPanel";
import { CLARIFY_CHENNAI, FLOOD_KUTTANAD, NDVI_CUBBON } from "../agent/m6Fixtures";
import { jpegSize } from "./download";
import {
  buildOfficialReport,
  findings,
  reportable,
  reportFilename,
  sourceLines,
} from "./officialReport";
import { PdfDocument, textWidth, winAnsi, wrapText } from "./pdf";

const QUESTION = "Map flooding in Kuttanad, Kerala between 28 July 2018 and 21 August 2018.";
const AT = new Date("2026-12-01T10:30:00Z");

/** The file as text, one char per byte. */
function text(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => String.fromCharCode(b)).join("");
}

/** A tiny JPEG header: SOI, an APP0 segment, then a baseline frame 300 x 200. */
const JPEG = new Uint8Array([
  0xff, 0xd8, 0xff, 0xe0, 0x00, 0x04, 0x00, 0x00,
  0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0xc8, 0x01, 0x2c, 0x03, 0x01, 0x11, 0x00,
  0xff, 0xd9,
]);

describe("the PDF writer", () => {
  it("writes a file every reader can index: header, objects, xref, trailer", () => {
    const doc = new PdfDocument({ title: "Test" });
    doc.text(56, 56, "Hello (world) \\ 41.05 km²");
    doc.addPage();
    doc.text(56, 56, "Second page");
    const pdf = text(doc.bytes());

    expect(pdf.startsWith("%PDF-1.4\n")).toBe(true);
    expect(pdf.trimEnd().endsWith("%%EOF")).toBe(true);
    expect(pdf).toContain("/Count 2");
    expect(pdf).toContain("(Hello \\(world\\) \\\\ 41.05 km\xb2) Tj");

    // Every xref offset lands exactly on its object.
    const xrefAt = Number(/startxref\n(\d+)/.exec(pdf)![1]);
    expect(pdf.slice(xrefAt, xrefAt + 4)).toBe("xref");
    const offsets = pdf.slice(xrefAt).match(/^\d{10} 00000 n $/gm)!;
    offsets.forEach((line, i) => {
      expect(pdf.slice(Number(line.slice(0, 10))).startsWith(`${i + 1} 0 obj`)).toBe(true);
    });
  });

  it("encodes text as WinAnsi and replaces what it cannot", () => {
    expect(winAnsi("41.05 km² · 28 Jul → 21 Aug")).toBe("41.05 km\xb2 \xb7 28 Jul -> 21 Aug");
    expect(winAnsi("–")).toBe("\x96");
    expect(winAnsi("中")).toBe("?");
    expect(winAnsi("terrain-corrected γ⁰")).toBe("terrain-corrected gamma0");
  });

  it("measures and wraps with Helvetica's widths", () => {
    expect(textWidth("Hi", 10)).toBeCloseTo(((722 + 222) * 10) / 1000);
    expect(textWidth("Hi", 10, true)).toBeGreaterThan(textWidth("Hi", 10));
    const lines = wrapText("one two three four five six seven", 10, 60);
    expect(lines.length).toBeGreaterThan(1);
    lines.forEach((line) => expect(textWidth(line, 10)).toBeLessThanOrEqual(60));
  });

  it("cuts a word too long for the line, such as a scene id", () => {
    const id = "S1A_IW_GRDH_1SDV_20180728T004108_20180728T004132_022987_027EB1_rtc";
    const lines = wrapText(`scene ${id} acquired`, 9.5, 200);
    lines.forEach((line) => expect(textWidth(line, 9.5)).toBeLessThanOrEqual(200));
    expect(lines.join("").replace(/\s/g, "")).toBe(`scene${id}acquired`);
  });
});

describe("the report", () => {
  it("is made only for a measured, checked result", () => {
    expect(reportable(FLOOD_KUTTANAD)).toBe(true);
    expect(reportable(NDVI_CUBBON)).toBe(true);
    expect(reportable(CLARIFY_CHENNAI)).toBe(false);
    expect(reportable(null)).toBe(false);
  });

  it("states the question, the place, the checked findings and the scenes read", () => {
    const pdf = text(buildOfficialReport({ result: FLOOD_KUTTANAD, question: QUESTION, generatedAt: AT }));
    expect(pdf).toContain("Satellite analysis report");
    expect(pdf).toContain("Map flooding in Kuttanad, Kerala");
    for (const finding of findings(FLOOD_KUTTANAD.answer!)) {
      // Long findings wrap, so check the start of each.
      expect(pdf).toContain(winAnsi(finding.slice(0, 20)));
    }
    expect(pdf).toContain("S1A_IW_GRDH_1SDV_20180728T004108_20180728T004132_022987_027EB1_rtc");
    expect(pdf).toContain("S1A_IW_GRDH_1SDV_20180821T004109_20180821T004134_023337_0289D5_rtc");
    expect(pdf).toContain("Contains modified Copernicus Sentinel data");
    expect(pdf).toMatch(/Page 1 of \d/);
    expect(pdf).not.toContain("/DCTDecode"); // no map was given, none is drawn
  });

  it("draws the map it is given, with the flood legend", () => {
    const pdf = text(
      buildOfficialReport({
        result: FLOOD_KUTTANAD,
        question: QUESTION,
        generatedAt: AT,
        map: { jpeg: JPEG, width: 300, height: 200 },
      }),
    );
    expect(pdf).toContain("/Width 300 /Height 200");
    expect(pdf).toContain("/Filter /DCTDecode");
    expect(pdf).toContain("/Im0 Do");
    expect(pdf).toContain("Newly flooded");
    expect(pdf).toContain("Water on both dates");
  });

  it("lists one source line per scene actually read", () => {
    const lines = sourceLines(FLOOD_KUTTANAD);
    expect(lines).toHaveLength(2);
    expect(lines[0]).toMatch(/^Sentinel-1 \(radar\), acquired 28 July 2018, scene S1A_/);
  });

  it("splits the answer into its sentences", () => {
    expect(findings("The area was 4.24 km². Permanent water covered 0.5865 km².")).toEqual([
      "The area was 4.24 km².",
      "Permanent water covered 0.5865 km².",
    ]);
  });

  it("names the file after the place and the day", () => {
    expect(reportFilename("Kuttanad, Kerala", AT)).toBe("satquery-report-kuttanad-kerala-2026-12-01.pdf");
    expect(reportFilename(null, AT)).toBe("satquery-report-result-2026-12-01.pdf");
  });

  it("reads a JPEG's size from its frame header", () => {
    expect(jpegSize(JPEG)).toEqual({ width: 300, height: 200 });
    expect(jpegSize(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBeNull();
  });
});

describe("the report button", () => {
  it("downloads through the handler, and says so while it works", async () => {
    let finish: () => void = () => {};
    const onReport = vi.fn(() => new Promise<void>((resolve) => (finish = resolve)));
    render(
      <AgentObservationPanel evidence={FLOOD_KUTTANAD.evidence} result={FLOOD_KUTTANAD} onReport={onReport} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Download report (PDF)" }));
    expect(await screen.findByRole("button", { name: "Preparing report…" })).toBeDisabled();
    finish();
    await screen.findByRole("button", { name: "Download report (PDF)" });
    expect(onReport).toHaveBeenCalledTimes(1);
  });

  it("says plainly when the report could not be made", async () => {
    const onReport = vi.fn().mockRejectedValue(new Error("canvas"));
    render(
      <AgentObservationPanel evidence={FLOOD_KUTTANAD.evidence} result={FLOOD_KUTTANAD} onReport={onReport} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Download report (PDF)" }));
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("The report could not be made"),
    );
  });

  it("is absent when there is nothing to report", () => {
    render(<AgentObservationPanel evidence={CLARIFY_CHENNAI.evidence} result={CLARIFY_CHENNAI} />);
    expect(screen.queryByRole("button", { name: /report/i })).toBeNull();
  });
});
