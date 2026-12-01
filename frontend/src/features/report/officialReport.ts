/**
 * The report an official takes away: one PDF from one finished run.
 *
 * Every word in it comes from the result already on screen - the question as
 * asked, the place the geocoder matched, the answer that passed the grounding
 * check, the plain-language reading and the technical record the workspace
 * shows, and the scenes the run read. Nothing is computed here and nothing is
 * worded afresh, so the report cannot say more than the evidence does.
 *
 * Only a measured result gets a report. A clarification, a refusal or a
 * failed run has nothing an official could act on, and a PDF of it would look
 * like a finding.
 */

import type { AgentResult, ExecutedWindow } from "../../api/types";
import { interpretResult, technicalDetails } from "../agent/interpretation";
import { outcomeOf, resultContext, resultSummary } from "../agent/resultModel";
import { A4, PdfDocument, type PdfImage, textWidth, wrapText } from "./pdf";

const MARGIN = 56;
const WIDTH = A4.width - MARGIN * 2;
const BOTTOM = A4.height - 64;

export interface ReportInput {
  result: AgentResult;
  /** The question as it was asked, never the live text box. */
  question: string;
  generatedAt: Date;
  /** The map as it was framed on screen, if it could be captured. */
  map?: PdfImage | null;
}

/** Whether `result` is one a report can be made from. */
export function reportable(result: AgentResult | null): result is AgentResult {
  if (result === null || result.status !== "ok" || !result.answer) return false;
  return outcomeOf(result).kind === "success" && interpretResult(result) !== null;
}

const SATELLITE: Record<string, string> = {
  "sentinel-2-optical": "Sentinel-2 (optical)",
  "sentinel-1-sar": "Sentinel-1 (radar)",
};

function day(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  return date.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** One line per scene the run actually read. */
export function sourceLines(result: AgentResult): string[] {
  const windows: ExecutedWindow[] = result.evidence.execution?.windows ?? [];
  return windows
    .filter((window) => window.selected_scene_id)
    .map((window) => {
      const scene = window.scenes.find((s) => s.id === window.selected_scene_id);
      const acquired = day(scene?.datetime);
      const parts = [
        SATELLITE[window.modality] ?? window.modality,
        acquired ? `acquired ${acquired}` : null,
        `scene ${window.selected_scene_id}`,
        window.catalog ? `catalog ${window.catalog}` : null,
      ];
      return parts.filter(Boolean).join(", ");
    });
}

/** The answer as separate findings: it is written one sentence per figure. */
export function findings(answer: string): string[] {
  return answer
    .split(/(?<=\.)\s+(?=[A-Z])/)
    .map((sentence) => sentence.trim())
    .filter(Boolean);
}

const FLOOD_LEGEND: { rgb: [number, number, number]; label: string }[] = [
  { rgb: [220, 38, 38], label: "Newly flooded" },
  { rgb: [37, 99, 235], label: "Water on both dates" },
  { rgb: [217, 119, 6], label: "Water receded" },
];

/** The report as PDF bytes. */
export function buildOfficialReport({ result, question, generatedAt, map = null }: ReportInput): Uint8Array {
  const reading = interpretResult(result);
  const technical = technicalDetails(result) ?? [];
  const context = resultContext(result);
  const body = resultSummary(result);
  const generated = generatedAt.toLocaleString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });

  const doc = new PdfDocument({ title: `SatQuery report: ${context.location ?? question}` });
  doc.addPage();
  let top = MARGIN;

  const room = (needed: number) => {
    if (top + needed > BOTTOM) {
      doc.addPage();
      top = MARGIN;
    }
  };
  const paragraph = (text: string, size = 10, bold = false, gap = 4) => {
    for (const line of wrapText(text, size, WIDTH, bold)) {
      room(size * 1.4);
      doc.text(MARGIN, top + size, line, { size, bold });
      top += size * 1.4;
    }
    top += gap;
  };
  const heading = (text: string) => {
    room(40);
    top += 10;
    doc.text(MARGIN, top + 11, text, { size: 11, bold: true });
    top += 16;
    doc.line(MARGIN, top, MARGIN + WIDTH, top, 0.75);
    top += 8;
  };
  const rows = (pairs: { label: string; value: string }[], labelWidth = 150) => {
    for (const { label, value } of pairs) {
      const lines = wrapText(value, 9.5, WIDTH - labelWidth);
      room(lines.length * 13 + 4);
      const labelLines = wrapText(label, 9.5, labelWidth - 10);
      labelLines.forEach((line, i) =>
        doc.text(MARGIN, top + 9.5 + i * 13, line, { size: 9.5, gray: 0.33 }),
      );
      lines.forEach((line, i) => doc.text(MARGIN + labelWidth, top + 9.5 + i * 13, line, { size: 9.5 }));
      top += Math.max(lines.length, labelLines.length) * 13 + 4;
    }
  };

  // --- Title block
  doc.text(MARGIN, top + 9, "SatQuery", { size: 9, bold: true });
  const stamp = `Generated ${generated}`;
  doc.text(MARGIN + WIDTH - textWidth(stamp, 9), top + 9, stamp, { size: 9, gray: 0.33 });
  top += 30;
  paragraph("Satellite analysis report", 20, true, 6);
  paragraph(`"${question}"`, 11, false, 8);

  rows(
    [
      {
        label: "Place",
        value: context.matched?.full ?? context.location ?? "Not recorded",
      },
      ...(context.periods.length
        ? [{ label: context.periods.length > 1 ? "Periods" : "Period", value: context.periods.join(" and ") }]
        : []),
      { label: "Result checked", value: "Every figure below was checked against the satellite measurements before it was shown." },
    ],
  );

  // --- Findings
  heading("Findings");
  if (reading?.change) paragraph(reading.change, 11, true, 2);
  if (reading) paragraph(reading.headline, 11, true, 4);
  for (const finding of findings(result.answer ?? "")) {
    const lines = wrapText(finding, 10, WIDTH - 14);
    room(lines.length * 14 + 2);
    doc.text(MARGIN, top + 10, "-", { size: 10 });
    lines.forEach((line, i) => doc.text(MARGIN + 14, top + 10 + i * 14, line, { size: 10 }));
    top += lines.length * 14 + 3;
  }
  top += 4;
  if (reading) paragraph(reading.explanation, 10);

  // --- Map
  if (map) {
    const height = Math.min((WIDTH * map.height) / map.width, 330);
    const width = (height * map.width) / map.height;
    // The heading moves with the map: never left alone at a page's foot.
    room(height + 80);
    heading("Map");
    doc.image(map, MARGIN, top, width, height);
    doc.frame(MARGIN, top, width, height);
    top += height + 8;
    if (body.kind === "flood") {
      let x = MARGIN;
      for (const { rgb, label } of FLOOD_LEGEND) {
        doc.box(x, top + 1, 9, 9, rgb);
        doc.text(x + 13, top + 9, label, { size: 9 });
        x += 13 + textWidth(label, 9) + 18;
      }
      top += 16;
    }
    paragraph("Map data © OpenStreetMap contributors. Overlay from the satellite measurement.", 8, false, 2);
  }

  // --- Method
  if (reading) {
    heading("How this was measured");
    paragraph(reading.howWeKnow, 10);
    if (reading.caveat) paragraph(reading.caveat, 10);
    for (const warning of reading.sampleWarnings ?? []) paragraph(warning, 10);
  }

  // --- Technical record
  if (technical.length) {
    heading("Technical record");
    rows(technical);
  }

  // --- Sources
  const sources = sourceLines(result);
  heading("Data sources");
  for (const source of sources) paragraph(source, 9.5, false, 2);
  paragraph(
    "Contains modified Copernicus Sentinel data, processed by SatQuery. Sentinel-1 radar " +
      "images from Microsoft Planetary Computer; Sentinel-2 images from Earth Search (Element 84). " +
      "Place names from OpenStreetMap Nominatim.",
    9.5,
    false,
    2,
  );

  // --- Footers, once the page count is known
  const pages = doc.pageCount;
  for (let page = 0; page < pages; page += 1) {
    doc.setPage(page);
    const footerTop = A4.height - 40;
    doc.line(MARGIN, footerTop - 12, MARGIN + WIDTH, footerTop - 12, 0.5, 0.75);
    doc.text(
      MARGIN,
      footerTop,
      "Derived from satellite data. Check on the ground before acting on it.",
      { size: 8, gray: 0.33 },
    );
    const label = `Page ${page + 1} of ${pages}`;
    doc.text(MARGIN + WIDTH - textWidth(label, 8), footerTop, label, { size: 8, gray: 0.33 });
  }

  return doc.bytes();
}

/** "satquery-report-kuttanad-kerala-2026-11-30.pdf" */
export function reportFilename(location: string | null, at: Date): string {
  const slug = (location ?? "result")
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  const date = at.toISOString().slice(0, 10);
  return `satquery-report-${slug || "result"}-${date}.pdf`;
}
