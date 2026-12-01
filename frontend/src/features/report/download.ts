import type { AgentResult } from "../../api/types";
import { captureMapSnapshot } from "../map/mapSnapshot";
import { resultContext } from "../agent/resultModel";
import { buildOfficialReport, reportFilename } from "./officialReport";
import type { PdfImage } from "./pdf";

/** Width and height from a JPEG's frame header, or null when there is none. */
export function jpegSize(bytes: Uint8Array): { width: number; height: number } | null {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  let at = 2;
  while (at + 9 < bytes.length) {
    if (bytes[at] !== 0xff) return null;
    const marker = bytes[at + 1];
    const length = (bytes[at + 2] << 8) | bytes[at + 3];
    // Start-of-frame markers, baseline to progressive (not DHT, JPG or DAC).
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
      return {
        height: (bytes[at + 5] << 8) | bytes[at + 6],
        width: (bytes[at + 7] << 8) | bytes[at + 8],
      };
    }
    at += 2 + length;
  }
  return null;
}

async function mapImage(): Promise<PdfImage | null> {
  const blob = await captureMapSnapshot();
  if (!blob) return null;
  const jpeg = new Uint8Array(await blob.arrayBuffer());
  const size = jpegSize(jpeg);
  return size ? { jpeg, ...size } : null;
}

/** Build the report for `result` and hand it to the browser as a download. */
export async function downloadOfficialReport(result: AgentResult, question: string): Promise<void> {
  const generatedAt = new Date();
  const bytes = buildOfficialReport({ result, question, generatedAt, map: await mapImage() });
  const url = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = reportFilename(resultContext(result).location, generatedAt);
  link.click();
  // Revoked on the next turn, once the browser has started the download.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
