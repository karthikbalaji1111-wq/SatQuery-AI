/**
 * A small PDF writer: A4 pages of Helvetica text, rules, filled boxes and JPEG
 * images. Nothing more is needed for a one- or two-page report, and nothing
 * more is pulled in: no dependency, no font file, no network.
 *
 * Helvetica and Helvetica-Bold are two of the fourteen fonts every PDF reader
 * carries, so nothing is embedded. Text is written in WinAnsi (Windows-1252)
 * encoding; a character outside it is replaced with a plain equivalent, never
 * dropped silently into a box.
 */

export const A4 = { width: 595.28, height: 841.89 };

/** Helvetica advance widths (1/1000 em) for 32..126, from the standard AFM. */
const HELVETICA = [
  278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
  556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
  1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
  667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
  333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
  556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];
const HELVETICA_BOLD = [
  278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278,
  556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611,
  975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778,
  667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556,
  333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611,
  611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
];

/** Windows-1252 bytes 0x80..0x9F, by the Unicode character they stand for. */
const CP1252: Record<string, number> = {
  "€": 0x80, "‚": 0x82, "ƒ": 0x83, "„": 0x84, "…": 0x85, "†": 0x86, "‡": 0x87,
  "ˆ": 0x88, "‰": 0x89, "Š": 0x8a, "‹": 0x8b, "Œ": 0x8c, "Ž": 0x8e, "‘": 0x91,
  "’": 0x92, "“": 0x93, "”": 0x94, "•": 0x95, "–": 0x96, "—": 0x97, "˜": 0x98,
  "™": 0x99, "š": 0x9a, "›": 0x9b, "œ": 0x9c, "ž": 0x9e, "Ÿ": 0x9f,
};

/** Plain stand-ins for characters WinAnsi does not have. */
const STAND_INS: Record<string, string> = {
  "→": "->", "←": "<-", "≥": ">=", "≤": "<=", "−": "-", "≈": "~", "✓": "",
  "✕": "x", "\u00a0": " ", "\u2009": " ", "\u202f": " ", "γ⁰": "gamma0",
  "γ": "gamma", "σ⁰": "sigma0", "σ": "sigma", "⁰": "0", "₂": "2", "μ": "\u00b5",
};

/** `text` as WinAnsi bytes, one char per byte (codes 0..255). */
export function winAnsi(text: string): string {
  let out = "";
  const source = text.normalize("NFC").replace(/γ⁰|σ⁰/g, (pair) => STAND_INS[pair]);
  for (const char of source) {
    const standIn = STAND_INS[char];
    if (standIn !== undefined) {
      out += standIn;
      continue;
    }
    const code = char.codePointAt(0) ?? 63;
    if (code >= 32 && code <= 126) out += char;
    else if (code >= 0xa0 && code <= 0xff) out += String.fromCharCode(code);
    else if (CP1252[char] !== undefined) out += String.fromCharCode(CP1252[char]);
    else out += "?";
  }
  return out;
}

/** The width of `text` in points at `size`. Non-ASCII glyphs count as an "n". */
export function textWidth(text: string, size: number, bold = false): number {
  const table = bold ? HELVETICA_BOLD : HELVETICA;
  let units = 0;
  for (const char of winAnsi(text)) {
    const code = char.charCodeAt(0);
    units += code >= 32 && code <= 126 ? table[code - 32] : 556;
  }
  return (units * size) / 1000;
}

/** A word wider than `width` - a scene id - cut into pieces that fit. */
function breakWord(word: string, size: number, width: number, bold: boolean): string[] {
  if (textWidth(word, size, bold) <= width) return [word];
  const pieces: string[] = [];
  let piece = "";
  for (const char of word) {
    if (piece && textWidth(piece + char, size, bold) > width) {
      pieces.push(piece);
      piece = "";
    }
    piece += char;
  }
  if (piece) pieces.push(piece);
  return pieces;
}

/** `text` broken into lines no wider than `width`, at word boundaries. */
export function wrapText(text: string, size: number, width: number, bold = false): string[] {
  const lines: string[] = [];
  for (const paragraph of text.split("\n")) {
    let line = "";
    const words = paragraph
      .split(/\s+/)
      .filter(Boolean)
      .flatMap((word) => breakWord(word, size, width, bold));
    for (const word of words) {
      const candidate = line ? `${line} ${word}` : word;
      if (textWidth(candidate, size, bold) <= width || !line) {
        line = candidate;
      } else {
        lines.push(line);
        line = word;
      }
    }
    lines.push(line);
  }
  return lines;
}

function escape(bytes: string): string {
  return bytes.replace(/[\\()]/g, (c) => `\\${c}`);
}

function num(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

export interface PdfImage {
  /** Baseline JPEG bytes. */
  jpeg: Uint8Array;
  width: number;
  height: number;
}

/** A document under construction. Coordinates are points from the TOP left. */
export class PdfDocument {
  private pages: string[][] = [];
  private images: PdfImage[] = [];
  private pageImages: Set<number>[] = [];
  private current = -1;

  constructor(private readonly info: { title: string; author?: string }) {}

  get pageCount(): number {
    return this.pages.length;
  }

  addPage(): void {
    this.pages.push([]);
    this.pageImages.push(new Set());
    this.current = this.pages.length - 1;
  }

  /** Draw on an earlier page - for a footer that needs the page count. */
  setPage(index: number): void {
    if (index < 0 || index >= this.pages.length) throw new RangeError("no such page");
    this.current = index;
  }

  private get ops(): string[] {
    if (this.pages.length === 0) this.addPage();
    return this.pages[this.current];
  }

  private y(top: number): number {
    return A4.height - top;
  }

  text(
    x: number,
    top: number,
    text: string,
    { size = 10, bold = false, gray = 0 }: { size?: number; bold?: boolean; gray?: number } = {},
  ): void {
    this.ops.push(
      `BT /${bold ? "F2" : "F1"} ${num(size)} Tf ${num(gray)} g ${num(x)} ${num(
        this.y(top),
      )} Td (${escape(winAnsi(text))}) Tj ET`,
    );
  }

  /** A horizontal or vertical rule. */
  line(x1: number, top1: number, x2: number, top2: number, width = 0.5, gray = 0): void {
    this.ops.push(
      `${num(gray)} G ${num(width)} w ${num(x1)} ${num(this.y(top1))} m ${num(x2)} ${num(
        this.y(top2),
      )} l S`,
    );
  }

  /** A filled rectangle, colour as 0..255 RGB. */
  box(x: number, top: number, width: number, height: number, rgb: [number, number, number]): void {
    const [r, g, b] = rgb.map((c) => num(c / 255));
    this.ops.push(
      `${r} ${g} ${b} rg ${num(x)} ${num(this.y(top + height))} ${num(width)} ${num(height)} re f`,
    );
  }

  /** An outlined rectangle. */
  frame(x: number, top: number, width: number, height: number, lineWidth = 0.5): void {
    this.ops.push(
      `0 G ${num(lineWidth)} w ${num(x)} ${num(this.y(top + height))} ${num(width)} ${num(
        height,
      )} re S`,
    );
  }

  image(image: PdfImage, x: number, top: number, width: number, height: number): void {
    let index = this.images.indexOf(image);
    if (index < 0) {
      this.images.push(image);
      index = this.images.length - 1;
    }
    this.pageImages[this.current].add(index);
    this.ops.push(
      `q ${num(width)} 0 0 ${num(height)} ${num(x)} ${num(this.y(top + height))} cm /Im${index} Do Q`,
    );
  }

  /** The finished file. */
  bytes(): Uint8Array {
    if (this.pages.length === 0) this.addPage();
    const chunks: (string | Uint8Array)[] = [];
    const offsets: number[] = [];
    let length = 0;
    const push = (chunk: string | Uint8Array) => {
      chunks.push(chunk);
      length += typeof chunk === "string" ? chunk.length : chunk.byteLength;
    };
    const object = (id: number, body: string | (string | Uint8Array)[]) => {
      offsets[id] = length;
      push(`${id} 0 obj\n`);
      for (const part of Array.isArray(body) ? body : [body]) push(part);
      push("\nendobj\n");
    };

    // 1 catalog, 2 pages, 3-4 fonts, 5 info, then images, then pages + content.
    const imageBase = 6;
    const pageBase = imageBase + this.images.length;
    const pageIds = this.pages.map((_, i) => pageBase + i * 2);

    push("%PDF-1.4\n%\xe2\xe3\xcf\xd3\n");
    object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    object(
      2,
      `<< /Type /Pages /Count ${this.pages.length} /Kids [${pageIds
        .map((id) => `${id} 0 R`)
        .join(" ")}] >>`,
    );
    object(3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
    object(
      4,
      "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    object(
      5,
      `<< /Title (${escape(winAnsi(this.info.title))}) /Author (${escape(
        winAnsi(this.info.author ?? "SatQuery"),
      )}) /Producer (SatQuery) >>`,
    );
    this.images.forEach((image, i) => {
      object(imageBase + i, [
        `<< /Type /XObject /Subtype /Image /Width ${image.width} /Height ${image.height} ` +
          `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${image.jpeg.byteLength} >>\nstream\n`,
        image.jpeg,
        "\nendstream",
      ]);
    });
    this.pages.forEach((ops, i) => {
      const xobjects = [...this.pageImages[i]].map((n) => `/Im${n} ${imageBase + n} 0 R`).join(" ");
      object(
        pageIds[i],
        `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${num(A4.width)} ${num(A4.height)}] ` +
          `/Resources << /Font << /F1 3 0 R /F2 4 0 R >>${
            xobjects ? ` /XObject << ${xobjects} >>` : ""
          } >> /Contents ${pageIds[i] + 1} 0 R >>`,
      );
      const content = ops.join("\n");
      object(pageIds[i] + 1, [`<< /Length ${content.length} >>\nstream\n`, content, "\nendstream"]);
    });

    const xref = length;
    const count = pageBase + this.pages.length * 2;
    push(`xref\n0 ${count}\n0000000000 65535 f \n`);
    for (let id = 1; id < count; id += 1) {
      push(`${String(offsets[id]).padStart(10, "0")} 00000 n \n`);
    }
    push(`trailer\n<< /Size ${count} /Root 1 0 R /Info 5 0 R >>\nstartxref\n${xref}\n%%EOF\n`);

    const out = new Uint8Array(length);
    let at = 0;
    for (const chunk of chunks) {
      if (typeof chunk === "string") {
        for (let i = 0; i < chunk.length; i += 1) out[at + i] = chunk.charCodeAt(i) & 0xff;
        at += chunk.length;
      } else {
        out.set(chunk, at);
        at += chunk.byteLength;
      }
    }
    return out;
  }
}
