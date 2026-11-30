/**
 * Number formatting for the result panel - presentation only.
 *
 * API values are never rounded; only these strings are. The result card and
 * the plain-language interpretation both format through here, so the sentence
 * under a number can never state that number differently from the card.
 */

/** An index mean on the -1..+1 scale, signed, at four decimals: "+0.5204". */
export function signedIndex(value: number): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(4)}`;
}

/** Backscatter in decibels, at two decimals: "-5.44 dB". */
export function decibels(value: number): string {
  return `${value.toFixed(2)} dB`;
}

/** A whole count with thousands separators: "16,988". */
export function pixelCount(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}

/**
 * Four significant figures, the precision the answer sentence states: "41.05",
 * "163.6", "0.5865". Large values keep their whole part: "1,234".
 */
function fourFigures(value: number): string {
  if (Math.abs(value) >= 1000) return Math.round(value).toLocaleString("en-US");
  return String(Number(value.toPrecision(4)));
}

/** An area in square kilometres: "41.05 km²". */
export function areaKm2(value: number): string {
  return `${fourFigures(value)} km²`;
}

/** A share of an area, in percent: "11.5%". */
export function share(value: number): string {
  return `${fourFigures(value)}%`;
}
