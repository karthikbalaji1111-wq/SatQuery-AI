/**
 * A picture of the workspace map exactly as it is framed on screen, for the
 * report. The map registers how to take one; the report asks for it.
 *
 * WebGL clears its drawing buffer after each frame, so the picture is taken
 * inside the next `render` event, while the frame is still there. That avoids
 * keeping every frame (`preserveDrawingBuffer`), which would slow the map for
 * a picture taken once.
 */

export type MapSnapshot = () => Promise<Blob | null>;

let current: MapSnapshot | null = null;

export function registerMapSnapshot(snapshot: MapSnapshot | null): void {
  current = snapshot;
}

/** The map as a JPEG, or null when there is no map or it cannot be read. */
export function captureMapSnapshot(): Promise<Blob | null> {
  return current ? current().catch(() => null) : Promise.resolve(null);
}

interface Capturable {
  once?(event: string, handler: () => void): unknown;
  triggerRepaint?(): void;
  getCanvas?(): HTMLCanvasElement;
}

/** The snapshot function for one MapLibre map. */
export function snapshotOf(map: Capturable, timeoutMs = 4000): MapSnapshot {
  return () =>
    new Promise((resolve) => {
      if (!map.once || !map.triggerRepaint || !map.getCanvas) {
        resolve(null);
        return;
      }
      const timer = setTimeout(() => resolve(null), timeoutMs);
      map.once("render", () => {
        try {
          map.getCanvas!().toBlob(
            (blob) => {
              clearTimeout(timer);
              resolve(blob);
            },
            "image/jpeg",
            0.9,
          );
        } catch {
          // A tainted canvas (a tile served without CORS) cannot be read.
          clearTimeout(timer);
          resolve(null);
        }
      });
      map.triggerRepaint();
    });
}
