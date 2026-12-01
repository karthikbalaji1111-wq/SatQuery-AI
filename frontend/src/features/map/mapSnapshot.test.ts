import { afterEach, describe, expect, it } from "vitest";

import { captureMapSnapshot, registerMapSnapshot, snapshotOf } from "./mapSnapshot";

afterEach(() => registerMapSnapshot(null));

function fakeMap(blob: Blob | null, { throws = false } = {}) {
  let onRender: (() => void) | null = null;
  return {
    repaints: 0,
    once(event: string, handler: () => void) {
      if (event === "render") onRender = handler;
    },
    triggerRepaint() {
      this.repaints += 1;
      onRender?.();
    },
    getCanvas() {
      return {
        toBlob(callback: (b: Blob | null) => void, type: string) {
          if (throws) throw new Error("tainted");
          expect(type).toBe("image/jpeg");
          callback(blob);
        },
      } as unknown as HTMLCanvasElement;
    },
  };
}

describe("map snapshot", () => {
  it("takes the picture inside the next frame", async () => {
    const blob = new Blob(["jpeg"]);
    const map = fakeMap(blob);
    registerMapSnapshot(snapshotOf(map));
    expect(await captureMapSnapshot()).toBe(blob);
    expect(map.repaints).toBe(1);
  });

  it("gives nothing when there is no map, or its canvas cannot be read", async () => {
    expect(await captureMapSnapshot()).toBeNull();
    registerMapSnapshot(snapshotOf(fakeMap(null, { throws: true })));
    expect(await captureMapSnapshot()).toBeNull();
  });

  it("gives up when no frame is drawn", async () => {
    registerMapSnapshot(snapshotOf({ once() {}, triggerRepaint() {}, getCanvas: () => null as never }, 10));
    expect(await captureMapSnapshot()).toBeNull();
  });
});
