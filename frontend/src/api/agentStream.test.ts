/**
 * The streaming agent client: reading server-sent events in whatever chunks
 * the network delivers them, refusing malformed progress, and falling back to
 * the plain route on a server that predates the stream.
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import { FLOOD_KUTTANAD } from "../features/agent/m6Fixtures";
import { askAgentStream, asRunProgress, splitEvents } from "./agent";
import { ApiError } from "./client";
import type { RunProgress } from "./types";

const LOCATED = {
  stage: "location",
  message: "Located Kuttanad, Alappuzha, Kerala, India",
  done: null,
  total: null,
  bbox: [76.35, 9.3, 76.5, 9.5],
};
const TILE = {
  stage: "measurement", message: "Reading tiles", done: 3, total: 12, bbox: null,
};

function sse(name: string, data: unknown): string {
  return `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
}

/** A streamed response delivering `text` in chunks of `size` characters. */
function streamed(text: string, size = 7): Response {
  const bytes = new TextEncoder().encode(text);
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += size) {
        controller.enqueue(bytes.slice(i, i + size));
      }
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream; charset=utf-8" },
  });
}

function stub(...responses: Response[]) {
  const fn = vi.fn();
  for (const response of responses) fn.mockResolvedValueOnce(response);
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("splitEvents", () => {
  it("keeps a half-received event for the next chunk", () => {
    const { events, rest } = splitEvents(
      'event: progress\ndata: {"a":1}\n\nevent: result\ndata: {"b"',
    );
    expect(events).toEqual([{ name: "progress", data: '{"a":1}' }]);
    expect(rest).toBe('event: result\ndata: {"b"');
  });

  it("drops keep-alive comments and reads CRLF line ends", () => {
    const { events } = splitEvents(': keep-alive\r\n\r\nevent: result\r\ndata: {}\r\n\r\n');
    expect(events).toEqual([{ name: "result", data: "{}" }]);
  });
});

describe("asRunProgress", () => {
  it("accepts a report the server sends", () => {
    expect(asRunProgress(TILE)).toEqual(TILE);
  });

  it.each([
    [{ ...TILE, stage: "uploading" }],
    [{ ...TILE, message: "" }],
    [{ ...TILE, message: "x".repeat(301) }],
    [null],
    ["Reading tiles"],
  ])("refuses %j", (value) => {
    expect(asRunProgress(value)).toBeNull();
  });

  it.each([
    [[76.5, 9.3, 76.35, 9.5]],
    [[76.35, 9.3, 76.5]],
    [[76.35, 9.3, 200, 9.5]],
    [["76", 9.3, 76.5, 9.5]],
  ])("drops an area that is not one: %j", (bbox) => {
    expect(asRunProgress({ ...LOCATED, bbox })?.bbox).toBeNull();
  });

  it("drops a count that cannot be right, keeping the message", () => {
    expect(asRunProgress({ ...TILE, done: 13 })).toEqual({ ...TILE, done: null, total: null });
    expect(asRunProgress({ ...TILE, done: -1 })).toEqual({ ...TILE, done: null, total: null });
  });
});

describe("askAgentStream", () => {
  it("reports each step, then resolves with the validated result", async () => {
    stub(
      streamed(
        sse("progress", LOCATED) +
          ": keep-alive\n\n" +
          sse("progress", TILE) +
          sse("result", FLOOD_KUTTANAD),
      ),
    );
    const seen: RunProgress[] = [];
    const result = await askAgentStream("Map flooding in Kuttanad", {
      onProgress: (p) => seen.push(p),
    });
    expect(seen).toEqual([LOCATED, TILE]);
    expect(result.status).toBe("ok");
    expect(result.evidence.analysis?.flood?.flooded_area_km2).toBeCloseTo(41.0469);
  });

  it("posts the question to the stream route and asks for events", async () => {
    const fetch = stub(streamed(sse("result", FLOOD_KUTTANAD)));
    await askAgentStream("Map flooding in Kuttanad", { provider: "gemini" });
    const [url, init] = fetch.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/v1\/query\/agent\/stream$/);
    expect(init.headers.Accept).toBe("text/event-stream");
    expect(JSON.parse(init.body)).toEqual({
      question: "Map flooding in Kuttanad",
      provider: "gemini",
    });
  });

  it("turns an error event into an ApiError carrying the server's code", async () => {
    stub(
      streamed(
        sse("progress", LOCATED) +
          sse("error", { error: { code: "workflow_timeout", message: "Too slow." } }),
      ),
    );
    const error = await askAgentStream("q").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).code).toBe("workflow_timeout");
    expect((error as ApiError).message).toBe("Too slow.");
  });

  it("says so when the stream ends with no result", async () => {
    stub(streamed(sse("progress", LOCATED)));
    const error = await askAgentStream("q").catch((e: unknown) => e);
    expect((error as ApiError).code).toBe("stream_interrupted");
  });

  it("reads a refusal sent before the stream as the usual JSON error", async () => {
    stub(
      new Response(
        JSON.stringify({ error: { code: "service_overloaded", message: "Busy." } }),
        { status: 503, headers: { "content-type": "application/json" } },
      ),
    );
    const error = await askAgentStream("q").catch((e: unknown) => e);
    expect((error as ApiError).status).toBe(503);
    expect((error as ApiError).code).toBe("service_overloaded");
  });

  it("falls back to the plain route on a server without the stream", async () => {
    const fetch = stub(
      new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 }),
      new Response(JSON.stringify(FLOOD_KUTTANAD), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );
    const result = await askAgentStream("q");
    expect(result.status).toBe("ok");
    expect(String(fetch.mock.calls[1][0])).toMatch(/\/api\/v1\/query\/agent$/);
  });
});
