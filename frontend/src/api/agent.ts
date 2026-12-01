import { config } from "../config/env";
import { ApiError, apiRequest, readJson } from "./client";
import { asAgentResult } from "./validate";
import type {
  AgentQuestionRequest,
  AgentResult,
  AiProvider,
  RunProgress,
} from "./types";

interface AskOptions {
  provider?: AiProvider | null;
  model?: string | null;
  signal?: AbortSignal;
}

function requestBody({ provider = null, model = null }: AskOptions, question: string) {
  // `provider` and `model` select the inference backend for this run only.
  // Each is omitted when unset, so a default request stays byte-identical to
  // the previous contract. Neither ever carries a credential - keys live
  // server-side and no key is exposed to the browser.
  const body: AgentQuestionRequest = { question };
  if (provider !== null) body.provider = provider;
  if (model !== null) body.model = model;
  return body;
}

/**
 * Ask the agent a free-form question.
 *
 * A language model chooses which of the existing deterministic analyses to run;
 * the server validates that choice against a closed tool set, executes it, and
 * validates the generated answer against the evidence before returning.
 *
 * Every agent outcome is a 200 - including `planner_unavailable`,
 * `synthesis_unavailable` and `answer_withheld`, which carry the deterministic
 * evidence with no answer. Only transport and genuine faults reject.
 */
export async function askAgent(
  question: string,
  options: AskOptions = {},
): Promise<AgentResult> {
  // Every panel reads `trace.steps` and `evidence.items` directly, so a
  // response that lacks them is refused here rather than failing later inside a
  // component with no idea where the bad value came from.
  return asAgentResult(
    await apiRequest<unknown>("/api/v1/query/agent", {
      method: "POST",
      body: requestBody(options, question),
      signal: options.signal,
    }),
  );
}

const STAGES = new Set(["question", "location", "scenes", "measurement", "answer"]);

/** A real lon/lat box, or null: a malformed one must never move the map. */
function asBbox(value: unknown): RunProgress["bbox"] {
  if (!Array.isArray(value) || value.length !== 4) return null;
  if (!value.every((n) => typeof n === "number" && Number.isFinite(n))) return null;
  const [west, south, east, north] = value as number[];
  const lon = (n: number) => n >= -180 && n <= 180;
  const lat = (n: number) => n >= -90 && n <= 90;
  if (!lon(west) || !lon(east) || !lat(south) || !lat(north)) return null;
  if (west >= east || south >= north) return null;
  return [west, south, east, north];
}

/** A progress event as the server sent it, or null when it is not one. */
export function asRunProgress(value: unknown): RunProgress | null {
  if (typeof value !== "object" || value === null) return null;
  const { stage, message, done, total, bbox } = value as Record<string, unknown>;
  if (typeof stage !== "string" || !STAGES.has(stage)) return null;
  if (typeof message !== "string" || message === "" || message.length > 300) return null;
  const count = (n: unknown) =>
    typeof n === "number" && Number.isInteger(n) && n >= 0 ? n : null;
  const finished = count(done);
  const all = count(total);
  const counted = finished !== null && all !== null && finished <= all;
  return {
    stage: stage as RunProgress["stage"],
    message,
    done: counted ? finished : null,
    total: counted ? all : null,
    bbox: asBbox(bbox),
  };
}

/** Each complete `event:`/`data:` block in `buffer`, and what is left over. */
export function splitEvents(buffer: string): {
  events: { name: string; data: string }[];
  rest: string;
} {
  const normalised = buffer.replace(/\r\n/g, "\n");
  const blocks = normalised.split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = [];
  for (const block of blocks) {
    let name = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue; // a keep-alive comment
      if (line.startsWith("event:")) name = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (data.length > 0) events.push({ name, data: data.join("\n") });
  }
  return { events, rest };
}

/**
 * Ask the agent, hearing each stage as it happens.
 *
 * The same run as {@link askAgent} - same server code, same result - reported
 * while it works: the place resolved, the scenes found, the tile being read,
 * the answer being checked. `onProgress` is told each step; the promise
 * resolves with the result, validated exactly as `askAgent` validates it.
 *
 * A server without the streaming route (one deployed before it existed)
 * answers 404, and the run is sent to `/agent` instead: no progress, the same
 * answer. A response that arrives in one piece rather than as a stream is read
 * as the plain result it is.
 */
export async function askAgentStream(
  question: string,
  options: AskOptions & { onProgress?: (progress: RunProgress) => void } = {},
): Promise<AgentResult> {
  const { signal, onProgress } = options;
  const url = `${config.apiBaseUrl}/api/v1/query/agent/stream`;

  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(requestBody(options, question)),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ApiError(`Network request to ${url} failed`, 0, "network_error");
  }

  if (response.status === 404 || response.status === 405) {
    return askAgent(question, options);
  }
  const type = response.headers?.get?.("content-type") ?? "";
  if (!response.ok || !type.includes("text/event-stream") || !response.body) {
    // Refused before the run began (the usual JSON error), or answered whole.
    return asAgentResult(await readJson<unknown>(response));
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: true });
      if (done) buffer += decoder.decode() + "\n\n";
      const { events, rest } = splitEvents(buffer);
      buffer = rest;
      for (const event of events) {
        let data: unknown;
        try {
          data = JSON.parse(event.data);
        } catch {
          throw new ApiError(
            "The server sent an unreadable progress update.",
            response.status,
            "invalid_response",
          );
        }
        if (event.name === "progress") {
          const progress = asRunProgress(data);
          if (progress !== null) onProgress?.(progress);
        } else if (event.name === "result") {
          return asAgentResult(data);
        } else if (event.name === "error") {
          const body = data as { error?: { code?: string; message?: string } };
          throw new ApiError(
            body.error?.message ?? "The run failed.",
            response.status,
            body.error?.code ?? "http_error",
          );
        }
      }
      if (done) break;
    }
  } catch (error) {
    if (error instanceof ApiError || signal?.aborted) throw error;
    throw new ApiError(
      "The connection closed before the run finished. Please try again.",
      0,
      "stream_interrupted",
    );
  } finally {
    reader.releaseLock?.();
  }
  throw new ApiError(
    "The connection closed before the run finished. Please try again.",
    0,
    "stream_interrupted",
  );
}
