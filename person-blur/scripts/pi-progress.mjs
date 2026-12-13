#!/usr/bin/env node
// Turns the event stream of `pi --mode json` into a short log, for the night script:
//
//   pi -p --mode json ... | node scripts/pi-progress.mjs
//
// One line per tool start and end, per model turn end and per error, each after the local time.
// ultra-night stops a run whose output has not grown for 30 minutes, and pi's text mode prints
// nothing until it exits, so a healthy night of long pi runs read as a stall.
//
// Token deltas (message_update) print nothing themselves. While they arrive, a "model writing" line
// follows once a minute has passed since the last line. Nothing prints on a timer, so a model
// server that hangs, before or during an answer, still leaves the log silent and reads as a stall.
// A line that is not a JSON event is copied through.
import { StringDecoder } from "node:string_decoder";
import { pathToFileURL } from "node:url";

export const WRITING_EVERY_MS = 60_000;

export function newState(now) {
  return { lastLineAt: now, turnStartAt: now };
}

// The lines one record (one LF-terminated line of pi's stdout) prints at time `now` (ms).
export function linesFor(state, record, now) {
  const lines = describe(state, record.endsWith("\r") ? record.slice(0, -1) : record, now);
  if (lines.length > 0) state.lastLineAt = now;
  return lines;
}

function describe(state, record, now) {
  if (record.trim() === "") return [];
  let event;
  try {
    event = JSON.parse(record);
  } catch {
    return [record];
  }
  if (event === null || typeof event !== "object" || typeof event.type !== "string") return [record];

  switch (event.type) {
    case "turn_start":
      state.turnStartAt = now;
      return [];
    case "message_update":
      return now - state.lastLineAt >= WRITING_EVERY_MS ? ["model writing"] : [];
    case "tool_execution_start":
      return [`tool ${event.toolName} start${after(argsSummary(event.args))}`];
    case "tool_execution_end": {
      const took = typeof event.durationMs === "number" ? `, ${duration(event.durationMs)}` : "";
      const text = resultText(event.result);
      // A read's result is the file itself; any other tool's first line says what it did.
      const said = event.isError ? oneLine(text) : event.toolName === "read" ? "" : oneLine(firstLine(text));
      return [`tool ${event.toolName} end (${event.isError ? "error" : "ok"}${took})${after(said)}`];
    }
    case "turn_end": {
      const message = event.message ?? {};
      const took = duration(now - state.turnStartAt);
      if (message.stopReason === "error" || message.stopReason === "aborted") {
        return [`turn end (${message.stopReason}, ${took})${after(oneLine(message.errorMessage ?? ""))}`];
      }
      const usage = message.usage ?? {};
      const tokensIn = (usage.input ?? 0) + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
      const said = oneLine(resultText(message));
      return [`turn end (${message.stopReason}, ${took}, ${tokensIn} tokens in, ${usage.output ?? 0} out)${after(said)}`];
    }
    case "auto_retry_start":
      return [`retrying in ${duration(event.delayMs)} (attempt ${event.attempt} of ${event.maxAttempts})`];
    case "auto_retry_end":
      return event.success ? [] : [`error: gave up after ${event.attempt} retries${after(oneLine(event.finalError ?? ""))}`];
    case "compaction_end":
      if (event.errorMessage) return [`error: compaction failed${after(oneLine(event.errorMessage))}`];
      return event.aborted ? ["error: compaction aborted"] : [];
    case "summarization_retry_scheduled":
      return [`error: summary failed, retrying in ${duration(event.delayMs)} (attempt ${event.attempt} of ${event.maxAttempts})${after(oneLine(event.errorMessage ?? ""))}`];
    case "agent_settled":
      return event.aborted ? ["error: agent run aborted"] : [];
    default: {
      const error = typeof event.errorMessage === "string" ? event.errorMessage : typeof event.error === "string" ? event.error : "";
      return error ? [`error: ${event.type}${after(oneLine(error))}`] : [];
    }
  }
}

const after = (text) => (text ? `: ${text}` : "");

function argsSummary(args) {
  if (args === null || typeof args !== "object") return "";
  for (const key of ["path", "command", "description"]) {
    if (typeof args[key] === "string") return oneLine(args[key]);
  }
  const json = JSON.stringify(args);
  return json === "{}" ? "" : oneLine(json);
}

// The text blocks of a tool result or an assistant message.
function resultText(value) {
  const content = value?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.filter((block) => block?.type === "text" && typeof block.text === "string").map((block) => block.text).join("\n");
}

const firstLine = (text) => text.split("\n").find((line) => line.trim() !== "") ?? "";

function oneLine(text, max = 120) {
  const flat = String(text).replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat;
}

function duration(ms) {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 100_000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.round(ms / 1000)} s`;
}

const clock = (now) => new Date(now).toTimeString().slice(0, 8);

function main() {
  const state = newState(Date.now());
  const decoder = new StringDecoder("utf8");
  let pending = "";
  const print = (record) => {
    const now = Date.now();
    let lines;
    try {
      lines = linesFor(state, record, now);
    } catch (error) {
      // A throw here would end this process, and pi would then die writing to a closed pipe.
      process.stderr.write(`pi-progress: could not read a record: ${error?.message ?? error}\n`);
      return;
    }
    for (const line of lines) process.stdout.write(`${clock(now)} ${line}\n`);
  };
  // Records end at LF only: pi's JSON strings may hold U+2028 and U+2029, which readline splits on.
  process.stdin.on("data", (chunk) => {
    const records = (pending + decoder.write(chunk)).split("\n");
    pending = records.pop();
    for (const record of records) print(record);
  });
  process.stdin.on("end", () => {
    const rest = pending + decoder.end();
    if (rest !== "") print(rest);
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
