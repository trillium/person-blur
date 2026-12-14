#!/usr/bin/env node
// Turns the event stream of `claude -p --output-format stream-json --verbose` into a short log, for
// scripts/autoresearch-claude.sh, as scripts/pi-progress.mjs does for pi:
//
//   claude -p --output-format stream-json --verbose ... | node scripts/claude-progress.mjs [events.jsonl]
//
// One line per session start, tool start and end, model text and run end, each after the local
// time. ultra-night stops a job whose output has not grown for 30 minutes, and claude's text mode
// prints nothing until it exits. Nothing prints on a timer, so a hung run still reads as a stall.
// With a file argument every event is also appended to that file, as it arrives: the run store
// reads the run's turns, tokens and cost from its result events (scripts/autoresearch-runs.mjs).
// A line that is not a JSON event is copied through.
import { appendFileSync } from "node:fs";
import { StringDecoder } from "node:string_decoder";
import { pathToFileURL } from "node:url";

export function newState() {
  return { tools: new Map() };
}

// The lines one record (one line of claude's stdout) prints at time `now` (ms).
export function linesFor(state, record, now) {
  if (record.endsWith("\r")) record = record.slice(0, -1);
  if (record.trim() === "") return [];
  let event;
  try {
    event = JSON.parse(record);
  } catch {
    return [record];
  }
  if (event === null || typeof event !== "object" || typeof event.type !== "string") return [record];

  switch (event.type) {
    case "system":
      return event.subtype === "init" ? [`session start${event.model ? ` (model ${event.model})` : ""}`] : [];
    case "assistant": {
      const message = event.message ?? {};
      const lines = [];
      for (const block of Array.isArray(message.content) ? message.content : []) {
        if (block?.type === "tool_use") {
          state.tools.set(block.id, { name: block.name, startedAt: now });
          lines.push(`tool ${block.name} start${after(inputSummary(block.input))}`);
        } else if (block?.type === "text" && block.text?.trim()) {
          const usage = message.usage ?? {};
          const tokensIn = (usage.input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0);
          lines.push(`model (${tokensIn} tokens in, ${usage.output_tokens ?? 0} out)${after(oneLine(block.text))}`);
        }
      }
      if (event.error) lines.push(`error: ${oneLine(String(event.error))}`);
      return lines;
    }
    case "user": {
      const lines = [];
      const content = event.message?.content;
      for (const block of Array.isArray(content) ? content : []) {
        if (block?.type !== "tool_result") continue;
        const tool = state.tools.get(block.tool_use_id);
        state.tools.delete(block.tool_use_id);
        const name = tool?.name ?? "?";
        const took = tool ? `, ${duration(now - tool.startedAt)}` : "";
        const text = resultText(block.content);
        // A read's result is the file itself; any other tool's first line says what it did.
        const said = block.is_error ? oneLine(text) : name === "Read" ? "" : oneLine(firstLine(text));
        lines.push(`tool ${name} end (${block.is_error ? "error" : "ok"}${took})${after(said)}`);
      }
      return lines;
    }
    case "result": {
      const cost = typeof event.total_cost_usd === "number" ? `, $${event.total_cost_usd.toFixed(2)}` : "";
      const took = typeof event.duration_ms === "number" ? `, ${duration(event.duration_ms)}` : "";
      const lines = [`run end (${event.subtype ?? "done"}, ${event.num_turns ?? "?"} turns${cost}${took})${after(oneLine(event.result ?? ""))}`];
      if (event.is_error) lines.push(`error: ${event.subtype ?? "run failed"}`);
      return lines;
    }
    default:
      return [];
  }
}

const after = (text) => (text ? `: ${text}` : "");

function inputSummary(input) {
  if (input === null || typeof input !== "object") return "";
  for (const key of ["file_path", "command", "pattern", "path", "description"]) {
    if (typeof input[key] === "string") return oneLine(input[key]);
  }
  const json = JSON.stringify(input);
  return json === "{}" ? "" : oneLine(json);
}

function resultText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.filter((b) => b?.type === "text" && typeof b.text === "string").map((b) => b.text).join("\n");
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

function main(eventsFile) {
  const state = newState();
  const decoder = new StringDecoder("utf8");
  let pending = "";
  const print = (record) => {
    const now = Date.now();
    if (eventsFile) {
      try {
        appendFileSync(eventsFile, `${record}\n`);
      } catch (error) {
        process.stderr.write(`claude-progress: could not write ${eventsFile}: ${error?.message ?? error}\n`);
      }
    }
    let lines;
    try {
      lines = linesFor(state, record, now);
    } catch (error) {
      // A throw here would end this process, and claude would then die writing to a closed pipe.
      process.stderr.write(`claude-progress: could not read a record: ${error?.message ?? error}\n`);
      return;
    }
    for (const line of lines) process.stdout.write(`${clock(now)} ${line}\n`);
  };
  // Records end at LF only: JSON strings may hold U+2028 and U+2029, which readline splits on.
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

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main(process.argv[2]);
