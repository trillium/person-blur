// Has Ollama hand back qwen3-coder tool calls as text and turns that text into real tool calls,
// so pi runs the tool instead of failing the request or ending the run. See recover.ts for the
// format and why Ollama's own parser is left out.
// Loads with the project's other pi settings, which need project trust (`pi --approve`).
import { randomUUID } from "node:crypto";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { recoverToolCalls } from "./recover.ts";

// A request's stop list replaces the model's own, so it repeats the three that qwen3-coder:30b's
// Ollama model file sets. Ollama leaves out the stop text itself, so an answer ends at </function>.
const STOP = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "</tool_call>"];

export default function (pi: ExtensionAPI) {
  pi.on("before_provider_request", (event) => {
    const payload = event.payload as { model?: unknown };
    if (typeof payload.model !== "string" || !payload.model.startsWith("qwen3-coder")) return undefined;
    return { ...payload, stop: STOP };
  });

  pi.on("message_end", (event) => {
    const message = event.message;
    if (message.role !== "assistant" || !message.model.startsWith("qwen3-coder")) return;
    // A call cut off by the output limit ("length") must not run with half its arguments.
    if (message.stopReason !== "stop") return;
    if (message.content.some((block) => block.type === "toolCall")) return;

    const text = message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
    const active = new Set(pi.getActiveTools());
    const recovered = recoverToolCalls(text, pi.getAllTools().filter((tool) => active.has(tool.name)));
    if (!recovered) return;

    // pi executes the tool calls of the message as this handler returns it.
    const calls = recovered.calls.map((call) => ({
      type: "toolCall" as const,
      id: `call_${randomUUID().replaceAll("-", "").slice(0, 8)}`,
      name: call.name,
      arguments: call.arguments,
    }));
    const kept = message.content.filter((block) => block.type !== "text");
    const prose = recovered.text ? [{ type: "text" as const, text: recovered.text }] : [];
    return { message: { ...message, content: [...kept, ...prose, ...calls], stopReason: "toolUse" as const } };
  });
}
