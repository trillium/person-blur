// node --test .pi/extensions/qwen3-coder-tool-calls/recover.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { recoverToolCalls } from "./recover.ts";

// pi 1.8's own bash tool, as its session recorded it.
const bash = {
  name: "bash",
  parameters: {
    type: "object",
    required: ["command"],
    properties: {
      command: { type: "string", description: "Shell command to execute" },
      timeout: { type: "number", description: "Timeout in seconds (optional, no default timeout)" },
    },
  },
};

// The bug: qwen3-coder:30b on Ollama 0.40.21 answered pi's "list the files using your bash tool"
// with this text, no opening <tool_call>, so pi saw an answer and no call.
test("a bare function block from qwen3-coder becomes a bash call", () => {
  const answer = "<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";

  assert.deepEqual(recoverToolCalls(answer, [bash]), {
    text: "",
    calls: [{ name: "bash", arguments: { command: "ls -la" } }],
  });
});

// The same model answered a request with a short system message this way, the sentence first.
test("the sentence before a bare function block stays as the answer's text", () => {
  const answer =
    "I'll use the bash tool to list the files in the current directory.\n\n" +
    "<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>";

  assert.deepEqual(recoverToolCalls(answer, [bash]), {
    text: "I'll use the bash tool to list the files in the current directory.",
    calls: [{ name: "bash", arguments: { command: "ls -la" } }],
  });
});
