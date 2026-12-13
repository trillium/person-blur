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
