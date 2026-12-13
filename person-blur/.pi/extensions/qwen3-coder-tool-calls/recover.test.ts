// node --test .pi/extensions/qwen3-coder-tool-calls/recover.test.ts
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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

// pi 1.8's own edit tool, as its request to Ollama sent it.
const edit = {
  name: "edit",
  parameters: {
    type: "object",
    required: ["path", "edits"],
    properties: {
      path: { type: "string", description: "Path to the file to edit (relative or absolute)" },
      edits: {
        type: "array",
        items: {
          type: "object",
          required: ["oldText", "newText"],
          properties: {
            oldText: { type: "string", description: "Exact text for one targeted replacement." },
            newText: { type: "string", description: "Replacement text for this targeted edit." },
          },
        },
      },
    },
  },
};

// The fixtures are qwen3-coder:30b answers from the overnight loop's own pi session, taken from
// Ollama with </tool_call> as a stop so they arrive as text, as index.ts asks for them.
const fixture = (name: string) => readFileSync(new URL(`fixtures/${name}`, import.meta.url), "utf8");

const segmentImpl = `impl Segmenter for SelfieSegmenter {
    fn segment(&mut self, rgb: &[f32], width: usize, height: usize) -> Result<Mask> {
        ensure!(rgb.len() == width * height * 3, "segmentation input has the wrong size");
        let input = tract_ndarray::Array4::from_shape_vec((1, 3, height, width), rgb.to_vec())?.into_tensor();
        let outputs = self.plan(width, height)?.run(tvec!(input.into()))?;
        let alphas = outputs[0].to_plain_array_view::<f32>()?;
        ensure!(alphas.len() == width * height, "model returned {} values for {width}x{height}", alphas.len());
        Ok(Mask::new(width, height, alphas.iter().map(|v| v.clamp(0.0, 1.0)).collect()))
    }
}`;

// The bug: Ollama 0.40.21 failed every request whose answer wrote the edits this way, with
// "XML syntax error on line 30: unexpected EOF", because the edits parameter is never closed.
test("edits written as nested parameters become one edit of pi's edit tool", () => {
  const recovered = recoverToolCalls(fixture("edit-as-nested-parameters.txt"), [edit]);

  assert.deepEqual(recovered?.calls, [
    { name: "edit", arguments: { path: "src/segment.rs", edits: [{ oldText: segmentImpl, newText: segmentImpl }] } },
  ]);
  assert.equal(
    recovered?.text,
    "Based on my analysis of the code and the prompt instructions, I'll now run an experiment to optimize for " +
      "`instructions_m_per_frame` by reusing input tensors instead of building a new Vec each frame, as suggested " +
      "in the notes section.\n\nLet me make this optimization to the segment.rs file:",
  );
});

// The bug: pi refused this call with "edits.0: expected object, got string", since JSON allows no
// raw line break inside a string.
test("edits written as JSON with raw line breaks keep the code's line breaks", () => {
  const recovered = recoverToolCalls(fixture("edit-as-json-with-line-breaks.txt"), [edit]);

  const reused = segmentImpl.replace(
    "        let input = tract_ndarray::Array4::from_shape_vec((1, 3, height, width), rgb.to_vec())?.into_tensor();",
    "        let mut input_vec = Vec::new();\n" +
      "        input_vec.extend_from_slice(rgb);\n" +
      "        let input = tract_ndarray::Array4::from_shape_vec((1, 3, height, width), input_vec)?.into_tensor();",
  );
  assert.deepEqual(recovered?.calls, [
    { name: "edit", arguments: { path: "src/segment.rs", edits: [{ oldText: segmentImpl, newText: reused }] } },
  ]);
});

// The bug: in a night run pi refused 4 of 31 edit calls with "edits.0: expected object, got
// string", because the model copied the code into the JSON as it stands, quotes of Rust string
// literals such as expect("sized above") included. This fixture is the first of them: pi's session
// kept the edits parameter as the model wrote it, and the call markup around it is written back.
test("edits written as JSON with raw quotes keep the code's quotes", () => {
  const recovered = recoverToolCalls(fixture("edit-as-json-with-raw-quotes.txt"), [edit]);

  const upload = `    /// Uploads a CPU frame into the backend's frame texture.
    pub fn upload(&mut self, frame: &Frame, mask_size: (u32, u32), seg_size: (u32, u32)) {
        self.ensure_sized((frame.width, frame.height), mask_size, seg_size);
        let s = self.sized.as_ref().expect("sized above");
        self.ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &s.frame_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &frame.rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(frame.width * 4), rows_per_image: None },
            wgpu::Extent3d { width: frame.width, height: frame.height, depth_or_array_layers: 1 },
        );
    }`;
  const commented = upload.replace(
    `.expect("sized above");\n`,
    `.expect("sized above");\n        // Use a persistent staging buffer for uploads to reduce allocation overhead\n`,
  );
  assert.deepEqual(recovered?.calls, [
    { name: "edit", arguments: { path: "src/gpu.rs", edits: [{ newText: commented, oldText: upload }] } },
  ]);
});

// No recorded answer had a raw quote before a comma, which reads like the end of oldText and the
// start of the next key. This one is the recorded answers' form carrying a real line of
// src/video.rs, whose arguments are string literals.
test("a raw quote before a comma in the code does not end the edit's text", () => {
  const oldLine = `            .args(["-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"])`;
  const newLine = `            .args(["-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p"])`;
  const answer =
    "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/video.rs\n</parameter>\n<parameter=edits>\n" +
    `[{"oldText":"${oldLine}","newText":"${newLine}"}]` +
    "\n</parameter>\n</function>\n";

  assert.deepEqual(recoverToolCalls(answer, [edit])?.calls, [
    { name: "edit", arguments: { path: "src/video.rs", edits: [{ oldText: oldLine, newText: newLine }] } },
  ]);
});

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
