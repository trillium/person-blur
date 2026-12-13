// Reads qwen3-coder tool calls out of answer text. Ollama's qwen3-coder parser only takes a call
// that opens with <tool_call>; when the model starts its answer with a bare <function=NAME> block,
// Ollama returns the block as plain text, and pi ends the run as if the model had answered.
//
// The format is the one Ollama's qwen3-coder renderer asks for:
//
//   <tool_call>
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
//   </tool_call>
//
// Parsing follows Qwen's reference parser rather than an XML parser: a parameter ends at its
// </parameter>, at the next <parameter=, or at </function>, and one newline is trimmed from each
// end of its value, so text inside a value (code, markup) is taken as it is.

export interface ToolSchema {
  name: string;
  parameters?: unknown;
}

export interface RecoveredCall {
  name: string;
  arguments: Record<string, unknown>;
}

export interface Recovered {
  text: string;
  calls: RecoveredCall[];
}

const FUNCTION_BLOCK = /<function=([^>\n]+)>([\s\S]*?)(?:<\/function>|$)/g;
const PARAMETER = /<parameter=([^>\n]+)>([\s\S]*?)(?:<\/parameter>|(?=<parameter=)|$)/g;
const CALL_TAG = /<\/?tool_call>/g;

/**
 * The calls written as text in `text`, with the rest of the text, or undefined when there is no
 * call or a block names a tool that is not in `tools` (then it is prose about a call, not one).
 */
export function recoverToolCalls(text: string, tools: readonly ToolSchema[]): Recovered | undefined {
  const byName = new Map(tools.map((tool) => [tool.name, tool]));
  const calls: RecoveredCall[] = [];
  for (const [, rawName, body] of text.matchAll(FUNCTION_BLOCK)) {
    const tool = byName.get(rawName.trim());
    if (!tool) return undefined;
    const args: Record<string, unknown> = {};
    for (const [, rawKey, rawValue] of body.matchAll(PARAMETER)) {
      const key = rawKey.trim();
      args[key] = typed(trimOneNewline(rawValue), propertyTypes(tool, key));
    }
    calls.push({ name: tool.name, arguments: args });
  }
  if (calls.length === 0) return undefined;
  const rest = text.replace(FUNCTION_BLOCK, "").replace(CALL_TAG, "").trim();
  return { text: rest, calls };
}

function trimOneNewline(value: string): string {
  let out = value.startsWith("\n") ? value.slice(1) : value;
  if (out.endsWith("\n")) out = out.slice(0, -1);
  return out;
}

function propertyTypes(tool: ToolSchema, key: string): string[] {
  const schema = (tool.parameters ?? {}) as { properties?: Record<string, PropertySchema> };
  const property = schema.properties?.[key];
  if (!property) return [];
  const own = typesOf(property.type);
  return own.length > 0 ? own : (property.anyOf ?? []).flatMap((branch) => typesOf(branch.type));
}

interface PropertySchema {
  type?: string | string[];
  anyOf?: { type?: string | string[] }[];
}

function typesOf(type: string | string[] | undefined): string[] {
  if (type === undefined) return [];
  return Array.isArray(type) ? type : [type];
}

// Values arrive as text. A parameter that may be a string keeps it; otherwise the declared type
// decides, in Ollama's order: boolean, integer, number, array, object, then the text itself.
function typed(raw: string, types: readonly string[]): unknown {
  if (types.length === 0 || types.includes("string")) return raw;
  if (types.includes("boolean") && /^(true|false)$/i.test(raw.trim())) return raw.trim().toLowerCase() === "true";
  if ((types.includes("integer") || types.includes("number")) && raw.trim() !== "") {
    const value = Number(raw.trim());
    if (Number.isFinite(value) && (types.includes("number") || Number.isInteger(value))) return value;
  }
  if (types.includes("array") || types.includes("object")) {
    try {
      const value: unknown = JSON.parse(raw);
      if (Array.isArray(value) ? types.includes("array") : value !== null && typeof value === "object" && types.includes("object")) {
        return value;
      }
    } catch {
      // Not JSON: pi's argument check reports the mismatch to the model, which can call again.
    }
  }
  return raw;
}
