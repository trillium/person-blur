// Reads qwen3-coder tool calls out of answer text. index.ts has Ollama stop each qwen3-coder answer
// at </tool_call>, so Ollama's own parser never reads a call and every call arrives here as text.
// That parser rewrites a call as XML and fails the whole request ("XML syntax error ... unexpected
// EOF") when a parameter is left open, which qwen3-coder does when it writes the items of pi's
// edit `edits` list as nested parameters (below). A call can also arrive as a bare
// <function=NAME> block with no <tool_call> before it.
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
//
// Two more forms are read, both written by qwen3-coder:30b for pi's edit tool:
// - A list of objects written as one nested parameter per field, the list's own parameter often
//   left open. A field name seen again starts the next object.
//
//     <parameter=edits>
//     <parameter=oldText>
//     ...
//     </parameter>
//     <parameter=newText>
//     ...
//     </parameter>
//     </function>
//
// - A list or object written as JSON with raw line breaks inside its strings, and sometimes raw
//   double quotes too: the code goes in as it stands, as in "oldText":"...expect("sized above")...".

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

interface PropertySchema {
  type?: string | string[];
  anyOf?: { type?: string | string[] }[];
  items?: { properties?: Record<string, PropertySchema> };
}

const FUNCTION_BLOCK = /<function=([^>\n]+)>([\s\S]*?)(?:<\/function>|$)/g;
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
    const schema = (tool.parameters ?? {}) as { properties?: Record<string, PropertySchema> };
    calls.push({ name: tool.name, arguments: readParameters(body, schema.properties ?? {}) });
  }
  if (calls.length === 0) return undefined;
  const rest = text.replace(FUNCTION_BLOCK, "").replace(CALL_TAG, "").trim();
  return { text: rest, calls };
}

interface Read {
  value: unknown;
  /** Where reading goes on in the function body. */
  end: number;
}

function readParameters(body: string, properties: Record<string, PropertySchema>): Record<string, unknown> {
  const args: Record<string, unknown> = {};
  const open = /<parameter=([^>\n]+)>/g;
  for (let match = open.exec(body); match; match = open.exec(body)) {
    const key = match[1].trim();
    const read = readNestedList(body, open.lastIndex, properties[key]) ?? readValue(body, open.lastIndex, properties[key]);
    args[key] = read.value;
    open.lastIndex = read.end;
  }
  return args;
}

function readValue(body: string, from: number, property: PropertySchema | undefined): Read {
  const end = /<\/parameter>|<parameter=|$/g;
  end.lastIndex = from;
  const match = end.exec(body) as RegExpExecArray;
  const value = typed(trimOneNewline(body.slice(from, match.index)), typesOf(property));
  return { value, end: match[0] === "</parameter>" ? end.lastIndex : match.index };
}

// Undefined unless `property` is a list of objects and its value opens with one of their fields.
function readNestedList(body: string, from: number, property: PropertySchema | undefined): Read | undefined {
  const fields = property && typesOf(property).includes("array") ? property.items?.properties : undefined;
  if (!fields) return undefined;
  const items: Record<string, unknown>[] = [];
  let item: Record<string, unknown> = {};
  let at = from;
  for (;;) {
    const open = /\s*<parameter=([^>\n]+)>/y;
    open.lastIndex = at;
    const key = open.exec(body)?.[1].trim();
    if (key === undefined || !Object.hasOwn(fields, key)) break;
    if (Object.hasOwn(item, key)) {
      items.push(item);
      item = {};
    }
    const field = readValue(body, open.lastIndex, fields[key]);
    item[key] = field.value;
    at = field.end;
  }
  if (Object.keys(item).length === 0) return undefined;
  items.push(item);
  const close = /\s*<\/parameter>/y;
  close.lastIndex = at;
  return { value: items, end: close.test(body) ? close.lastIndex : at };
}

function trimOneNewline(value: string): string {
  let out = value.startsWith("\n") ? value.slice(1) : value;
  if (out.endsWith("\n")) out = out.slice(0, -1);
  return out;
}

function typesOf(property: PropertySchema | undefined): string[] {
  if (!property) return [];
  const own = typeList(property.type);
  return own.length > 0 ? own : (property.anyOf ?? []).flatMap((branch) => typeList(branch.type));
}

function typeList(type: string | string[] | undefined): string[] {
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
    const value = parseJson(raw) ?? parseJson(repairJson(raw));
    if (Array.isArray(value) ? types.includes("array") : value !== null && typeof value === "object" && types.includes("object")) {
      return value;
    }
  }
  // Not the declared type: pi's argument check reports the mismatch to the model, which can call again.
  return raw;
}

function parseJson(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

type Expect = "value" | "value or ]" | "key" | "key or }" | ":" | "after value";

interface Choice {
  /** Where the raw quote read as a string's end stands. */
  quote: number;
  stack: string;
  written: number;
}

const JSON_SPACE = /[ \t\n\r]*/y;
const JSON_ESCAPE = /\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})/y;
const JSON_LITERAL = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null/y;
// Each wrong end costs a few steps when the text after it stops reading as JSON at once, as code
// does. A text built to read on for long after many wrong ends could take time exponential in
// its quotes; past this many steps it stays text. A model answer is far shorter than this, so a
// text read without going back always finishes.
const STEP_LIMIT = 1_000_000;

// The JSON the model meant: `json` with each raw control character (a line break, a tab) or raw
// double quote inside a string escaped, or undefined when no reading of its quotes is JSON. A raw
// quote inside a value is first read as the value's end. When the text after it then stops reading
// as JSON, reading goes back to the latest quote so read and takes it as part of the value. A key
// ends at its first quote, so Rust code such as `.args(["-v", "error"])` inside a value cannot pass
// for `"-v"` ending the value and `"error"` starting the next key.
function repairJson(json: string): string | undefined {
  const written: string[] = [];
  const choices: Choice[] = [];
  let stack = ""; // the closing bracket of each open list or object, innermost last
  let expect: Expect = "value";
  let inString: "key" | "value" | undefined;
  let at = 0;

  const readOutsideString = (): boolean => {
    JSON_SPACE.lastIndex = at;
    JSON_SPACE.exec(json);
    written.push(json.slice(at, JSON_SPACE.lastIndex));
    at = JSON_SPACE.lastIndex;
    const char = json[at];
    const wantsValue = expect === "value" || expect === "value or ]";
    if (char === undefined) return false;
    if (char === '"' && (wantsValue || expect === "key" || expect === "key or }")) {
      inString = wantsValue ? "value" : "key";
    } else if ((char === "{" || char === "[") && wantsValue) {
      stack += char === "{" ? "}" : "]";
      expect = char === "{" ? "key or }" : "value or ]";
    } else if (
      (char === "]" && expect === "value or ]") ||
      (char === "}" && expect === "key or }") ||
      (char === stack.at(-1) && expect === "after value")
    ) {
      stack = stack.slice(0, -1);
      expect = "after value";
    } else if (char === ":" && expect === ":") {
      expect = "value";
    } else if (char === "," && stack !== "" && expect === "after value") {
      expect = stack.endsWith("}") ? "key" : "value";
    } else if (wantsValue) {
      JSON_LITERAL.lastIndex = at;
      const literal = JSON_LITERAL.exec(json)?.[0];
      if (!literal) return false;
      written.push(literal);
      at += literal.length;
      expect = "after value";
      return true;
    } else {
      return false;
    }
    written.push(char);
    at += 1;
    return true;
  };

  const readInString = (): boolean => {
    const char = json[at];
    if (char === undefined) return false;
    if (char === "\\") {
      JSON_ESCAPE.lastIndex = at;
      const escape = JSON_ESCAPE.exec(json)?.[0];
      if (!escape) return false;
      written.push(escape);
      at += escape.length;
      return true;
    }
    if (char === '"') {
      if (inString === "value") choices.push({ quote: at, stack, written: written.length });
      expect = inString === "key" ? ":" : "after value";
      inString = undefined;
    }
    written.push(char < " " ? JSON.stringify(char).slice(1, -1) : char);
    at += 1;
    return true;
  };

  for (let step = 0; step < STEP_LIMIT; step++) {
    if (!inString && expect === "after value" && stack === "") {
      JSON_SPACE.lastIndex = at;
      JSON_SPACE.exec(json);
      if (JSON_SPACE.lastIndex === json.length) return written.join("") + json.slice(at);
    } else if (inString ? readInString() : readOutsideString()) {
      continue;
    }
    const choice = choices.pop();
    if (!choice) return undefined;
    stack = choice.stack;
    written.length = choice.written;
    written.push('\\"');
    at = choice.quote + 1;
    inString = "value";
  }
  return undefined;
}
