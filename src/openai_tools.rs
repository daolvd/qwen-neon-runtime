//! Native OpenAI Tool Calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`)
//! and Structured Output (`response_format`) aligned with Qwen4's official chat template.
//!
//! Zero external crate dependencies: parses OpenAI tool schemas via `crate::json::JsonVal`,
//! renders Qwen4's native `<tools>` + `<tool_call><function=...><parameter=...>` special-token
//! sequences, and incrementally parses both Qwen4 XML tool calls and JSON fallback blocks
//! during SSE streaming or non-streaming completion.

use std::collections::HashMap;

use crate::json::{json_escape, parse_json, parse_json_exact, JsonVal};
use crate::tokenizer_qwen4::{Qwen4Tokenizer, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN};

const TAG_TOOL_OPEN: &str = "<tool_call>";
const TAG_TOOL_CLOSE: &str = "</tool_call>";

/// OpenAI `tool_choice` directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolChoice {
    Auto,
    None,
    Required,
    Function(String),
}

/// OpenAI `response_format` directive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, schema_json: String },
}

/// Normalized function tool definition extracted from `tools[]`.
#[derive(Debug, Clone)]
pub(crate) struct ToolSpec {
    pub(crate) name: String,
    pub(crate) rendered_json: String,
    /// Parameter name -> declared JSON Schema `type` (e.g. `"string"`, `"integer"`, `"boolean"`).
    pub(crate) param_types: HashMap<String, String>,
}

/// Parsed request-level tool calling and response format settings.
#[derive(Debug, Clone)]
pub(crate) struct OpenAiToolsConfig {
    pub(crate) tools: Vec<ToolSpec>,
    pub(crate) tool_choice: ToolChoice,
    pub(crate) response_format: ResponseFormat,
}

impl Default for OpenAiToolsConfig {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            response_format: ResponseFormat::Text,
        }
    }
}

impl OpenAiToolsConfig {
    /// Returns `true` if tools are active for prompt injection and `<tool_call>` parsing.
    #[inline]
    pub(crate) fn tools_active(&self) -> bool {
        !self.tools.is_empty() && !matches!(self.tool_choice, ToolChoice::None)
    }

    #[inline]
    pub(crate) fn wants_json_response(&self) -> bool {
        matches!(
            self.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. }
        )
    }

    /// Look up declared JSON Schema type for `(fn_name, param_name)`.
    pub(crate) fn param_type(&self, fn_name: &str, param_name: &str) -> Option<&str> {
        self.tools
            .iter()
            .find(|t| t.name == fn_name)
            .and_then(|t| t.param_types.get(param_name))
            .map(|s| s.as_str())
    }
}

/// A parsed function tool call ready for OpenAI JSON serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedToolCall {
    pub(crate) id: String,
    pub(crate) index: usize,
    pub(crate) name: String,
    /// Canonical JSON object string (e.g. `{"path":"src/main.rs","start_line":1}`).
    pub(crate) arguments_json: String,
}

impl ParsedToolCall {
    /// Serializes as an OpenAI `message.tool_calls[i]` object.
    pub(crate) fn to_openai_message_json(&self) -> String {
        format!(
            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments_json),
        )
    }

    /// Serializes as an OpenAI streaming `delta.tool_calls[0]` header chunk (id + function name).
    pub(crate) fn to_openai_stream_head_delta(&self) -> String {
        format!(
            "[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"\"}}}}]",
            self.index,
            json_escape(&self.id),
            json_escape(&self.name),
        )
    }

    /// Serializes as an OpenAI streaming `delta.tool_calls[0]` arguments payload chunk.
    pub(crate) fn to_openai_stream_args_delta(&self) -> String {
        format!(
            "[{{\"index\":{},\"function\":{{\"arguments\":\"{}\"}}}}]",
            self.index,
            json_escape(&self.arguments_json),
        )
    }
}

/// Parses `tools`, `tool_choice`, and `response_format` from an OpenAI `/v1/chat/completions` JSON body.
pub(crate) fn parse_openai_tools_config(val: &JsonVal) -> Result<OpenAiToolsConfig, String> {
    let mut cfg = OpenAiToolsConfig::default();

    if let Some(raw_tools) = val.get("tools") {
        match raw_tools {
            JsonVal::Null => {}
            JsonVal::Arr(arr) => {
                for (i, item) in arr.iter().enumerate() {
                    let Some(entries) = item.as_obj() else {
                        return Err(format!(
                            "`tools[{i}]` must be an object with a function specification."
                        ));
                    };
                    let _ = entries;
                    let func_val = if let Some(f) = item.get("function") {
                        f
                    } else {
                        item
                    };
                    let Some(name) = func_val
                        .get_str("name")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        return Err(format!(
                            "`tools[{i}]` is missing non-empty `function.name`."
                        ));
                    };

                    let mut param_types = HashMap::new();
                    if let Some(props) = func_val
                        .get("parameters")
                        .and_then(|p| p.get("properties"))
                        .and_then(|p| p.as_obj())
                    {
                        for (pname, pschema) in props {
                            if let Some(ty) = pschema.get_str("type") {
                                param_types.insert(pname.clone(), ty.to_ascii_lowercase());
                            } else if let Some(JsonVal::Arr(types)) = pschema.get("type") {
                                if let Some(primary) = types
                                    .iter()
                                    .filter_map(|v| v.as_str())
                                    .find(|s| !s.eq_ignore_ascii_case("null"))
                                {
                                    param_types.insert(pname.clone(), primary.to_ascii_lowercase());
                                }
                            }
                        }
                    }

                    let rendered_json = if item.get_str("type") == Some("function")
                        && item.get("function").is_some()
                    {
                        item.to_json()
                    } else {
                        format!(
                            "{{\"type\":\"function\",\"function\":{}}}",
                            func_val.to_json()
                        )
                    };

                    cfg.tools.push(ToolSpec {
                        name: name.to_string(),
                        rendered_json,
                        param_types,
                    });
                }
            }
            _ => return Err("`tools` must be an array of tool objects.".to_string()),
        }
    }

    if let Some(tc) = val.get("tool_choice") {
        cfg.tool_choice = match tc {
            JsonVal::Null => ToolChoice::Auto,
            JsonVal::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "required" => ToolChoice::Required,
                other => {
                    return Err(format!(
                        "Unsupported `tool_choice` value '{other}'. Expected 'auto', 'none', 'required', or a function object."
                    ))
                }
            },
            JsonVal::Obj(_) => {
                let fn_name = tc
                    .get("function")
                    .and_then(|f| f.get_str("name"))
                    .or_else(|| tc.get_str("name"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                match fn_name {
                    Some(name) => ToolChoice::Function(name.to_string()),
                    None => {
                        return Err(
                            "`tool_choice` object must specify `function.name`.".to_string()
                        )
                    }
                }
            }
            _ => return Err("`tool_choice` must be a string or object.".to_string()),
        };
    }

    if let Some(rf) = val.get("response_format") {
        if let Some(ty) = rf.get_str("type") {
            match ty.trim().to_ascii_lowercase().as_str() {
                "text" => cfg.response_format = ResponseFormat::Text,
                "json_object" => cfg.response_format = ResponseFormat::JsonObject,
                "json_schema" => {
                    let js = rf.get("json_schema");
                    let name = js
                        .and_then(|j| j.get_str("name"))
                        .unwrap_or("response")
                        .to_string();
                    let schema_json = js
                        .and_then(|j| j.get("schema"))
                        .map(|s| s.to_json())
                        .unwrap_or_else(|| "{}".to_string());
                    cfg.response_format = ResponseFormat::JsonSchema { name, schema_json };
                }
                other => {
                    return Err(format!(
                        "Unsupported `response_format.type` '{other}'. Expected 'text', 'json_object', or 'json_schema'."
                    ))
                }
            }
        }
    }

    Ok(cfg)
}

/// Encodes Qwen4's official `# Tools` + `<tools>...</tools>` system block and optional
/// `tool_choice` / `response_format` guidance using native `TOK_TOOL_CALL_OPEN/CLOSE` tokens.
pub(crate) fn append_qwen4_tools_and_format_tokens(
    tokenizer: &Qwen4Tokenizer,
    cfg: &OpenAiToolsConfig,
    ids: &mut Vec<u32>,
) {
    if cfg.tools_active() {
        ids.extend(tokenizer.encode_ordinary(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        ));
        for tool in &cfg.tools {
            ids.extend(tokenizer.encode_ordinary(&tool.rendered_json));
            ids.extend(tokenizer.encode_ordinary("\n"));
        }
        ids.extend(tokenizer.encode_ordinary(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        ));
        ids.push(TOK_TOOL_CALL_OPEN);
        ids.extend(tokenizer.encode_ordinary(
            "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        ));
        ids.push(TOK_TOOL_CALL_CLOSE);

        match &cfg.tool_choice {
            ToolChoice::Required => {
                ids.extend(tokenizer.encode_ordinary(
                    "\n\nYou MUST call at least one of the provided functions in your next response using the <function=...> tool call format above.",
                ));
            }
            ToolChoice::Function(ref forced) => {
                ids.extend(tokenizer.encode_ordinary(&format!(
                    "\n\nYou MUST call the function `{forced}` in your next response using the <function={forced}> tool call format above."
                )));
            }
            ToolChoice::Auto | ToolChoice::None => {}
        }
    }

    match &cfg.response_format {
        ResponseFormat::Text => {}
        ResponseFormat::JsonObject => {
            ids.extend(tokenizer.encode_ordinary(
                "\n\nRespond ONLY with a single valid RFC 8259 JSON object. Do not wrap the JSON in markdown code fences or include any commentary outside the JSON object.",
            ));
        }
        ResponseFormat::JsonSchema { name, schema_json } => {
            ids.extend(tokenizer.encode_ordinary(&format!(
                "\n\nRespond ONLY with a single valid RFC 8259 JSON value conforming strictly to the `{name}` JSON Schema below (no markdown fences or extra text):\n{schema_json}"
            )));
        }
    }
}

/// Encodes historical `assistant.tool_calls[]` into Qwen4's official `<tool_call><function=...>` token sequence.
pub(crate) fn append_assistant_tool_calls_tokens(
    tokenizer: &Qwen4Tokenizer,
    tool_calls: &[JsonVal],
    ids: &mut Vec<u32>,
) {
    for tc in tool_calls {
        let func = tc.get("function").unwrap_or(tc);
        let name = func.get_str("name").unwrap_or("").trim();
        if name.is_empty() {
            continue;
        }
        ids.push(TOK_TOOL_CALL_OPEN);
        ids.extend(tokenizer.encode_ordinary(&format!("\n<function={name}>\n")));

        let parsed_args: Option<JsonVal> = match func.get("arguments") {
            Some(JsonVal::Obj(_)) => func.get("arguments").cloned(),
            Some(JsonVal::Str(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    parse_json(trimmed).ok()
                }
            }
            _ => None,
        };

        if let Some(JsonVal::Obj(entries)) = parsed_args {
            for (arg_name, arg_val) in entries {
                ids.extend(tokenizer.encode_ordinary(&format!("<parameter={arg_name}>\n")));
                let val_text = match arg_val {
                    JsonVal::Str(s) => s,
                    other => other.to_json(),
                };
                ids.extend(tokenizer.encode_ordinary(&val_text));
                ids.extend(tokenizer.encode_ordinary("\n</parameter>\n"));
            }
        }
        ids.extend(tokenizer.encode_ordinary("</function>\n"));
        ids.push(TOK_TOOL_CALL_CLOSE);
    }
}

/// Reorders consecutive text-only `role: "tool"` runs to match the preceding `assistant.tool_calls[].id`
/// order whenever every `tool_call_id` resolves (mirrors Qwen4's official chat template).
pub(crate) fn reorder_tool_messages<'a>(messages: &'a [JsonVal]) -> Vec<&'a JsonVal> {
    fn flush_pending<'a>(
        out: &mut Vec<&'a JsonVal>,
        pending: &mut Vec<(usize, &'a JsonVal)>,
        unresolved: &mut bool,
    ) {
        if !pending.is_empty() {
            if !*unresolved {
                pending.sort_by_key(|(pos, _)| *pos);
            }
            for (_, m) in pending.drain(..) {
                out.push(m);
            }
            *unresolved = false;
        }
    }

    let mut out: Vec<&'a JsonVal> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(usize, &'a JsonVal)> = Vec::new();
    let mut unresolved = false;

    for msg in messages {
        let role = msg.get_str("role").unwrap_or("user").trim();
        if !role.eq_ignore_ascii_case("tool") {
            flush_pending(&mut out, &mut pending, &mut unresolved);
            if role.eq_ignore_ascii_case("assistant") {
                call_ids.clear();
                if let Some(tcs) = msg.get_arr("tool_calls") {
                    for tc in tcs {
                        if let Some(id) = tc.get_str("id") {
                            call_ids.push(id.to_string());
                        }
                    }
                }
            }
            out.push(msg);
        } else {
            let cid = msg.get_str("tool_call_id");
            let pos = cid.and_then(|c| call_ids.iter().position(|id| id == c));
            match pos {
                Some(idx) => pending.push((idx, msg)),
                None => {
                    unresolved = true;
                    pending.push((pending.len(), msg));
                }
            }
        }
    }
    flush_pending(&mut out, &mut pending, &mut unresolved);
    out
}

/// Strips optional markdown ```json ... ``` fences or spurious trailing tokens after a complete
/// root JSON value when `response_format` explicitly requires strict RFC 8259 JSON output.
pub(crate) fn strip_markdown_json_fence(raw: &str) -> String {
    let mut candidate = raw.trim();
    if let Some(rest) = candidate.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let lang = rest[..nl].trim();
            if lang.is_empty() || lang.eq_ignore_ascii_case("json") {
                let body = &rest[nl + 1..];
                if let Some(inner) = body.strip_suffix("```") {
                    candidate = inner.trim();
                }
            }
        }
    }
    if parse_json_exact(candidate).is_ok() {
        return candidate.to_string();
    }
    if candidate.starts_with('{') || candidate.starts_with('[') {
        if let Ok(val) = parse_json(candidate) {
            return val.to_json();
        }
    }
    raw.to_string()
}

fn coerce_param_value(raw: &str, declared_type: Option<&str>) -> JsonVal {
    // Trim a single leading/trailing newline produced by `<parameter=k>\n...\n</parameter>`
    // while preserving internal formatting (e.g. multiline code blocks in `content`/`replacement`).
    let stripped = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    let stripped = stripped
        .strip_suffix("\r\n")
        .or_else(|| stripped.strip_suffix('\n'))
        .unwrap_or(stripped);

    match declared_type {
        Some("string") => JsonVal::Str(stripped.to_string()),
        Some("boolean") => {
            let t = stripped.trim();
            if t.eq_ignore_ascii_case("true") {
                JsonVal::Bool(true)
            } else if t.eq_ignore_ascii_case("false") {
                JsonVal::Bool(false)
            } else {
                parse_json(t).unwrap_or_else(|_| JsonVal::Str(stripped.to_string()))
            }
        }
        Some("integer") | Some("number") | Some("array") | Some("object") => {
            let t = stripped.trim();
            parse_json(t).unwrap_or_else(|_| JsonVal::Str(stripped.to_string()))
        }
        _ => {
            let t = stripped.trim();
            if t == "true" || t == "false" || t == "null" {
                parse_json(t).unwrap_or_else(|_| JsonVal::Str(stripped.to_string()))
            } else if (t.starts_with('{') && t.ends_with('}'))
                || (t.starts_with('[') && t.ends_with(']'))
            {
                parse_json(t).unwrap_or_else(|_| JsonVal::Str(stripped.to_string()))
            } else if !t.is_empty()
                && !t.starts_with('0')
                && t.bytes()
                    .all(|b| b.is_ascii_digit() || b == b'-' || b == b'.')
            {
                parse_json(t).unwrap_or_else(|_| JsonVal::Str(stripped.to_string()))
            } else {
                JsonVal::Str(stripped.to_string())
            }
        }
    }
}

/// Parses the inner payload of a `<tool_call> ... </tool_call>` block.
/// Supports BOTH Qwen4 native XML (`<function=name><parameter=k>v</parameter></function>`)
/// AND JSON fallback (`{"name":"...","arguments":{...}}`).
pub(crate) fn parse_tool_call_inner(
    inner: &str,
    cfg: &OpenAiToolsConfig,
    id: String,
    index: usize,
) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1) Official Qwen4 XML format: `<function=name> ... <parameter=k>v</parameter> ... </function>`
    if let Some(fn_start) = trimmed.find("<function=") {
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let fn_end_gt = after_eq.find('>')?;
        let name = after_eq[..fn_end_gt].trim();
        if name.is_empty() {
            return None;
        }
        let body_start = &after_eq[fn_end_gt + 1..];
        let body = match body_start.rfind("</function>") {
            Some(end_idx) => &body_start[..end_idx],
            None => body_start,
        };

        let mut args_entries: Vec<(String, JsonVal)> = Vec::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_peq = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_peq.find('>') else {
                break;
            };
            let pname = after_peq[..p_gt].trim().to_string();
            let val_rest = &after_peq[p_gt + 1..];
            let (raw_val, next_cursor) = match val_rest.find("</parameter>") {
                Some(close_pos) => (
                    &val_rest[..close_pos],
                    &val_rest[close_pos + "</parameter>".len()..],
                ),
                None => (val_rest, ""),
            };
            if !pname.is_empty() {
                let declared_ty = cfg.param_type(name, &pname);
                let coerced = coerce_param_value(raw_val, declared_ty);
                args_entries.push((pname, coerced));
            }
            cursor = next_cursor;
        }

        let args_json = JsonVal::Obj(args_entries).to_json();
        return Some(ParsedToolCall {
            id,
            index,
            name: name.to_string(),
            arguments_json: args_json,
        });
    }

    // 2) JSON fallback format: `{"name": "fn", "arguments": {...}}`
    if trimmed.starts_with('{') {
        if let Ok(obj) = parse_json(trimmed) {
            let func = obj.get("function").unwrap_or(&obj);
            if let Some(name) = func
                .get_str("name")
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let args_json = match func.get("arguments") {
                    Some(JsonVal::Str(s)) => {
                        let s_trim = s.trim();
                        if parse_json(s_trim).is_ok() {
                            s_trim.to_string()
                        } else {
                            "{}".to_string()
                        }
                    }
                    Some(v @ JsonVal::Obj(_)) => v.to_json(),
                    _ => "{}".to_string(),
                };
                return Some(ParsedToolCall {
                    id,
                    index,
                    name: name.to_string(),
                    arguments_json: args_json,
                });
            }
        }
    }

    None
}

/// Incremental streaming parser that separates plain assistant `content` from `<tool_call>...</tool_call>` blocks.
pub(crate) struct OpenAiToolCallStreamParser {
    enabled: bool,
    cfg: OpenAiToolsConfig,
    call_id_prefix: String,
    in_tool_call: bool,
    buf: String,
    next_index: usize,
    pub(crate) parsed_calls: Vec<ParsedToolCall>,
}

impl OpenAiToolCallStreamParser {
    pub(crate) fn new(enabled: bool, cfg: OpenAiToolsConfig, call_id_prefix: String) -> Self {
        Self {
            enabled,
            cfg,
            call_id_prefix,
            in_tool_call: false,
            buf: String::new(),
            next_index: 0,
            parsed_calls: Vec::new(),
        }
    }

    /// Feeds newly decoded content text (already stripped of `<think>...</think>`).
    /// Returns `(plain_content_delta, newly_completed_tool_calls)`.
    pub(crate) fn push(&mut self, piece: &str) -> (String, Vec<ParsedToolCall>) {
        if !self.enabled || piece.is_empty() {
            return (piece.to_string(), Vec::new());
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    /// Flushes any trailing buffered text or partial tool call at end-of-generation.
    pub(crate) fn finalize(&mut self) -> (String, Vec<ParsedToolCall>) {
        if !self.enabled {
            return (std::mem::take(&mut self.buf), Vec::new());
        }
        self.drain(true)
    }

    fn suffix_prefix_hold(text: &str, tag: &str) -> usize {
        for len in (1..tag.len()).rev() {
            if text.ends_with(&tag[..len]) {
                return len;
            }
        }
        0
    }

    fn drain(&mut self, flush_all: bool) -> (String, Vec<ParsedToolCall>) {
        let mut content_out = String::new();
        let mut calls_out = Vec::new();

        loop {
            if !self.in_tool_call {
                if let Some(open_pos) = self.buf.find(TAG_TOOL_OPEN) {
                    let before = &self.buf[..open_pos];
                    content_out.push_str(before);
                    self.buf.drain(..open_pos + TAG_TOOL_OPEN.len());
                    self.in_tool_call = true;
                    continue;
                }
                if flush_all {
                    content_out.push_str(&self.buf);
                    self.buf.clear();
                } else {
                    let hold = Self::suffix_prefix_hold(&self.buf, TAG_TOOL_OPEN);
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 {
                        content_out.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                }
                break;
            } else {
                if let Some(close_pos) = self.buf.find(TAG_TOOL_CLOSE) {
                    let inner = self.buf[..close_pos].to_string();
                    self.buf.drain(..close_pos + TAG_TOOL_CLOSE.len());
                    self.in_tool_call = false;
                    let idx = self.next_index;
                    let id = format!("call_{}_{}", self.call_id_prefix, idx);
                    if let Some(parsed) = parse_tool_call_inner(&inner, &self.cfg, id, idx) {
                        self.next_index += 1;
                        self.parsed_calls.push(parsed.clone());
                        calls_out.push(parsed);
                    } else {
                        // Malformed block: preserve text transparently rather than silently dropping.
                        content_out.push_str(TAG_TOOL_OPEN);
                        content_out.push_str(&inner);
                        content_out.push_str(TAG_TOOL_CLOSE);
                    }
                    // Swallow whitespace directly separating back-to-back `<tool_call>` blocks.
                    let trimmed_ws = self.buf.trim_start_matches(['\n', '\r', ' ']).len();
                    let ws_len = self.buf.len() - trimmed_ws;
                    if ws_len > 0 && self.buf[ws_len..].starts_with(TAG_TOOL_OPEN) {
                        self.buf.drain(..ws_len);
                    }
                    continue;
                }
                if flush_all {
                    // Best-effort salvage if generation hit `max_tokens` right before `</tool_call>`.
                    let inner = std::mem::take(&mut self.buf);
                    self.in_tool_call = false;
                    let idx = self.next_index;
                    let id = format!("call_{}_{}", self.call_id_prefix, idx);
                    if inner.contains("</function>") {
                        if let Some(parsed) = parse_tool_call_inner(&inner, &self.cfg, id, idx) {
                            self.next_index += 1;
                            self.parsed_calls.push(parsed.clone());
                            calls_out.push(parsed);
                            break;
                        }
                    }
                    content_out.push_str(TAG_TOOL_OPEN);
                    content_out.push_str(&inner);
                }
                break;
            }
        }

        (content_out, calls_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools_cfg() -> OpenAiToolsConfig {
        let req = parse_json(
            r#"{
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file slice",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "start_line": {"type": "integer"},
                                    "include_meta": {"type": "boolean"}
                                },
                                "required": ["path"]
                            }
                        }
                    }
                ],
                "tool_choice": "auto",
                "response_format": {"type": "text"}
            }"#,
        )
        .unwrap();
        parse_openai_tools_config(&req).unwrap()
    }

    #[test]
    fn parses_qwen4_xml_tool_call_with_schema_coercion() {
        let cfg = sample_tools_cfg();
        let inner = "\n<function=read_file>\n<parameter=path>\nsrc/ui_server.rs\n</parameter>\n<parameter=start_line>\n42\n</parameter>\n<parameter=include_meta>\nFalse\n</parameter>\n</function>\n";
        let tc = parse_tool_call_inner(inner, &cfg, "call_test_0".to_string(), 0).unwrap();
        assert_eq!(tc.name, "read_file");
        let args = parse_json(&tc.arguments_json).unwrap();
        assert_eq!(args.get_str("path"), Some("src/ui_server.rs"));
        assert_eq!(args.get_usize("start_line"), Some(42));
        assert_eq!(args.get_bool("include_meta"), Some(false));
    }

    #[test]
    fn parses_json_fallback_tool_call() {
        let cfg = sample_tools_cfg();
        let inner =
            r#"{"name": "read_file", "arguments": {"path": "Cargo.toml", "start_line": 1}}"#;
        let tc = parse_tool_call_inner(inner, &cfg, "call_fb_0".to_string(), 0).unwrap();
        assert_eq!(tc.name, "read_file");
        let args = parse_json(&tc.arguments_json).unwrap();
        assert_eq!(args.get_str("path"), Some("Cargo.toml"));
        assert_eq!(args.get_usize("start_line"), Some(1));
    }

    #[test]
    fn streaming_parser_handles_byte_by_byte_splits_and_multiple_calls() {
        let cfg = sample_tools_cfg();
        let mut p = OpenAiToolCallStreamParser::new(true, cfg, "s1".to_string());
        let raw = "Checking file.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=start_line>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let s = ch.to_string();
            let (c, tcs) = p.push(&s);
            content.push_str(&c);
            calls.extend(tcs);
        }
        let (fc, ftcs) = p.finalize();
        content.push_str(&fc);
        calls.extend(ftcs);

        assert_eq!(content.trim(), "Checking file.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].id, "call_s1_0");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].id, "call_s1_1");
        let a1 = parse_json(&calls[1].arguments_json).unwrap();
        assert_eq!(a1.get_str("path"), Some("Cargo.toml"));
    }

    #[test]
    fn reorders_tool_messages_by_assistant_call_ids() {
        let req = parse_json(
            r#"{
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                    ]},
                    {"role": "tool", "tool_call_id": "c2", "content": "second"},
                    {"role": "tool", "tool_call_id": "c1", "content": "first"}
                ]
            }"#,
        )
        .unwrap();
        let msgs = req.get_arr("messages").unwrap();
        let ordered = reorder_tool_messages(msgs);
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered[2].get_str("tool_call_id"), Some("c1"));
        assert_eq!(ordered[3].get_str("tool_call_id"), Some("c2"));
    }

    #[test]
    fn strips_markdown_json_fence_when_valid_json() {
        let fenced = "```json\n{\"ok\":true,\"count\":3}\n```";
        assert_eq!(
            strip_markdown_json_fence(fenced),
            "{\"ok\":true,\"count\":3}"
        );
        let trailing = "{\"ok\":true}\n}";
        assert_eq!(strip_markdown_json_fence(trailing), "{\"ok\":true}");
        let plain = "{\"ok\":true}";
        assert_eq!(strip_markdown_json_fence(plain), plain);
    }
}
