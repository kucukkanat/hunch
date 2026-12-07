//! Needle 3's prompt template and tool-schema canonicalisation.
//!
//! Mirrors Cactus's `render_example` and its engine's `render`, so prompts match the ones the
//! model was trained on byte for byte (tested against goldens in `tests/prompt.rs`):
//!
//! ```text
//! <|im_start|>system\n{system}<|im_end|>\n        (only with a system text)
//! <|im_start|>user\n<tools>{tools}</tools>        (only with tools)
//! \n{query}<|im_end|>\n<|im_start|>assistant\n
//! ```
//!
//! The answer is `<think>\n{reasoning}\n</think>\n` (optional), then
//! `<tool_call>{calls}</tool_call><|im_end|>`, then EOS.

use crate::tokenizer::{Tokenizer, BOS_ID, EOS_ID};
use serde_json::{json, Map, Value};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOLS_START: &str = "<tools>";
pub const TOOLS_END: &str = "</tools>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";

/// Canonical tool list, as the engine renders it: `{name, description, parameters: {type:
/// "object", properties, required}}` per tool, OpenAI `{"type": "function", "function": ..}`
/// wrappers unwrapped, and JSON-schema constraints rewritten into description sentences.
pub fn canonical_tools(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            let t = t.get("function").filter(|_| t.get("type") == Some(&json!("function"))).unwrap_or(t);
            let params = t.get("parameters").cloned().unwrap_or(json!({}));
            let mut p = Map::new();
            p.insert("type".into(), json!("object"));
            p.insert("properties".into(), canonical_properties(&params));
            p.insert("required".into(), params.get("required").cloned().unwrap_or(json!([])));
            let mut o = Map::new();
            o.insert("name".into(), t.get("name").cloned().unwrap_or(json!("")));
            o.insert("description".into(), t.get("description").cloned().unwrap_or(json!("")));
            o.insert("parameters".into(), Value::Object(p));
            Value::Object(o)
        })
        .collect()
}

/// Properties of a parameters object. Also accepts the short form `{"city": "string"}`, which
/// the engine drops; we expand it to `{"city": {"type": "string"}}`.
fn canonical_properties(params: &Value) -> Value {
    let Some(obj) = params.as_object() else { return json!({}) };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        return Value::Object(props.iter().map(|(k, v)| (k.clone(), canonical_property(v))).collect());
    }
    let short = obj.iter().all(|(k, v)| v.is_string() && k != "type");
    if short && !obj.is_empty() {
        return Value::Object(obj.iter().map(|(k, v)| (k.clone(), json!({ "type": v }))).collect());
    }
    json!({})
}

fn canonical_property(v: &Value) -> Value {
    let get = |k: &str| v.get(k);
    let ty = schema_type(v);
    let mut notes: Vec<String> = Vec::new();

    let num = |k: &str| get(k).filter(|x| x.is_number()).map(fmt_num);
    match (num("minimum"), num("maximum")) {
        (Some(a), Some(b)) => notes.push(format!("Must be between {a} and {b}.")),
        (Some(a), None) => notes.push(format!("Must be at least {a}.")),
        (None, Some(b)) => notes.push(format!("Must be at most {b}.")),
        _ => {}
    }
    match (num("exclusiveMinimum"), num("exclusiveMaximum")) {
        (Some(a), Some(b)) => notes.push(format!("Must be greater than {a} and less than {b}.")),
        (Some(a), None) => notes.push(format!("Must be greater than {a}.")),
        (None, Some(b)) => notes.push(format!("Must be less than {b}.")),
        _ => {}
    }
    if let Some(m) = num("multipleOf") {
        notes.push(format!("Must be a multiple of {m}."));
    }
    let format = get("format").and_then(Value::as_str).and_then(format_note);
    if let Some(f) = format {
        notes.push(f.to_string());
    } else {
        match (num("minLength"), num("maxLength")) {
            (Some(a), Some(b)) => notes.push(format!("Between {a} and {b} characters.")),
            (Some(a), None) => notes.push(format!("At least {a} characters.")),
            (None, Some(b)) => notes.push(format!("At most {b} characters.")),
            _ => {}
        }
    }
    match (num("minItems"), num("maxItems")) {
        (Some(a), Some(b)) => notes.push(format!("Between {a} and {b} items.")),
        (Some(a), None) => notes.push(format!("At least {a} items.")),
        (None, Some(b)) => notes.push(format!("At most {b} items.")),
        _ => {}
    }

    let mut desc = get("description").and_then(Value::as_str).unwrap_or("").to_string();
    if !notes.is_empty() {
        if !desc.is_empty() && !desc.ends_with(['.', '?', '!']) {
            desc.push('.');
        }
        if !desc.is_empty() {
            desc.push(' ');
        }
        desc.push_str(&notes.join(" "));
    }

    let mut o = Map::new();
    o.insert("type".into(), json!(ty));
    if !desc.is_empty() {
        o.insert("description".into(), json!(desc));
    }
    if let Some(e) = get("enum") {
        o.insert("enum".into(), e.clone());
    } else if let Some(c) = get("const") {
        o.insert("enum".into(), json!([c]));
    }
    if let Some(d) = get("default") {
        o.insert("default".into(), d.clone());
    }
    if let Some(items) = get("items") {
        o.insert("items".into(), canonical_property(items));
    }
    if ty == "dict" {
        if let Some(props) = get("properties").and_then(Value::as_object) {
            o.insert(
                "properties".into(),
                Value::Object(props.iter().map(|(k, v)| (k.clone(), canonical_property(v))).collect()),
            );
            o.insert("required".into(), get("required").cloned().unwrap_or(json!([])));
        }
    }
    Value::Object(o)
}

/// The property's type name as the engine writes it (`object` becomes `dict`).
fn schema_type(v: &Value) -> String {
    let t = match v.get("type") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).find(|s| *s != "null").unwrap_or("string").to_string(),
        _ => v
            .get("anyOf")
            .or_else(|| v.get("oneOf"))
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .map(schema_type)
            .unwrap_or_else(|| if v.get("properties").is_some() { "object".into() } else { "string".into() }),
    };
    if t == "object" { "dict".into() } else { t }
}

fn format_note(f: &str) -> Option<&'static str> {
    Some(match f {
        "date" => "Date in YYYY-MM-DD format.",
        "date-time" => "Date and time in ISO 8601 format (YYYY-MM-DDTHH:MM:SS).",
        "time" => "Time in HH:MM format (24-hour).",
        "email" => "Email address.",
        _ => return None,
    })
}

fn fmt_num(v: &Value) -> String {
    match v.as_f64() {
        Some(f) if f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", f as i64),
        Some(f) => format!("{f}"),
        None => v.to_string(),
    }
}

/// Compact JSON with keys in insertion order (serde_json `preserve_order`).
pub fn compact(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_default()
}

/// The two prompt pieces `(head, turn)`. They are tokenized separately, as in training.
pub fn render_prompt(system: Option<&str>, tools: &[Value], query: &str) -> (String, String) {
    let system = system.map(str::trim).unwrap_or("");
    let mut head = String::new();
    if !system.is_empty() {
        head.push_str(&format!("{IM_START}system\n{system}{IM_END}\n"));
    }
    head.push_str(IM_START);
    head.push_str("user");
    if !tools.is_empty() {
        head.push_str(&format!("\n{TOOLS_START}{}{TOOLS_END}", compact(&Value::Array(canonical_tools(tools)))));
    }
    let turn = format!("\n{query}{IM_END}\n{IM_START}assistant\n");
    (head, turn)
}

/// Prompt token ids: BOS, then each piece encoded on its own.
pub fn encode_prompt(tok: &Tokenizer, system: Option<&str>, tools: &[Value], query: &str) -> Vec<u32> {
    let (head, turn) = render_prompt(system, tools, query);
    let mut ids = vec![BOS_ID];
    ids.extend(tok.encode(&head));
    ids.extend(tok.encode(&turn));
    ids
}

/// The answer text the model is trained to produce.
pub fn render_target(calls: &Value, reasoning: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(r) = reasoning.map(str::trim).filter(|r| !r.is_empty()) {
        s.push_str(&format!("{THINK_START}\n{r}\n{THINK_END}\n"));
    }
    s.push_str(&format!("{TOOL_CALL_START}{}{TOOL_CALL_END}{IM_END}", compact(calls)));
    s
}

/// Answer token ids, ending with EOS.
pub fn encode_target(tok: &Tokenizer, calls: &Value, reasoning: Option<&str>) -> Vec<u32> {
    let mut ids = tok.encode(&render_target(calls, reasoning));
    ids.push(EOS_ID);
    ids
}
