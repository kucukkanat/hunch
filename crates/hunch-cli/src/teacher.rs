//! LLM teachers over OpenAI- or Anthropic-compatible HTTP APIs.
//! Localhost-only unless `allow_network` is set (Hunch is offline by default).

use hunch_core::schema::{aggregate_samples, questions_to_schema};
use serde_json::{json, Map, Value};

pub const PROMPT_PREFIX: &str = "Answer every question about the state below. Use only the information in the state.\n\nSTATE:\n";

pub struct Teacher {
    kind: String,
    url: String,
    model: String,
    api_key: Option<String>,
}

fn is_local(url: &str) -> bool {
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split(['/', ':'])
        .next()
        .unwrap_or("");
    matches!(host, "localhost" | "127.0.0.1" | "[" | "0.0.0.0") || url.contains("://[::1]")
}

impl Teacher {
    pub fn new(
        kind: &str,
        base_url: &str,
        model: &str,
        api_key: Option<String>,
        allow_network: bool,
    ) -> Result<Self, String> {
        if !is_local(base_url) && !allow_network {
            return Err(format!("[NETWORK_DISABLED] {base_url} is not localhost; pass --allow-network to use a remote teacher"));
        }
        let base = base_url.trim_end_matches('/');
        let url = match kind {
            "openai" => format!("{base}/chat/completions"),
            "anthropic" => {
                if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
            k => return Err(format!("unknown teacher `{k}` (openai | anthropic)")),
        };
        Ok(Self {
            kind: kind.to_string(),
            url,
            model: model.to_string(),
            api_key,
        })
    }

    fn state_text(state: &Value) -> String {
        match state {
            Value::String(s) => s.clone(),
            v => serde_json::to_string_pretty(v).unwrap_or_default(),
        }
    }

    fn once(
        &self,
        schema: &Value,
        state: &Value,
        temperature: f32,
    ) -> Result<Map<String, Value>, String> {
        let user = format!("{PROMPT_PREFIX}{}", Self::state_text(state));
        let system = "You label data for a classifier. Answer strictly in the requested structure.";
        self.structured(system, &user, schema, temperature)
    }

    /// One structured completion: a JSON object matching `schema`.
    fn structured(&self, system: &str, user: &str, schema: &Value, temperature: f32) -> Result<Map<String, Value>, String> {
        let body = if self.kind == "openai" {
            json!({
                "model": self.model,
                "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "hunch_task", "strict": true, "schema": schema}}
            })
        } else {
            json!({
                "model": self.model,
                "max_tokens": 2048,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "tools": [{"name": "answer", "description": "Submit the answers", "input_schema": schema}],
                "tool_choice": {"type": "tool", "name": "answer"}
            })
        };
        let mut req = ureq::post(&self.url).header("content-type", "application/json");
        if let Some(k) = &self.api_key {
            req = if self.kind == "openai" {
                req.header("authorization", &format!("Bearer {k}"))
            } else {
                req.header("x-api-key", k)
            };
        }
        if self.kind == "anthropic" {
            req = req.header("anthropic-version", "2023-06-01");
        }
        let mut res = req
            .send_json(&body)
            .map_err(|e| format!("teacher request failed: {e}"))?;
        let v: Value = res
            .body_mut()
            .read_json()
            .map_err(|e| format!("teacher response: {e}"))?;
        let answer = if self.kind == "openai" {
            let content = v
                .pointer("/choices/0/message/content")
                .and_then(|c| c.as_str())
                .ok_or("no message content")?;
            serde_json::from_str::<Value>(content)
                .map_err(|e| format!("teacher returned invalid JSON: {e}"))?
        } else {
            v.get("content")
                .and_then(|c| c.as_array())
                .and_then(|c| c.iter().find(|b| b["type"] == "tool_use"))
                .map(|b| b["input"].clone())
                .ok_or("no tool_use block")?
        };
        answer
            .as_object()
            .cloned()
            .ok_or_else(|| "answer is not an object".into())
    }

    /// Label one state. With `samples > 1` answers are sampled at temperature 1 and
    /// aggregated into soft labels.
    pub fn label(
        &self,
        questions: &Map<String, Value>,
        state: &Value,
        samples: usize,
    ) -> Result<Map<String, Value>, String> {
        let schema = questions_to_schema(questions).map_err(|e| e.to_string())?;
        let n = samples.max(1);
        let temp = if n > 1 { 1.0 } else { 0.0 };
        let mut outs = Vec::new();
        for _ in 0..n {
            outs.push(self.once(&schema, state, temp)?);
        }
        aggregate_samples(questions, &outs).map_err(|e| e.to_string())
    }

    /// Invent `count` diverse, realistic inputs for a task (no labels).
    pub fn invent(&self, questions: &Map<String, Value>, description: &str, count: usize, seen: &[String]) -> Result<Vec<String>, String> {
        let qs = serde_json::to_string_pretty(questions).unwrap_or_default();
        let avoid = if seen.is_empty() {
            String::new()
        } else {
            format!("\n\nDo not repeat these earlier examples:\n{}", seen.iter().rev().take(20).map(|s| format!("- {}", s.chars().take(120).collect::<String>())).collect::<Vec<_>>().join("\n"))
        };
        let user = format!(
            "Task: {description}\n\nA small model will answer these questions about each input:\n{qs}\n\nWrite {count} realistic, varied inputs this model will see in production. Cover every option of every question, including hard and ambiguous cases, different lengths, tones and phrasings. Inputs only, no answers.{avoid}"
        );
        let schema = json!({"type": "object", "properties": {"inputs": {"type": "array", "items": {"type": "string"}}}, "required": ["inputs"], "additionalProperties": false});
        let out = self.structured("You write realistic, diverse example inputs for training a classifier.", &user, &schema, 1.0)?;
        Ok(out.get("inputs").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default())
    }
}
