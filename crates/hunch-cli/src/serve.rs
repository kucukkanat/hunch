//! `hunch serve`: localhost-only HTTP server.
//!
//! * `POST /v1/decisions` (also `/api/alpha/decisions`): Jev-compatible typed questions
//! * `POST /v1/tools`: Hunch tool calling (`{query, tools, system?, think?}`)
//! * `POST /v1/embeddings`: OpenAI-compatible embeddings
//! * `POST /v1/chat/completions`: OpenAI-compatible; `tools` become constrained tool calls,
//!   `response_format.json_schema` becomes a single required call shaped by the schema
//! * `POST /v1/messages`: Anthropic-compatible tool use

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hunch_core::{DecisionRequest, HunchError, Model, ToolRequest, ToolResponse};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

type Shared = Arc<Mutex<Model>>;

fn err(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"code": code, "message": msg.into(), "type": code}}))).into_response()
}

fn hunch_err(e: HunchError) -> Response {
    let status = match e {
        HunchError::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::BAD_REQUEST,
    };
    err(status, e.code(), e.to_string())
}

async fn blocking<T: Send + 'static>(m: Shared, f: impl FnOnce(&Model) -> hunch_core::Result<T> + Send + 'static) -> Result<T, Response> {
    tokio::task::spawn_blocking(move || f(&m.lock().unwrap()))
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string()))?
        .map_err(hunch_err)
}

async fn decisions(State(m): State<Shared>, body: Json<Value>) -> Response {
    let req: DecisionRequest = match serde_json::from_value(body.0) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", e.to_string()),
    };
    match blocking(m, move |m| m.decide(&req)).await {
        Ok(r) => Json(r).into_response(),
        Err(e) => e,
    }
}

async fn tools(State(m): State<Shared>, body: Json<Value>) -> Response {
    let req: ToolRequest = match serde_json::from_value(body.0) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", e.to_string()),
    };
    match blocking(m, move |m| m.call_tools(&req)).await {
        Ok(r) => Json(r).into_response(),
        Err(e) => e,
    }
}

async fn embeddings(State(m): State<Shared>, Json(body): Json<Value>) -> Response {
    let texts: Vec<String> = match &body["input"] {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", "`input` must be a string or an array of strings"),
    };
    let n: usize = texts.iter().map(|t| t.len()).sum();
    match blocking(m, move |m| m.embed_texts(&texts)).await {
        Ok(vs) => Json(json!({
            "object": "list",
            "data": vs.iter().enumerate().map(|(i, v)| json!({"object": "embedding", "index": i, "embedding": v})).collect::<Vec<_>>(),
            "model": body["model"],
            "usage": {"prompt_tokens": n / 4, "total_tokens": n / 4},
        }))
        .into_response(),
        Err(e) => e,
    }
}

/// System text and the user's text from chat messages (string or content-part arrays).
fn chat_text(messages: &Value, system: Option<&Value>) -> (Option<String>, String) {
    let text_of = |c: &Value| match c {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    };
    let mut sys: Vec<String> = system.map(text_of).into_iter().filter(|s| !s.is_empty()).collect();
    let mut user = Vec::new();
    for msg in messages.as_array().cloned().unwrap_or_default() {
        match msg["role"].as_str() {
            Some("system") | Some("developer") => sys.push(text_of(&msg["content"])),
            Some("user") => user.push(text_of(&msg["content"])),
            _ => {}
        }
    }
    ((!sys.is_empty()).then(|| sys.join("\n")), user.join("\n"))
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

async fn chat_completions(State(m): State<Shared>, Json(body): Json<Value>) -> Response {
    let (system, query) = chat_text(&body["messages"], None);
    let schema = body.pointer("/response_format/json_schema/schema").cloned();
    let (tools, require_call, forced) = if let Some(schema) = &schema {
        let name = body.pointer("/response_format/json_schema/name").and_then(Value::as_str).unwrap_or("respond");
        (vec![json!({"name": name, "description": "Respond with the requested fields.", "parameters": schema})], true, Some(name.to_string()))
    } else {
        let tools: Vec<Value> = body["tools"].as_array().cloned().unwrap_or_default().into_iter().map(|t| t.get("function").cloned().unwrap_or(t)).collect();
        if tools.is_empty() {
            return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", "Hunch answers with tool calls: send `tools`, or `response_format` with a json_schema");
        }
        let forced = body.pointer("/tool_choice/function/name").and_then(Value::as_str).map(String::from);
        let required = forced.is_some() || body["tool_choice"] == "required";
        (tools, required, forced)
    };
    let tools: Vec<Value> = match &forced {
        Some(f) => tools.into_iter().filter(|t| t["name"] == f.as_str()).collect(),
        None => tools,
    };
    let req = ToolRequest { query, tools, system, think: None, max_calls: None, require_call };
    let res: ToolResponse = match blocking(m, move |m| m.call_tools(&req)).await {
        Ok(r) => r,
        Err(e) => return e,
    };
    let calls = res.calls.as_array().cloned().unwrap_or_default();
    let message = if schema.is_some() {
        json!({"role": "assistant", "content": serde_json::to_string(&calls.first().map(|c| c["arguments"].clone()).unwrap_or(json!({}))).unwrap()})
    } else if calls.is_empty() {
        json!({"role": "assistant", "content": res.reasoning.clone().unwrap_or_default()})
    } else {
        json!({"role": "assistant", "content": null, "tool_calls": calls.iter().enumerate().map(|(i, c)| json!({
            "id": format!("call_{}_{i}", res.id), "type": "function",
            "function": {"name": c["name"], "arguments": serde_json::to_string(&c["arguments"]).unwrap()}
        })).collect::<Vec<_>>()})
    };
    let finish = if message.get("tool_calls").is_some() { "tool_calls" } else { "stop" };
    Json(json!({
        "id": format!("chatcmpl-{}", res.id),
        "object": "chat.completion",
        "created": now(),
        "model": body["model"].as_str().unwrap_or(&res.model),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": res.usage.input_tokens, "completion_tokens": res.usage.output_tokens, "total_tokens": res.usage.input_tokens + res.usage.output_tokens},
        "hunch": {"confidence": res.confidence, "choices": res.choices, "reasoning": res.reasoning},
    }))
    .into_response()
}

async fn messages(State(m): State<Shared>, Json(body): Json<Value>) -> Response {
    let (system, query) = chat_text(&body["messages"], body.get("system"));
    let mut tools: Vec<Value> = body["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|t| json!({"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}))
        .collect();
    if tools.is_empty() {
        return err(StatusCode::BAD_REQUEST, "invalid_request_error", "Hunch answers with tool use: send `tools` with input_schema");
    }
    let forced = body.pointer("/tool_choice/name").and_then(Value::as_str).map(String::from);
    if let Some(f) = &forced {
        tools.retain(|t| t["name"] == f.as_str());
    }
    let require_call = forced.is_some() || body.pointer("/tool_choice/type") == Some(&json!("any"));
    let req = ToolRequest { query, tools, system, think: None, max_calls: None, require_call };
    let res = match blocking(m, move |m| m.call_tools(&req)).await {
        Ok(r) => r,
        Err(e) => return e,
    };
    let calls = res.calls.as_array().cloned().unwrap_or_default();
    let mut content: Vec<Value> = Vec::new();
    if calls.is_empty() {
        content.push(json!({"type": "text", "text": res.reasoning.clone().unwrap_or_default()}));
    }
    for (i, c) in calls.iter().enumerate() {
        content.push(json!({"type": "tool_use", "id": format!("toolu_{}_{i}", res.id), "name": c["name"], "input": c["arguments"]}));
    }
    Json(json!({
        "id": format!("msg_{}", res.id),
        "type": "message",
        "role": "assistant",
        "model": body["model"].as_str().unwrap_or(&res.model),
        "content": content,
        "stop_reason": if calls.is_empty() { "end_turn" } else { "tool_use" },
        "usage": {"input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens},
    }))
    .into_response()
}

pub fn run(model: Model, port: u16) {
    let info = model.info();
    let name = model.name().to_string();
    let shared: Shared = Arc::new(Mutex::new(model));
    let app = Router::new()
        .route("/", get(move || async move { Json(info) }))
        .route("/v1/models", get(move || async move { Json(json!({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "hunch"}]})) }))
        .route("/v1/decisions", post(decisions))
        .route("/api/alpha/decisions", post(decisions))
        .route("/v1/tools", post(tools))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .with_state(shared);
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async move {
        let addr = format!("127.0.0.1:{port}");
        let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| {
            eprintln!("error: cannot bind {addr}: {e}");
            std::process::exit(1)
        });
        eprintln!("hunch serving on http://{addr}  (POST /v1/decisions, /v1/tools, /v1/embeddings, /v1/chat/completions, /v1/messages)");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .unwrap();
    });
}
