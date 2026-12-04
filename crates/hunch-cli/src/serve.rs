//! `hunch serve`: localhost-only HTTP server.
//!
//! * `POST /v1/decisions` (also `/api/alpha/decisions`) — Jev-compatible
//! * `POST /v1/chat/completions` — OpenAI-compatible, needs `response_format.json_schema`
//! * `POST /v1/messages` — Anthropic-compatible, needs a tool with an `input_schema`

use crate::teacher::PROMPT_PREFIX;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hunch_core::schema::{plain_answers, schema_to_questions};
use hunch_core::{DecisionRequest, HunchError, Model};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

type Shared = Arc<Mutex<Model>>;

fn err(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": {"code": code, "message": msg.into(), "type": code}})),
    )
        .into_response()
}

fn hunch_err(e: HunchError) -> Response {
    let status = match e {
        HunchError::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::BAD_REQUEST,
    };
    err(status, e.code(), e.to_string())
}

async fn run_decide(
    m: Shared,
    req: DecisionRequest,
) -> Result<hunch_core::DecisionResponse, Response> {
    tokio::task::spawn_blocking(move || m.lock().unwrap().decide(&req))
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, "INTERNAL", e.to_string()))?
        .map_err(hunch_err)
}

async fn decisions(State(m): State<Shared>, body: Json<Value>) -> Response {
    let req: DecisionRequest = match serde_json::from_value(body.0) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", e.to_string()),
    };
    match run_decide(m, req).await {
        Ok(r) => Json(r).into_response(),
        Err(e) => e,
    }
}

/// Concatenate the text of user messages (string or content-part arrays).
fn user_text(messages: &Value) -> String {
    let mut parts = Vec::new();
    for msg in messages.as_array().cloned().unwrap_or_default() {
        if msg["role"] != "user" {
            continue;
        }
        match &msg["content"] {
            Value::String(s) => parts.push(s.clone()),
            Value::Array(a) => {
                for p in a {
                    if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                        parts.push(t.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    let text = parts.join("\n");
    text.strip_prefix(PROMPT_PREFIX)
        .map(String::from)
        .unwrap_or(text)
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn chat_completions(State(m): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(schema) = body.pointer("/response_format/json_schema/schema") else {
        return err(StatusCode::BAD_REQUEST, "INVALID_REQUEST", "Hunch answers structured questions only: send response_format {type: json_schema, json_schema: {schema}}");
    };
    let questions = match schema_to_questions(schema) {
        Ok(q) => q,
        Err(e) => return hunch_err(e),
    };
    let state = Value::String(user_text(&body["messages"]));
    let req = DecisionRequest {
        model: body["model"].as_str().map(String::from),
        state,
        questions,
        ..Default::default()
    };
    let res = match run_decide(m, req).await {
        Ok(r) => r,
        Err(e) => return e,
    };
    let content = serde_json::to_string(&plain_answers(&res.answers)).unwrap();
    Json(json!({
        "id": format!("chatcmpl-{}", res.id),
        "object": "chat.completion",
        "created": now(),
        "model": res.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": res.usage.input_tokens, "completion_tokens": 0, "total_tokens": res.usage.input_tokens},
        "hunch": res,
    }))
    .into_response()
}

async fn messages(State(m): State<Shared>, Json(body): Json<Value>) -> Response {
    let tools = body["tools"].as_array().cloned().unwrap_or_default();
    let wanted = body.pointer("/tool_choice/name").and_then(|n| n.as_str());
    let Some(tool) = tools.iter().find(|t| wanted.is_none_or(|w| t["name"] == w)) else {
        return err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Hunch answers structured questions only: send a tool with an input_schema",
        );
    };
    let questions = match schema_to_questions(&tool["input_schema"]) {
        Ok(q) => q,
        Err(e) => return hunch_err(e),
    };
    let state = Value::String(user_text(&body["messages"]));
    let req = DecisionRequest {
        model: body["model"].as_str().map(String::from),
        state,
        questions,
        ..Default::default()
    };
    let res = match run_decide(m, req).await {
        Ok(r) => r,
        Err(e) => return e,
    };
    Json(json!({
        "id": format!("msg_{}", res.id),
        "type": "message",
        "role": "assistant",
        "model": res.model,
        "content": [{"type": "tool_use", "id": format!("toolu_{}", res.id), "name": tool["name"], "input": plain_answers(&res.answers)}],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": res.usage.input_tokens, "output_tokens": 0},
    }))
    .into_response()
}

pub fn run(model: Model, port: u16) {
    let info = model.info();
    let name = model.header.name.clone();
    let shared: Shared = Arc::new(Mutex::new(model));
    let app = Router::new()
        .route("/", get(move || async move { Json(info) }))
        .route("/v1/models", get(move || async move { Json(json!({"object": "list", "data": [{"id": name, "object": "model", "owned_by": "hunch"}]})) }))
        .route("/v1/decisions", post(decisions))
        .route("/api/alpha/decisions", post(decisions))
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
        eprintln!("hunch serving on http://{addr}  (POST /v1/decisions, /v1/chat/completions, /v1/messages)");
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
            .unwrap();
    });
}
