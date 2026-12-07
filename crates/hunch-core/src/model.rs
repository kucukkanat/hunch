//! A Hunch model: Needle 3 (optionally with a trained LoRA adapter) behind Jev-compatible
//! decisions, tool calling and embeddings.

use crate::api::{r4d, DecisionRequest, DecisionResponse, Question, Usage, Warning};
use crate::error::{HunchError, Result};
use crate::task;
use burn::prelude::*;
use hunch_needle::bundle::Bundle;
use hunch_needle::generate::{Engine, GenError, GenOptions};
use hunch_needle::grammar::Ty;
use hunch_needle::lora::Adapter;
use hunch_needle::prompt::encode_prompt;
use hunch_needle::tokenizer::BOS_ID;
use hunch_needle::{Needle, Tokenizer};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::sync::Mutex;

pub fn default_device() -> Device {
    Device::flex()
}

/// A trained task stored in the bundle: its questions and training report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRecord {
    pub questions: Map<String, Value>,
    #[serde(default)]
    pub report: Value,
}

/// Decoding settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeOptions {
    /// Subnetwork depth; `None` uses every layer in the bundle.
    pub depth: Option<usize>,
    /// Let the model write its `<think>` line before typed answers. Off by default: the
    /// probabilities are more informative when the answer is not argued first.
    pub think: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { depth: None, think: false }
    }
}

/// `POST /v1/tools` body: a query and the tools the model may call.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ToolRequest {
    pub query: String,
    pub tools: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Reason first (default true: the model is trained to, and refuses better).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,
    /// At most this many calls (default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_calls: Option<usize>,
    /// Require at least one call (no refusal), e.g. for forced tool choice or extraction.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_call: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResponse {
    pub id: String,
    pub model: String,
    /// `[{"name": .., "arguments": {..}}]`; empty when no tool fits.
    pub calls: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Geometric-mean probability of the answer tokens.
    pub confidence: f64,
    /// Scored choices (tool names, enums, booleans) with their option probabilities.
    pub choices: Vec<Value>,
    pub usage: Usage,
}

pub struct Model {
    engine: Engine,
    name: String,
    /// The bundle as loaded; saving rewrites its metadata and adapter, keeping weights as-is.
    raw: Vec<u8>,
    meta: Map<String, Value>,
    pub tasks: std::collections::BTreeMap<String, TaskRecord>,
    adapter: Option<(usize, f32, Vec<(String, Vec<usize>, Vec<f32>)>)>,
    pub decode: DecodeOptions,
    counter: Mutex<u64>,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("name", &self.name).field("layers", &self.layers()).finish()
    }
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_on(bytes, default_device())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(name_or_path: &str) -> Result<Self> {
        let path = resolve_model_path(name_or_path);
        let bytes = std::fs::read(&path).map_err(|e| HunchError::Io(format!("{}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes_on(bytes: &[u8], device: Device) -> Result<Self> {
        let b = Bundle::from_bytes(bytes).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let tok = Tokenizer::from_model_bytes(&b.tokenizer).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let mut needle = Needle::from_checkpoint(&b.checkpoint(), &device).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let adapter = match b.adapter_params() {
            Some((rank, alpha)) if !b.adapter.is_empty() => {
                let ad = Adapter::import(rank, alpha, &b.adapter, &device).ok_or_else(|| HunchError::Bundle("malformed adapter".into()))?;
                needle.adapter = Some(ad);
                needle.merge_adapter();
                Some((rank, alpha, b.adapter.clone()))
            }
            _ => None,
        };
        let tasks = b
            .meta
            .get("tasks")
            .and_then(|t| serde_json::from_value(t.clone()).ok())
            .unwrap_or_default();
        let name = b.meta.get("name").and_then(Value::as_str).unwrap_or("needle").to_string();
        let decode = b.meta.get("decode").and_then(|d| serde_json::from_value(d.clone()).ok()).unwrap_or_default();
        Ok(Self {
            engine: Engine::new(needle, tok),
            name,
            raw: bytes.to_vec(),
            meta: b.meta,
            tasks,
            adapter,
            decode,
            counter: Mutex::new(0),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    pub fn device(&self) -> &Device {
        self.engine.model.device()
    }

    pub fn layers(&self) -> usize {
        self.engine.model.config.num_layers
    }

    pub fn depth(&self) -> usize {
        self.decode.depth.unwrap_or(self.layers()).clamp(2, self.layers())
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.engine.tok
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    pub fn task_names(&self) -> Vec<String> {
        self.tasks.keys().cloned().collect()
    }

    fn next_id(&self, prefix: &str) -> String {
        let mut c = self.counter.lock().unwrap();
        *c += 1;
        format!("{prefix}-{:016x}", crate::util::fnv1a(format!("{}:{}", self.name, *c).as_bytes()))
    }

    /// Answer a Jev-compatible decision request.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        Ok(self.decide_batch(std::slice::from_ref(&req.state), req)?.remove(0))
    }

    /// Answer the same questions for several states.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decide_batch(&self, states: &[Value], req: &DecisionRequest) -> Result<Vec<DecisionResponse>> {
        pollster::block_on(self.decide_batch_async(states, req))
    }

    pub async fn decide_async(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        Ok(self.decide_batch_async(std::slice::from_ref(&req.state), req).await?.remove(0))
    }

    pub async fn decide_batch_async(&self, states: &[Value], req: &DecisionRequest) -> Result<Vec<DecisionResponse>> {
        if req.assets.as_ref().is_some_and(|a| a.as_object().is_some_and(|o| !o.is_empty()) || a.as_array().is_some_and(|o| !o.is_empty())) {
            return Err(HunchError::NotImplemented("image assets; Hunch is text-only".into()));
        }
        if req.questions.is_empty() {
            return Err(HunchError::invalid("`questions` must not be empty"));
        }
        let questions: Vec<Question> = req.questions.iter().map(|(k, v)| Question::parse(k, v)).collect::<Result<_>>()?;
        if let Some(p) = &req.task {
            if !self.tasks.contains_key(p) {
                return Err(HunchError::invalid(format!("unknown task `{p}`")));
            }
        }
        let mut warnings = Vec::new();
        if !self.tasks.is_empty() {
            for q in &questions {
                let trained = self.tasks.values().any(|t| t.questions.get(&q.name).is_some_and(|v| Question::parse(&q.name, v).ok().as_ref() == Some(q)));
                if !trained {
                    if req.strict.unwrap_or(false) {
                        return Err(HunchError::ZeroShotFallback(q.name.clone()));
                    }
                    warnings.push(Warning {
                        code: "ZERO_SHOT_FALLBACK".into(),
                        question: Some(q.name.clone()),
                        message: format!("`{}` is not part of a trained task; answered zero-shot", q.name),
                    });
                }
            }
        }
        let tool = task::tool(&questions);
        let opts = GenOptions { depth: self.depth(), think: self.decode.think, ..Default::default() };
        let mut out = Vec::with_capacity(states.len());
        for state in states {
            let rendered = task::render(state);
            let prompt = encode_prompt(&self.engine.tok, None, std::slice::from_ref(&tool), &rendered.text);
            let ty = task::grammar(&questions, &rendered.text);
            let c = self.engine.complete_async(&prompt, &ty, &opts).await.map_err(gen_err)?;
            out.push(DecisionResponse {
                id: self.next_id("dec"),
                model: req.model.clone().unwrap_or_else(|| self.name.clone()),
                provider: "hunch".into(),
                answers: task::answers(&questions, &c, &rendered),
                usage: Usage { input_tokens: prompt.len(), output_tokens: c.tokens, cost: 0.0, timing: serde_json::to_value(&c.timing).ok() },
                warnings: warnings.clone(),
            });
        }
        Ok(out)
    }

    /// Call tools: the model picks zero or more calls, constrained to the tools' schemas.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn call_tools(&self, req: &ToolRequest) -> Result<ToolResponse> {
        pollster::block_on(self.call_tools_async(req))
    }

    pub async fn call_tools_async(&self, req: &ToolRequest) -> Result<ToolResponse> {
        if req.tools.is_empty() {
            return Err(HunchError::invalid("`tools` must not be empty"));
        }
        let prompt = encode_prompt(&self.engine.tok, req.system.as_deref(), &req.tools, &req.query);
        let ty = Ty::calls(&req.tools, req.require_call as usize, req.max_calls.unwrap_or(4).max(1));
        let opts = GenOptions { depth: self.depth(), think: req.think.unwrap_or(true), ..Default::default() };
        let c = self.engine.complete_async(&prompt, &ty, &opts).await.map_err(gen_err)?;
        let choices = c
            .decisions
            .iter()
            .map(|d| {
                json!({
                    "path": d.path,
                    "options": d.options,
                    "probabilities": d.probs.iter().map(|p| r4d(*p)).collect::<Vec<_>>(),
                    "chosen": d.chosen,
                })
            })
            .collect();
        Ok(ToolResponse {
            id: self.next_id("call"),
            model: self.name.clone(),
            calls: c.value,
            reasoning: c.reasoning,
            confidence: r4d((c.logprob / c.tokens.max(1) as f32).exp()),
            choices,
            usage: Usage { input_tokens: prompt.len(), output_tokens: c.tokens, cost: 0.0, timing: serde_json::to_value(&c.timing).ok() },
        })
    }

    /// Text embeddings (3072 floats, L2-normalised).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        pollster::block_on(self.embed_texts_async(texts))
    }

    pub async fn embed_texts_async(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            let mut ids = vec![BOS_ID];
            ids.extend(self.engine.tok.encode(t));
            let v = self.engine.model.embed_async(&ids, self.depth()).await;
            out.push(v.ok_or_else(|| HunchError::NotImplemented("this bundle has no probe head".into()))?);
        }
        Ok(out)
    }

    /// Install a trained adapter (already merged into the weights by the trainer) and its task.
    pub(crate) fn install(&mut self, name: &str, record: TaskRecord, adapter: (usize, f32, Vec<(String, Vec<usize>, Vec<f32>)>)) {
        self.tasks.clear();
        self.tasks.insert(name.to_string(), record);
        self.adapter = Some(adapter);
    }

    /// Serialise to a `.hunch` bundle: the loaded weights unchanged, plus tasks and adapter.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut meta = self.meta.clone();
        meta.insert("name".into(), json!(self.name));
        meta.insert("tasks".into(), serde_json::to_value(&self.tasks)?);
        meta.insert("decode".into(), serde_json::to_value(&self.decode)?);
        let tensors = match &self.adapter {
            Some((rank, alpha, t)) => {
                meta.insert("adapter".into(), json!({ "rank": rank, "alpha": alpha }));
                t.clone()
            }
            None => {
                meta.remove("adapter");
                vec![]
            }
        };
        Bundle::rewrite(&self.raw, &meta, &tensors).map_err(|e| HunchError::Bundle(e.to_string()))
    }

    pub fn info(&self) -> Value {
        let c = &self.engine.model.config;
        json!({
            "name": self.name,
            "architecture": "needle-3",
            "layers": c.num_layers,
            "depth": self.depth(),
            "d_model": c.d_model,
            "vocab": c.vocab_size,
            "max_context": c.max_seq_len,
            "tasks": self.tasks,
            "adapter": self.adapter.as_ref().map(|(r, a, _)| json!({"rank": r, "alpha": a})),
            "decode": self.decode,
            "bytes": self.raw.len(),
        })
    }
}

fn gen_err(e: GenError) -> HunchError {
    match e {
        GenError::PromptTooLong(n) => HunchError::invalid(format!("input of {n} tokens is too long")),
        other => HunchError::Training(other.to_string()),
    }
}

/// Where a model name or path points: names resolve to `$HUNCH_HOME/<name>.hunch`
/// (default `~/.cache/hunch`); anything else is a path.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_model_path(name_or_path: &str) -> std::path::PathBuf {
    let is_name = !name_or_path.contains('/') && !name_or_path.contains('\\') && !name_or_path.ends_with(".hunch");
    if !is_name {
        return name_or_path.into();
    }
    let home = std::env::var("HUNCH_HOME").ok().map(std::path::PathBuf::from).unwrap_or_else(|| {
        let h = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_else(|_| ".".into());
        std::path::Path::new(&h).join(".cache").join("hunch")
    });
    home.join(format!("{name_or_path}.hunch"))
}
