//! WebAssembly bindings. JSON strings cross the boundary; the TypeScript SDK adds types.

use hunch_core::schema;
use hunch_core::train::{evaluate, train_task, Progress};
use hunch_core::{DecisionRequest, Example, HunchError, Model, TrainOptions};
use serde_json::{Map, Value};
use wasm_bindgen::prelude::*;

fn js_err(e: HunchError) -> JsError {
    JsError::new(&format!("[{}] {}", e.code(), e))
}

fn parse<T: serde::de::DeserializeOwned>(s: &str, what: &str) -> Result<T, JsError> {
    serde_json::from_str(s).map_err(|e| JsError::new(&format!("[INVALID_JSON] {what}: {e}")))
}

#[wasm_bindgen]
pub struct WasmModel {
    inner: Model,
}

#[wasm_bindgen]
impl WasmModel {
    /// Load a `.hunch` bundle from bytes.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<WasmModel, JsError> {
        Ok(Self {
            inner: Model::from_bytes(bytes).map_err(js_err)?,
        })
    }

    /// Model metadata as JSON.
    pub fn info(&self) -> String {
        self.inner.info().to_string()
    }

    /// Jev-compatible request JSON -> response JSON.
    pub fn decide(&self, request: &str) -> Result<String, JsError> {
        let req: DecisionRequest = parse(request, "request")?;
        let res = self.inner.decide(&req).map_err(js_err)?;
        Ok(serde_json::to_string(&res).unwrap())
    }

    /// Same questions over many states: `states` is a JSON array. Returns a JSON array.
    #[wasm_bindgen(js_name = decideBatch)]
    pub fn decide_batch(&self, states: &str, request: &str) -> Result<String, JsError> {
        let req: DecisionRequest = parse(request, "request")?;
        let states: Vec<Value> = parse(states, "states")?;
        let res = self.inner.decide_batch(&states, &req).map_err(js_err)?;
        Ok(serde_json::to_string(&res).unwrap())
    }

    /// Train a task. `progress` is called with a JSON progress object per epoch.
    pub fn train(
        &mut self,
        task: &str,
        questions: &str,
        examples: &str,
        options: &str,
        progress: &js_sys::Function,
    ) -> Result<String, JsError> {
        let questions: Map<String, Value> = parse(questions, "questions")?;
        let examples: Vec<Example> = parse(examples, "examples")?;
        let opts: TrainOptions = if options.trim().is_empty() {
            TrainOptions::default()
        } else {
            parse(options, "options")?
        };
        let mut cb = |p: &Progress| {
            let _ = progress.call1(
                &JsValue::NULL,
                &JsValue::from_str(&serde_json::to_string(p).unwrap()),
            );
        };
        let report = train_task(&mut self.inner, task, &questions, &examples, &opts, &mut cb)
            .map_err(js_err)?;
        Ok(serde_json::to_string(&report).unwrap())
    }

    /// Metrics per question on labeled examples.
    pub fn evaluate(
        &self,
        questions: &str,
        examples: &str,
        zero_shot: bool,
    ) -> Result<String, JsError> {
        let questions: Map<String, Value> = parse(questions, "questions")?;
        let examples: Vec<Example> = parse(examples, "examples")?;
        let r = evaluate(&self.inner, &questions, &examples, zero_shot).map_err(js_err)?;
        Ok(Value::Object(r).to_string())
    }

    #[wasm_bindgen(js_name = removeTask)]
    pub fn remove_task(&mut self, name: &str) -> bool {
        self.inner.remove_task(name)
    }

    /// Serialize the model (with trained tasks) to `.hunch` bytes.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Result<Vec<u8>, JsError> {
        self.inner.to_bytes().map_err(js_err)
    }
}

/// Questions -> strict JSON Schema (for LLM teachers).
#[wasm_bindgen(js_name = questionsToSchema)]
pub fn questions_to_schema(questions: &str) -> Result<String, JsError> {
    let q: Map<String, Value> = parse(questions, "questions")?;
    Ok(schema::questions_to_schema(&q).map_err(js_err)?.to_string())
}

/// JSON Schema -> questions.
#[wasm_bindgen(js_name = schemaToQuestions)]
pub fn schema_to_questions(schema_json: &str) -> Result<String, JsError> {
    let s: Value = parse(schema_json, "schema")?;
    Ok(Value::Object(schema::schema_to_questions(&s).map_err(js_err)?).to_string())
}

/// Sampled plain answers -> (soft) training labels.
#[wasm_bindgen(js_name = aggregateSamples)]
pub fn aggregate_samples(questions: &str, samples: &str) -> Result<String, JsError> {
    let q: Map<String, Value> = parse(questions, "questions")?;
    let s: Vec<Map<String, Value>> = parse(samples, "samples")?;
    Ok(Value::Object(schema::aggregate_samples(&q, &s).map_err(js_err)?).to_string())
}

/// Read a bundle header without loading weights.
#[wasm_bindgen(js_name = readHeader)]
pub fn read_header(bytes: &[u8]) -> Result<String, JsError> {
    let h = hunch_core::Bundle::read_header(bytes).map_err(js_err)?;
    Ok(serde_json::to_string(&h).unwrap())
}
