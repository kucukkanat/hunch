//! WebAssembly bindings. JSON strings cross the boundary; the TypeScript SDK adds types.
//!
//! Everything that runs the model returns a Promise: on WebGPU, reading results back from the
//! GPU is asynchronous in the browser.

use burn::prelude::Device;
use hunch_core::schema;
use hunch_core::train::{evaluate_async, train_task_async, Progress};
use hunch_core::{DecisionRequest, DecodeOptions, Example, HunchError, Model, ToolRequest, TrainOptions};
use js_sys::Promise;
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::future_to_promise;

fn js_err(e: HunchError) -> JsError {
    JsError::new(&format!("[{}] {}", e.code(), e))
}

fn to_js(e: JsError) -> JsValue {
    e.into()
}

fn parse<T: serde::de::DeserializeOwned>(s: &str, what: &str) -> Result<T, JsError> {
    serde_json::from_str(s).map_err(|e| JsError::new(&format!("[INVALID_JSON] {what}: {e}")))
}

fn busy() -> JsError {
    JsError::new("[BUSY] the model is training; wait for train() to finish")
}

/// Whether this browser exposes WebGPU (`navigator.gpu`).
#[wasm_bindgen(js_name = hasWebGpu)]
pub fn has_webgpu() -> bool {
    let global = js_sys::global();
    let nav = js_sys::Reflect::get(&global, &JsValue::from_str("navigator")).unwrap_or(JsValue::UNDEFINED);
    !nav.is_undefined() && js_sys::Reflect::get(&nav, &JsValue::from_str("gpu")).map(|g| !g.is_undefined()).unwrap_or(false)
}

#[wasm_bindgen]
pub struct WasmModel {
    inner: Rc<RefCell<Model>>,
    gpu: bool,
    gpu_error: Option<String>,
}

thread_local! {
    /// Burn's WebGPU runtime initialises once per thread: later models reuse the device.
    static WEBGPU: RefCell<Option<Device>> = const { RefCell::new(None) };
}

async fn webgpu_device() -> Result<Device, String> {
    if let Some(d) = WEBGPU.with(|w| w.borrow().clone()) {
        return Ok(d);
    }
    // Batch many dispatches per submission: each queue.submit is costly in the browser.
    let d = Device::wgpu_options().tasks_max(1024).init_async().await.map_err(|e| e.to_string())?;
    WEBGPU.with(|w| *w.borrow_mut() = Some(d.clone()));
    Ok(d)
}

#[wasm_bindgen]
impl WasmModel {
    /// Load a `.hunch` bundle. With `gpu`, runs on WebGPU (falls back to CPU if unavailable).
    pub async fn load(bytes: Vec<u8>, gpu: bool) -> Result<WasmModel, JsError> {
        console_error_panic_hook();
        let mut on_gpu = false;
        let mut gpu_error = None;
        let device = if gpu && has_webgpu() {
            match webgpu_device().await {
                Ok(d) => {
                    on_gpu = true;
                    d
                }
                Err(e) => {
                    gpu_error = Some(e);
                    Device::flex()
                }
            }
        } else {
            Device::flex()
        };
        let model = Model::from_bytes_on(&bytes, device).map_err(js_err)?;
        Ok(Self { inner: Rc::new(RefCell::new(model)), gpu: on_gpu, gpu_error })
    }

    /// True when the model runs on WebGPU.
    #[wasm_bindgen(getter)]
    pub fn gpu(&self) -> bool {
        self.gpu
    }

    /// Model metadata as JSON.
    pub fn info(&self) -> Result<String, JsError> {
        let m = self.inner.try_borrow().map_err(|_| busy())?;
        let mut info = m.info();
        info["device"] = Value::from(if self.gpu { "webgpu" } else { "cpu" });
        if let Some(e) = &self.gpu_error {
            info["gpu_error"] = Value::from(e.as_str());
        }
        Ok(info.to_string())
    }

    /// Decoding options JSON: `{"depth": 8, "think": false}`.
    #[wasm_bindgen(js_name = setDecode)]
    pub fn set_decode(&self, options: &str) -> Result<(), JsError> {
        let d: DecodeOptions = parse(options, "options")?;
        self.inner.try_borrow_mut().map_err(|_| busy())?.decode = d;
        Ok(())
    }

    /// Jev-compatible request JSON -> Promise<response JSON>.
    pub fn decide(&self, request: String) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let req: DecisionRequest = parse(&request, "request").map_err(to_js)?;
            let m = m.try_borrow().map_err(|_| to_js(busy()))?;
            let res = m.decide_async(&req).await.map_err(|e| to_js(js_err(e)))?;
            Ok(JsValue::from_str(&serde_json::to_string(&res).unwrap()))
        })
    }

    /// Same questions over many states (`states` is a JSON array) -> Promise<JSON array>.
    #[wasm_bindgen(js_name = decideBatch)]
    pub fn decide_batch(&self, states: String, request: String) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let req: DecisionRequest = parse(&request, "request").map_err(to_js)?;
            let states: Vec<Value> = parse(&states, "states").map_err(to_js)?;
            let m = m.try_borrow().map_err(|_| to_js(busy()))?;
            let res = m.decide_batch_async(&states, &req).await.map_err(|e| to_js(js_err(e)))?;
            Ok(JsValue::from_str(&serde_json::to_string(&res).unwrap()))
        })
    }

    /// Tool request JSON (`{query, tools, system?, think?}`) -> Promise<response JSON>.
    #[wasm_bindgen(js_name = callTools)]
    pub fn call_tools(&self, request: String) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let req: ToolRequest = parse(&request, "request").map_err(to_js)?;
            let m = m.try_borrow().map_err(|_| to_js(busy()))?;
            let res = m.call_tools_async(&req).await.map_err(|e| to_js(js_err(e)))?;
            Ok(JsValue::from_str(&serde_json::to_string(&res).unwrap()))
        })
    }

    /// JSON array of texts -> Promise<JSON array of embeddings>.
    pub fn embed(&self, texts: String) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let texts: Vec<String> = parse(&texts, "texts").map_err(to_js)?;
            let m = m.try_borrow().map_err(|_| to_js(busy()))?;
            let res = m.embed_texts_async(&texts).await.map_err(|e| to_js(js_err(e)))?;
            Ok(JsValue::from_str(&serde_json::to_string(&res).unwrap()))
        })
    }

    /// Post-train a task (LoRA). `progress` receives a progress JSON string after every step and
    /// may return `false` to stop. Promise<report JSON>.
    pub fn train(&self, task: String, questions: String, examples: String, options: String, progress: js_sys::Function) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let questions: Map<String, Value> = parse(&questions, "questions").map_err(to_js)?;
            let examples: Vec<Example> = parse(&examples, "examples").map_err(to_js)?;
            let opts: TrainOptions = if options.trim().is_empty() { TrainOptions::default() } else { parse(&options, "options").map_err(to_js)? };
            let start = js_sys::Date::now();
            let mut m = m.try_borrow_mut().map_err(|_| to_js(busy()))?;
            let cb = |p: &Progress| {
                let r = progress.call1(&JsValue::NULL, &JsValue::from_str(&serde_json::to_string(p).unwrap()));
                !matches!(r, Ok(v) if v == JsValue::FALSE)
            };
            let mut report = train_task_async(&mut m, &task, &questions, &examples, &opts, cb).await.map_err(|e| to_js(js_err(e)))?;
            report.seconds = (js_sys::Date::now() - start) / 1000.0;
            Ok(JsValue::from_str(&serde_json::to_string(&report).unwrap()))
        })
    }

    /// Metrics per question on labeled examples -> Promise<JSON>.
    pub fn evaluate(&self, questions: String, examples: String) -> Promise {
        let m = self.inner.clone();
        future_to_promise(async move {
            let questions: Map<String, Value> = parse(&questions, "questions").map_err(to_js)?;
            let examples: Vec<Example> = parse(&examples, "examples").map_err(to_js)?;
            let m = m.try_borrow().map_err(|_| to_js(busy()))?;
            let r = evaluate_async(&m, &questions, &examples).await.map_err(|e| to_js(js_err(e)))?;
            Ok(JsValue::from_str(&Value::Object(r).to_string()))
        })
    }

    /// Serialize the model (weights unchanged, plus the trained task and adapter).
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Result<Vec<u8>, JsError> {
        self.inner.try_borrow().map_err(|_| busy())?.to_bytes().map_err(js_err)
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

/// Read a bundle's metadata without loading weights.
#[wasm_bindgen(js_name = readHeader)]
pub fn read_header(bytes: &[u8]) -> Result<String, JsError> {
    let h = hunch_core::Bundle::read_meta(bytes).map_err(|e| JsError::new(&format!("[BUNDLE_ERROR] {e}")))?;
    Ok(Value::Object(h).to_string())
}

fn console_error_panic_hook() {
    static SET: std::sync::Once = std::sync::Once::new();
    SET.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            web_sys_console_error(&info.to_string());
        }));
    });
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn web_sys_console_error(s: &str);
}

/// Diagnostics: time `ops` small element-wise ops plus one readback, `reads` times, on WebGPU.
/// Returns JSON `{ops_ms, read_ms, matmul_ms}` averaged per iteration.
#[wasm_bindgen(js_name = benchGpu)]
pub async fn bench_gpu(ops: u32, reads: u32) -> Result<String, JsError> {
    use burn::prelude::*;
    let dev = webgpu_device().await.map_err(|e| JsError::new(&e))?;
    let x: Tensor<2> = Tensor::ones([1, 768], &dev);
    let w: Tensor<2> = Tensor::ones([768, 768], &dev);
    let read = |t: Tensor<2>| async move { t.into_data_async().await.map(|_| ()) };
    // Warm up.
    read(x.clone().add_scalar(1.0)).await.ok();
    read(x.clone().matmul(w.clone())).await.ok();
    let t0 = js_sys::Date::now();
    for _ in 0..reads {
        read(x.clone().add_scalar(1.0)).await.ok();
    }
    let read_ms = (js_sys::Date::now() - t0) / reads as f64;
    let t0 = js_sys::Date::now();
    for _ in 0..reads {
        let mut y = x.clone();
        for i in 0..ops {
            y = y.mul_scalar(1.0001).add_scalar(i as f32 * 1e-6).exp().log();
        }
        read(y).await.ok();
    }
    let ops_ms = (js_sys::Date::now() - t0) / reads as f64;
    let t0 = js_sys::Date::now();
    for _ in 0..reads {
        let mut y = x.clone();
        for _ in 0..ops {
            y = y.matmul(w.clone()).div_scalar(768.0);
        }
        read(y).await.ok();
    }
    let matmul_ms = (js_sys::Date::now() - t0) / reads as f64;
    Ok(format!(r#"{{"read_ms":{read_ms},"ops_ms":{ops_ms},"matmul_ms":{matmul_ms}}}"#))
}

extern "C" {
    /// Linker-generated: runs static constructors (CubeCL registers its IR through `inventory`).
    fn __wasm_call_ctors();
}

/// Run the static constructors once. The build exports `__wasm_call_ctors` (see
/// `.cargo/config.toml`) so the linker does not wrap every export to re-run them: that wrapping
/// made each GPU dispatch re-run thousands of registrations.
#[wasm_bindgen(start)]
fn start() {
    unsafe { __wasm_call_ctors() }
}
