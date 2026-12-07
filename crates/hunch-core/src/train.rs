//! Post-training Needle on a typed task: labeled rows become `answer` tool calls, a LoRA
//! adapter is trained on them (on CPU or WebGPU), and validation metrics are reported before
//! (zero-shot) and after.

use crate::api::{Kind, Question};
use crate::error::{HunchError, Result};
use crate::metrics;
use crate::model::{Model, TaskRecord};
use crate::task;
use crate::util::Rng;
use hunch_needle::prompt::{encode_prompt, encode_target};
use hunch_needle::train as nt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// One labeled example: a state plus answers for the task's questions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Example {
    pub state: Value,
    #[serde(default)]
    pub answers: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainOptions {
    /// `lora` (the only method).
    pub method: String,
    /// Passes over the data. `None` (the default) picks enough passes for `steps` optimizer steps.
    pub epochs: Option<usize>,
    /// Optimizer steps to aim for when `epochs` is not set. Needle needs a few hundred steps to
    /// learn a task whatever the row count: too few leaves it undertrained.
    pub steps: usize,
    pub lr: f64,
    pub batch_size: usize,
    /// Fraction held out for validation metrics.
    pub validation: f32,
    pub seed: u64,
    pub weight_decay: f32,
    pub rank: usize,
    pub alpha: f32,
    /// Depth to train at (default: the model's decoding depth).
    pub depth: Option<usize>,
    /// Truncate sequences to this many tokens.
    pub max_len: usize,
    /// Skip the zero-shot baseline (saves one validation pass).
    pub skip_baseline: bool,
}

/// Default optimizer steps: on the ticket-triage benchmark depth 4 reaches the accuracy of
/// depth 8 at ~300 steps, and 150 steps leave it undertrained.
pub const DEFAULT_STEPS: usize = 300;

impl TrainOptions {
    /// Passes over `rows` training rows: `epochs` if set, else enough for `steps` steps.
    pub fn epochs_for(&self, rows: usize) -> usize {
        self.epochs.unwrap_or_else(|| (self.steps * self.batch_size.max(1)).div_ceil(rows.max(1))).max(1)
    }
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            method: "lora".into(),
            epochs: None,
            steps: DEFAULT_STEPS,
            lr: 2e-3,
            batch_size: 8,
            validation: 0.2,
            seed: 42,
            weight_decay: 1e-4,
            rank: 16,
            alpha: 32.0,
            depth: None,
            max_len: 1024,
            skip_baseline: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Progress {
    pub step: usize,
    pub total: usize,
    pub epoch: usize,
    pub epochs: usize,
    pub loss: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub task: String,
    pub train_examples: usize,
    pub validation_examples: usize,
    /// Rows skipped because a question had no usable label.
    pub skipped: usize,
    /// Validation metrics per question after training.
    pub metrics: Map<String, Value>,
    /// Validation metrics per question before training (zero-shot baseline).
    pub zero_shot: Map<String, Value>,
    pub epoch_loss: Vec<f32>,
    pub history: Vec<Progress>,
    pub seconds: f64,
}

fn split(n: usize, validation: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut idx: Vec<usize> = (0..n).collect();
    Rng::new(seed).shuffle(&mut idx);
    let nv = ((n as f32) * validation).round() as usize;
    let nv = if n >= 5 { nv.min(n - 2) } else { 0 };
    (idx[nv..].to_vec(), idx[..nv].to_vec())
}

fn parse_questions(questions: &Map<String, Value>) -> Result<Vec<Question>> {
    questions.iter().map(|(k, v)| Question::parse(k, v)).collect()
}

/// Blocking [`train_task_async`] (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn train_task(
    model: &mut Model,
    name: &str,
    questions: &Map<String, Value>,
    data: &[Example],
    opts: &TrainOptions,
    progress: impl FnMut(&Progress) -> bool,
) -> Result<TrainReport> {
    pollster::block_on(train_task_async(model, name, questions, data, opts, progress))
}

/// Blocking [`evaluate_async`] (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn evaluate(model: &Model, questions: &Map<String, Value>, rows: &[Example]) -> Result<Map<String, Value>> {
    pollster::block_on(evaluate_async(model, questions, rows))
}

/// Train a LoRA adapter for `questions` on `data` and install it in `model` as task `name`
/// (replacing any previous task: one adapter per bundle).
pub async fn train_task_async(
    model: &mut Model,
    name: &str,
    questions: &Map<String, Value>,
    data: &[Example],
    opts: &TrainOptions,
    mut progress: impl FnMut(&Progress) -> bool,
) -> Result<TrainReport> {
    let start = web_time();
    if opts.method != "lora" {
        return Err(HunchError::invalid(format!("unknown training method `{}` (lora)", opts.method)));
    }
    let qs = parse_questions(questions)?;
    let tool = task::tool(&qs);
    let tok = model.tokenizer().clone();
    // Rows that label only some questions (feedback corrections, say) get the current model's
    // answer for the rest, so training keeps its behaviour there and learns the corrections.
    let data = fill_missing(model, questions, &qs, data).await?;
    let data = &data[..];
    let mut usable = Vec::new();
    let mut seqs = Vec::new();
    for (i, ex) in data.iter().enumerate() {
        let rendered = task::render(&ex.state);
        let Some(args) = task::target_arguments(&qs, &ex.answers, &rendered) else { continue };
        let prompt = encode_prompt(&tok, None, std::slice::from_ref(&tool), &rendered.text);
        let target = encode_target(&tok, &json!([{"name": task::TOOL_NAME, "arguments": args}]), None);
        usable.push(i);
        seqs.push(nt::Example { prompt, target });
    }
    let skipped = data.len() - usable.len();
    if seqs.is_empty() {
        return Err(HunchError::Training("no usable rows: label at least one question per row".into()));
    }
    let (tr, va) = split(seqs.len(), opts.validation, opts.seed);
    let train_seqs: Vec<nt::Example> = tr.iter().map(|&i| seqs[i].clone()).collect();
    let val_rows: Vec<Example> = va.iter().map(|&i| data[usable[i]].clone()).collect();

    let depth = opts.depth.unwrap_or(model.depth()).clamp(2, model.layers());
    let saved_depth = model.decode.depth;
    model.decode.depth = Some(depth);
    let zero_shot = if opts.skip_baseline || val_rows.is_empty() { Map::new() } else { evaluate_async(model, questions, &val_rows).await? };

    let nopts = nt::TrainOptions {
        epochs: opts.epochs_for(train_seqs.len()),
        lr: opts.lr as f32,
        batch: opts.batch_size.max(1),
        rank: opts.rank,
        alpha: opts.alpha,
        depth,
        seed: opts.seed,
        max_len: opts.max_len,
        weight_decay: opts.weight_decay,
        clip: 1.0,
    };
    let mut history = Vec::new();
    let per_epoch = train_seqs.len().div_ceil(nopts.batch).max(1);
    let needle = &mut model.engine_mut().model;
    let report = nt::train_async(needle, &train_seqs, &[], &nopts, |p| {
        let pr = Progress { step: p.step, total: p.total, epoch: p.step.saturating_sub(1) / per_epoch, epochs: nopts.epochs, loss: p.loss };
        let go = progress(&pr);
        history.push(pr);
        go
    })
    .await;
    let trained = needle.adapter.as_ref().expect("trained adapter");
    let adapter = (trained.rank, trained.alpha, trained.export_async().await);
    needle.merge_adapter();

    let metrics = if val_rows.is_empty() { Map::new() } else { evaluate_async(model, questions, &val_rows).await? };
    model.decode.depth = saved_depth.or(Some(depth)).filter(|d| *d != model.layers());
    let out = TrainReport {
        task: name.to_string(),
        train_examples: train_seqs.len(),
        validation_examples: val_rows.len(),
        skipped,
        metrics,
        zero_shot,
        epoch_loss: report.epoch_loss,
        history,
        seconds: web_time() - start,
    };
    let record = TaskRecord { questions: questions.clone(), report: json!({
        "train_examples": out.train_examples, "validation_examples": out.validation_examples,
        "metrics": out.metrics, "zero_shot": out.zero_shot, "epochs": nopts.epochs, "depth": depth,
    }) };
    model.install(name, record, adapter);
    Ok(out)
}

/// Complete partially labeled rows with the model's own answers (see `train_task_async`).
async fn fill_missing(model: &Model, questions: &Map<String, Value>, qs: &[Question], data: &[Example]) -> Result<Vec<Example>> {
    let partial: Vec<usize> = (0..data.len())
        .filter(|&i| {
            let n = qs.iter().filter(|q| data[i].answers.contains_key(&q.name)).count();
            n > 0 && n < qs.len()
        })
        .collect();
    let mut out = data.to_vec();
    if partial.is_empty() {
        return Ok(out);
    }
    let req = crate::api::DecisionRequest { questions: questions.clone(), ..Default::default() };
    let states: Vec<Value> = partial.iter().map(|&i| data[i].state.clone()).collect();
    let res = model.decide_batch_async(&states, &req).await?;
    for (&i, r) in partial.iter().zip(&res) {
        for q in qs {
            if out[i].answers.contains_key(&q.name) {
                continue;
            }
            if let Some(label) = r.answers.get(&q.name).and_then(|a| answer_label(q, a)) {
                out[i].answers.insert(q.name.clone(), label);
            }
        }
    }
    Ok(out)
}

/// A Jev answer turned back into a training label.
fn answer_label(q: &Question, a: &Value) -> Option<Value> {
    Some(match &q.kind {
        Kind::Noul { .. } => json!(a.get("noul")?.as_f64()? >= 0.5),
        Kind::Choice { .. } => a.get("choice")?.clone(),
        Kind::Score { .. } => {
            let p = a.get("probabilities")?.as_object()?;
            let best = p.iter().max_by(|x, y| x.1.as_f64().unwrap_or(0.0).partial_cmp(&y.1.as_f64().unwrap_or(0.0)).unwrap())?;
            json!(best.0.parse::<u64>().ok()?)
        }
        Kind::Spans { .. } => Value::Array(
            a.get("spans")?
                .as_array()?
                .iter()
                .map(|s| json!({"label": s["label"], "text": s["text"]}))
                .collect(),
        ),
    })
}

/// Validation metrics per question: accuracy/F1/ECE for closed questions, exact-match span F1.
pub async fn evaluate_async(model: &Model, questions: &Map<String, Value>, rows: &[Example]) -> Result<Map<String, Value>> {
    let qs = parse_questions(questions)?;
    let req = crate::api::DecisionRequest { questions: questions.clone(), ..Default::default() };
    let states: Vec<Value> = rows.iter().map(|r| r.state.clone()).collect();
    let res = model.decide_batch_async(&states, &req).await?;
    let mut out = Map::new();
    for q in &qs {
        match &q.kind {
            Kind::Spans { labels, .. } => {
                let mut pred = Vec::new();
                let mut gold = Vec::new();
                for (k, (row, r)) in rows.iter().zip(&res).enumerate() {
                    let rendered = task::render(&row.state);
                    if let Some(items) = r.answers.get(&q.name).and_then(|a| a.get("spans")).and_then(Value::as_array) {
                        for s in items {
                            let li = labels.iter().position(|l| Some(l.0.as_str()) == s["label"].as_str()).unwrap_or(0);
                            pred.push((k, s["start"].as_u64().unwrap_or(0) as usize, s["end"].as_u64().unwrap_or(0) as usize, li));
                        }
                    }
                    if let Some(args) = row.answers.get(&q.name) {
                        let one = Map::from_iter([(q.name.clone(), args.clone())]);
                        if let Some(t) = task::target_arguments(std::slice::from_ref(q), &one, &rendered) {
                            let mut after = 0;
                            for it in t[&q.name].as_array().unwrap() {
                                let text = it["text"].as_str().unwrap();
                                let li = labels.iter().position(|l| Some(l.0.as_str()) == it["label"].as_str()).unwrap_or(0);
                                if let Some((_, s, e, abs)) = task::find_span(text, &rendered, after) {
                                    after = abs + 1;
                                    gold.push((k, s, e, li));
                                }
                            }
                        }
                    }
                }
                out.insert(q.name.clone(), metrics::spans(&pred, &gold, rows.len()));
            }
            _ => {
                let classes = q.kind.class_names();
                let mut probs = Vec::new();
                let mut targets = Vec::new();
                for (row, r) in rows.iter().zip(&res) {
                    let Some(label) = row.answers.get(&q.name) else { continue };
                    let Some(t) = target_dist(q, label) else { continue };
                    let a = &r.answers[&q.name];
                    let p: Vec<f32> = match &q.kind {
                        Kind::Noul { .. } => {
                            let x = a["noul"].as_f64().unwrap_or(0.0) as f32;
                            vec![x, 1.0 - x]
                        }
                        _ => {
                            let pm = a["probabilities"].as_object().cloned().unwrap_or_default();
                            let keys: Vec<String> = match &q.kind {
                                Kind::Score { levels } => (0..levels.len()).map(|i| i.to_string()).collect(),
                                _ => classes.clone(),
                            };
                            keys.iter().map(|c| pm.get(c).and_then(Value::as_f64).unwrap_or(0.0) as f32).collect()
                        }
                    };
                    probs.push(p);
                    targets.push(t);
                }
                out.insert(q.name.clone(), metrics::classification(&probs, &targets, &classes, matches!(q.kind, Kind::Score { .. })));
            }
        }
    }
    Ok(out)
}

/// One-hot (or soft) target over a closed question's classes.
pub fn target_dist(q: &Question, v: &Value) -> Option<Vec<f32>> {
    let one = Map::from_iter([(q.name.clone(), v.clone())]);
    let args = task::target_arguments(std::slice::from_ref(q), &one, &task::render(&Value::Null))?;
    let v = &args[&q.name];
    let k = q.kind.class_names().len();
    let i = match &q.kind {
        Kind::Noul { .. } => (!v.as_bool()?) as usize,
        Kind::Choice { options } => options.iter().position(|o| Some(o.0.as_str()) == v.as_str())?,
        Kind::Score { levels } => task::score_values(levels).iter().position(|x| Some(x.as_str()) == v.as_str())?,
        Kind::Spans { .. } => return None,
    };
    let mut t = vec![0f32; k];
    t[i] = 1.0;
    Some(t)
}

#[cfg(not(target_arch = "wasm32"))]
fn web_time() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// No clock in the core crate on wasm32: the caller times training (`seconds` is 0).
#[cfg(target_arch = "wasm32")]
fn web_time() -> f64 {
    0.0
}
