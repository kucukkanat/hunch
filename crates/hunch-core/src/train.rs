//! Training heads on a frozen encoder, plus evaluation.
//!
//! The encoder runs once per example; heads then train on cached features, which is why
//! training is fast enough for a browser tab.

use crate::api::{Kind, Question};
use crate::bert::tensor2;
use crate::bundle::TaskRecord;
use crate::error::{HunchError, Result};
use crate::heads::{candidates, ChoiceHead, SpanHead};
use crate::metrics;
use crate::model::{span_index, Features, Model, QHead};
use crate::util::Rng;

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// One labeled example: a state plus answers for some (or all) questions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Example {
    pub state: Value,
    #[serde(default)]
    pub answers: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainOptions {
    /// `head` trains question heads on a frozen encoder.
    pub method: String,
    pub epochs: usize,
    pub lr: f64,
    pub batch_size: usize,
    /// Fraction held out for validation metrics.
    pub validation: f32,
    pub seed: u64,
    pub weight_decay: f32,
    /// Positive-class weight for span BCE (spans are sparse).
    pub span_pos_weight: f32,
    /// Minibatch size for span heads.
    pub span_batch_size: usize,
    /// Epochs for span heads (default: `epochs`).
    pub span_epochs: Option<usize>,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            method: "head".into(),
            epochs: 30,
            lr: 5e-3,
            batch_size: 32,
            validation: 0.2,
            seed: 42,
            weight_decay: 1e-3,
            span_pos_weight: 4.0,
            span_batch_size: 8,
            span_epochs: Some(12),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Progress {
    pub question: String,
    pub epoch: usize,
    pub epochs: usize,
    pub loss: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub task: String,
    pub train_examples: usize,
    pub validation_examples: usize,
    /// Validation metrics per question after training.
    pub metrics: Map<String, Value>,
    /// Validation metrics per question before training (zero-shot baseline).
    pub zero_shot: Map<String, Value>,
    pub history: Vec<Progress>,
}

// ---------------------------------------------------------------------------------------------
// Label parsing
// ---------------------------------------------------------------------------------------------

/// Parse a label for a choice-like question into a target distribution.
pub fn choice_target(q: &Question, v: &Value) -> Option<Vec<f32>> {
    let classes = q.kind.class_names();
    let k = classes.len();
    let one_hot = |i: usize| {
        let mut t = vec![0f32; k];
        t[i] = 1.0;
        t
    };
    // Answer-shaped objects (teacher output, feedback corrections).
    if let Some(o) = v.as_object() {
        if let Some(p) = o.get("probabilities").and_then(|p| p.as_object()) {
            let mut t: Vec<f32> = classes
                .iter()
                .map(|c| p.get(c).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32)
                .collect();
            let s: f32 = t.iter().sum();
            if s <= 0.0 {
                return None;
            }
            t.iter_mut().for_each(|x| *x /= s);
            return Some(t);
        }
        for key in ["noul", "choice", "score", "answer", "label", "value"] {
            if let Some(x) = o.get(key) {
                return choice_target(q, x);
            }
        }
        return None;
    }
    match &q.kind {
        Kind::Noul { .. } => {
            let p = match v {
                Value::Bool(b) => *b as u8 as f32,
                Value::Number(n) => n.as_f64()? as f32,
                Value::String(s) if s == "true" || s == "yes" => 1.0,
                Value::String(s) if s == "false" || s == "no" => 0.0,
                _ => return None,
            };
            Some(vec![p.clamp(0.0, 1.0), 1.0 - p.clamp(0.0, 1.0)])
        }
        Kind::Choice { .. } => classes
            .iter()
            .position(|c| Some(c.as_str()) == v.as_str())
            .map(one_hot),
        Kind::Score { levels } => match v {
            Value::Number(n) => {
                let x = (n.as_f64()? as f32).clamp(0.0, (k - 1) as f32);
                let lo = x.floor() as usize;
                let hi = (lo + 1).min(k - 1);
                let mut t = vec![0f32; k];
                t[lo] += 1.0 - (x - lo as f32);
                t[hi] += x - lo as f32;
                Some(t)
            }
            Value::String(s) => levels
                .iter()
                .position(|l| l == s)
                .or_else(|| s.parse::<usize>().ok().filter(|i| *i < k))
                .map(one_hot),
            _ => None,
        },
        Kind::Spans { .. } => None,
    }
}

/// Gold spans for one example as `(word_i, word_j, label_idx)`.
pub fn span_targets(
    q: &Question,
    v: &Value,
    f: &Features,
    max_width: usize,
) -> Vec<(usize, usize, usize)> {
    let Kind::Spans { labels, .. } = &q.kind else {
        return vec![];
    };
    let items = match v {
        Value::Array(a) => a.clone(),
        Value::Object(o) => o
            .get("spans")
            .and_then(|s| s.as_array())
            .cloned()
            .unwrap_or_default(),
        _ => vec![],
    };
    let mut out = Vec::new();
    for it in items {
        let Some(label) = it.get("label").and_then(|l| l.as_str()) else {
            continue;
        };
        let Some(li) = labels.iter().position(|l| l.0 == label) else {
            continue;
        };
        let path = it.get("path").and_then(|p| p.as_str());
        let segs: Vec<_> = f
            .rendered
            .segments
            .iter()
            .filter(|s| path.is_none() || s.path.as_deref() == path)
            .collect();
        let mut range = None;
        if let (Some(s), Some(e)) = (
            it.get("start").and_then(|x| x.as_u64()),
            it.get("end").and_then(|x| x.as_u64()),
        ) {
            if let Some(seg) = segs.first() {
                let u = crate::util::char_to_utf16(&seg.text);
                let cs = u.iter().position(|x| *x as u64 >= s);
                let ce = u.iter().position(|x| *x as u64 >= e);
                if let (Some(cs), Some(ce)) = (cs, ce) {
                    range = Some((seg.start + cs, seg.start + ce));
                }
            }
        } else if let Some(text) = it.get("text").and_then(|t| t.as_str()) {
            for seg in &segs {
                let found = seg
                    .text
                    .find(text)
                    .or_else(|| seg.text.to_lowercase().find(&text.to_lowercase()));
                if let Some(b) = found {
                    let cs = seg.text[..b].chars().count();
                    range = Some((seg.start + cs, seg.start + cs + text.chars().count()));
                    break;
                }
            }
        }
        let Some((cs, ce)) = range else { continue };
        let i = f.words.iter().position(|w| w.end > cs && w.start < ce);
        let j = f.words.iter().rposition(|w| w.end > cs && w.start < ce);
        if let (Some(i), Some(j)) = (i, j) {
            if j - i < max_width {
                out.push((i, j, li));
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Training loops
// ---------------------------------------------------------------------------------------------

fn split(n: usize, validation: f32, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut idx: Vec<usize> = (0..n).collect();
    Rng::new(seed).shuffle(&mut idx);
    let nv = ((n as f32) * validation).round() as usize;
    let nv = if n >= 5 { nv.min(n - 2) } else { 0 };
    let val = idx[..nv].to_vec();
    let train = idx[nv..].to_vec();
    (train, val)
}

/// Train a choice-like head starting from `init`. Returns the trained head on the model device.
pub fn train_choice_head(
    model: &Model,
    init: &ChoiceHead,
    pooled: &[&[f32]],
    targets: &[Vec<f32>],
    opts: &TrainOptions,
    qname: &str,
    progress: &mut dyn FnMut(&Progress),
    history: &mut Vec<Progress>,
) -> ChoiceHead {
    let dev = model.device().clone().autodiff();
    let mut head = init.to_plain(&dev);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(opts.weight_decay)
        .init();
    let d = model.dim();
    let k = targets[0].len();
    let mut rng = Rng::new(opts.seed);
    let mut order: Vec<usize> = (0..pooled.len()).collect();
    for epoch in 0..opts.epochs {
        rng.shuffle(&mut order);
        let mut total = 0f32;
        let mut nb = 0;
        for chunk in order.chunks(opts.batch_size.max(1)) {
            let x: Vec<f32> = chunk
                .iter()
                .flat_map(|i| pooled[*i].iter().copied())
                .collect();
            let t: Vec<f32> = chunk
                .iter()
                .flat_map(|i| targets[*i].iter().copied())
                .collect();
            let x = tensor2(&dev, &[chunk.len(), d], &x);
            let t = tensor2(&dev, &[chunk.len(), k], &t);
            let logp = log_softmax(head.forward(x), 1);
            let loss = (t * logp).sum_dim(1).neg().mean();
            total += loss.clone().into_scalar::<f32>();
            nb += 1;
            let grads = GradientsParams::from_grads(loss.backward(), &head);
            head = optim.step(opts.lr, head, grads);
        }
        let p = Progress {
            question: qname.to_string(),
            epoch: epoch + 1,
            epochs: opts.epochs,
            loss: total / nb.max(1) as f32,
        };
        progress(&p);
        history.push(p);
    }
    head.to_plain(model.device())
}

/// One span-training example: features, the ids of its candidate labels in a shared label
/// table, and gold `(i, j, k)` spans where `k` indexes `label_ids`.
pub struct SpanItem<'a> {
    pub features: &'a Features,
    pub label_ids: Vec<usize>,
    pub gold: Vec<(usize, usize, usize)>,
}

/// Train a span head. Each minibatch is one vectorized forward pass: candidates from all items
/// are scored against the union of their labels, and a mask keeps each item to its own labels.
pub fn train_span_head(
    model: &Model,
    init: &SpanHead,
    items: &[SpanItem],
    label_table: &[Vec<f32>],
    max_width: usize,
    opts: &TrainOptions,
    qname: &str,
    progress: &mut dyn FnMut(&Progress),
    history: &mut Vec<Progress>,
) -> SpanHead {
    let dev = model.device().clone().autodiff();
    let mut head = init.copy_to(&dev);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(opts.weight_decay)
        .init();
    let d = model.dim();
    let mut rng = Rng::new(opts.seed);
    let mut order: Vec<usize> = (0..items.len())
        .filter(|i| !items[*i].features.words.is_empty())
        .collect();
    let pw = opts.span_pos_weight;
    let epochs = opts.span_epochs.unwrap_or(opts.epochs);
    for epoch in 0..epochs {
        rng.shuffle(&mut order);
        let mut total = 0f32;
        let mut nb = 0;
        for chunk in order.chunks(opts.span_batch_size.max(1)) {
            let mut union: Vec<usize> = chunk
                .iter()
                .flat_map(|i| items[*i].label_ids.iter().copied())
                .collect();
            union.sort_unstable();
            union.dedup();
            let nu = union.len();
            if nu == 0 {
                continue;
            }
            let (mut ws, mut we, mut ci, mut cj, mut w, mut target, mut mask) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let mut nwords = 0;
            for &ix in chunk {
                let it = &items[ix];
                let cands = candidates(it.features.words.len(), max_width);
                let (a, b, c) = span_index(&cands, nwords);
                nwords += it.features.words.len();
                ws.extend_from_slice(&it.features.word_start);
                we.extend_from_slice(&it.features.word_end);
                ci.extend(a);
                cj.extend(b);
                w.extend(c);
                let cols: Vec<usize> = it
                    .label_ids
                    .iter()
                    .map(|l| union.binary_search(l).unwrap())
                    .collect();
                let mut row_mask = vec![0f32; nu];
                for c in &cols {
                    row_mask[*c] = 1.0;
                }
                let base = target.len();
                target.resize(base + cands.len() * nu, 0f32);
                for (gi, gj, gk) in &it.gold {
                    if let Some(ci) = cands.iter().position(|c| c == &(*gi, *gj)) {
                        target[base + ci * nu + cols[*gk]] = 1.0;
                    }
                }
                for _ in 0..cands.len() {
                    mask.extend_from_slice(&row_mask);
                }
            }
            let n = w.len();
            if n == 0 {
                continue;
            }
            let ws = tensor2(&dev, &[nwords, d], &ws);
            let we = tensor2(&dev, &[nwords, d], &we);
            let ci = Tensor::<1, Int>::from_data(TensorData::new(ci, [n]), &dev);
            let cj = Tensor::<1, Int>::from_data(TensorData::new(cj, [n]), &dev);
            let w = Tensor::<1, Int>::from_data(TensorData::new(w, [n]), &dev);
            let lab: Vec<f32> = union
                .iter()
                .flat_map(|l| label_table[*l].iter().copied())
                .collect();
            let lab = tensor2(&dev, &[nu, d], &lab);
            let logits = head.logits(head.span_reps(ws, we, ci, cj, w), head.label_reps(lab));
            let y = tensor2(&dev, &[n, nu], &target);
            let m = tensor2(&dev, &[n, nu], &mask);
            let msum: f32 = mask.iter().sum();
            // weighted BCE with logits: w_pos*y*softplus(-x) + (1-y)*softplus(x)
            let sp_pos = softplus_t(logits.clone().neg());
            let sp_neg = softplus_t(logits);
            let l = (y.clone() * sp_pos).mul_scalar(pw) + (y.neg().add_scalar(1.0)) * sp_neg;
            let loss = (l * m).sum().div_scalar(msum.max(1.0));
            total += loss.clone().into_scalar::<f32>();
            nb += 1;
            let grads = GradientsParams::from_grads(loss.backward(), &head);
            head = optim.step(opts.lr, head, grads);
        }
        let p = Progress {
            question: qname.to_string(),
            epoch: epoch + 1,
            epochs,
            loss: total / nb.max(1) as f32,
        };
        progress(&p);
        history.push(p);
    }
    head.copy_to(model.device())
}

fn softplus_t(x: Tensor<2>) -> Tensor<2> {
    // stable: max(x,0) + log1p(exp(-|x|))
    x.clone().clamp_min(0.0) + x.abs().neg().exp().log1p()
}

// ---------------------------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------------------------

/// Evaluate `questions` on labeled examples with whatever heads the model has (trained or
/// zero-shot). Returns metrics per question.
pub fn evaluate(
    model: &Model,
    questions: &Map<String, Value>,
    examples: &[Example],
    zero_shot_only: bool,
) -> Result<Map<String, Value>> {
    let qs: Vec<Question> = questions
        .iter()
        .map(|(k, v)| Question::parse(k, v))
        .collect::<Result<_>>()?;
    let need_words = qs.iter().any(|q| matches!(q.kind, Kind::Spans { .. }));
    let states: Vec<Value> = examples.iter().map(|e| e.state.clone()).collect();
    let feats = model.featurize(&states, need_words);
    let refs: Vec<&Features> = feats.iter().collect();
    eval_on(model, &qs, examples, &refs, zero_shot_only, None)
}

fn eval_on(
    model: &Model,
    qs: &[Question],
    examples: &[Example],
    feats: &[&Features],
    zero_shot_only: bool,
    trained: Option<&BTreeMap<String, (Question, QHead)>>,
) -> Result<Map<String, Value>> {
    let max_w = model
        .header
        .span_head
        .as_ref()
        .map(|s| s.max_width)
        .unwrap_or(8);
    let mut out = Map::new();
    for q in qs {
        let head_ref: Option<&QHead> = if zero_shot_only {
            None
        } else if let Some(t) = trained {
            t.get(&q.name).map(|x| &x.1)
        } else {
            model.trained_head(q, None).map(|x| x.1)
        };
        match &q.kind {
            Kind::Spans { labels, threshold } => {
                let (head, lab) = match head_ref {
                    Some(QHead::Spans { head, labels }) => (head, labels.clone()),
                    _ => match model.span_head() {
                        Some(h) => (h, model.embed_texts(&q.class_texts())),
                        None => continue,
                    },
                };
                let mut pred = Vec::new();
                let mut gold = Vec::new();
                let mut n = 0;
                for (ei, (ex, f)) in examples.iter().zip(feats).enumerate() {
                    let Some(v) = ex.answers.get(&q.name) else {
                        continue;
                    };
                    n += 1;
                    for (i, j, l) in span_targets(q, v, f, max_w) {
                        gold.push((ei, i, j, l));
                    }
                    let scored = model.span_scores(head, &lab, f, *threshold);
                    let names: Vec<String> = labels.iter().map(|l| l.0.clone()).collect();
                    // decode greedily, then map back to word indices
                    let mut s = scored;
                    s.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
                    let mut taken = vec![false; f.words.len()];
                    for (i, j, l, _) in s {
                        if (i..=j).any(|w| taken[w]) {
                            continue;
                        }
                        (i..=j).for_each(|w| taken[w] = true);
                        pred.push((ei, i, j, l));
                    }
                    let _ = names;
                }
                out.insert(q.name.clone(), metrics::spans(&pred, &gold, n));
            }
            _ => {
                let zs;
                let head = match head_ref {
                    Some(QHead::Choice(h)) => h,
                    _ => {
                        zs = model.zero_shot_head(q);
                        &zs
                    }
                };
                let mut pooled = Vec::new();
                let mut targets = Vec::new();
                for (ex, f) in examples.iter().zip(feats) {
                    if let Some(t) = ex.answers.get(&q.name).and_then(|v| choice_target(q, v)) {
                        pooled.push(f.pooled.as_slice());
                        targets.push(t);
                    }
                }
                let probs = model.choice_probs(head, &pooled);
                let ordinal = matches!(q.kind, Kind::Score { .. });
                out.insert(
                    q.name.clone(),
                    metrics::classification(&probs, &targets, &q.kind.class_names(), ordinal),
                );
            }
        }
    }
    Ok(out)
}

/// Train every question of a task and install it into the model.
pub fn train_task(
    model: &mut Model,
    task: &str,
    questions: &Map<String, Value>,
    examples: &[Example],
    opts: &TrainOptions,
    progress: &mut dyn FnMut(&Progress),
) -> Result<TrainReport> {
    if opts.method != "head" {
        return Err(HunchError::NotImplemented(format!(
            "training method `{}` (available: head)",
            opts.method
        )));
    }
    if examples.is_empty() {
        return Err(HunchError::Training("no examples".into()));
    }
    let qs: Vec<Question> = questions
        .iter()
        .map(|(k, v)| Question::parse(k, v))
        .collect::<Result<_>>()?;
    let need_words = qs.iter().any(|q| matches!(q.kind, Kind::Spans { .. }));
    let states: Vec<Value> = examples.iter().map(|e| e.state.clone()).collect();
    let feats = model.featurize_with(&states, need_words, &mut |done, total| {
        progress(&Progress {
            question: "(encoding)".into(),
            epoch: done,
            epochs: total,
            loss: 0.0,
        });
    });
    let (tr, va) = split(examples.len(), opts.validation, opts.seed);
    let max_w = model
        .header
        .span_head
        .as_ref()
        .map(|s| s.max_width)
        .unwrap_or(8);
    let mut history = Vec::new();
    let mut heads = BTreeMap::new();

    for q in &qs {
        match &q.kind {
            Kind::Spans { .. } => {
                let labels = model.embed_texts(&q.class_texts());
                let init = match model.span_head() {
                    Some(h) => h.copy_to(model.device()),
                    None => SpanHead::new(model.dim(), 256, max_w, model.device(), opts.seed),
                };
                let items: Vec<SpanItem> = tr
                    .iter()
                    .filter_map(|i| {
                        let v = examples[*i].answers.get(&q.name)?;
                        Some(SpanItem {
                            features: &feats[*i],
                            label_ids: (0..labels.len()).collect(),
                            gold: span_targets(q, v, &feats[*i], max_w),
                        })
                    })
                    .collect();
                if items.is_empty() {
                    continue;
                }
                let head = train_span_head(
                    model,
                    &init,
                    &items,
                    &labels,
                    max_w,
                    opts,
                    &q.name,
                    progress,
                    &mut history,
                );
                heads.insert(q.name.clone(), (q.clone(), QHead::Spans { head, labels }));
            }
            _ => {
                let mut pooled = Vec::new();
                let mut targets = Vec::new();
                for i in &tr {
                    if let Some(t) = examples[*i]
                        .answers
                        .get(&q.name)
                        .and_then(|v| choice_target(q, v))
                    {
                        pooled.push(feats[*i].pooled.as_slice());
                        targets.push(t);
                    }
                }
                if pooled.is_empty() {
                    continue;
                }
                let init = model.zero_shot_head(q);
                let head = train_choice_head(
                    model,
                    &init,
                    &pooled,
                    &targets,
                    opts,
                    &q.name,
                    progress,
                    &mut history,
                );
                heads.insert(q.name.clone(), (q.clone(), QHead::Choice(head)));
            }
        }
    }
    if heads.is_empty() {
        return Err(HunchError::Training(
            "no labels matched any question".into(),
        ));
    }

    let eval_idx = if va.is_empty() { &tr } else { &va };
    let ev_ex: Vec<Example> = eval_idx.iter().map(|i| examples[*i].clone()).collect();
    let ev_f: Vec<&Features> = eval_idx.iter().map(|i| &feats[*i]).collect();
    let trained_qs: Vec<Question> = qs
        .iter()
        .filter(|q| heads.contains_key(&q.name))
        .cloned()
        .collect();
    let metrics = eval_on(model, &trained_qs, &ev_ex, &ev_f, false, Some(&heads))?;
    let zero_shot = eval_on(model, &trained_qs, &ev_ex, &ev_f, true, None)?;

    let record = TaskRecord {
        questions: trained_qs
            .iter()
            .map(|q| (q.name.clone(), questions[&q.name].clone()))
            .collect(),
        metrics: metrics.clone(),
        examples: tr.len(),
        method: opts.method.clone(),
    };
    model.install_task(task, record, heads);
    Ok(TrainReport {
        task: task.to_string(),
        train_examples: tr.len(),
        validation_examples: va.len(),
        metrics,
        zero_shot,
        history,
    })
}

/// Pre-train the generic span head used for zero-shot extraction.
/// Each example: `state` is the text, `answers["spans"]` a list of `{label, start, end}` and
/// `answers["labels"]` the label set to score against (positives + negatives).
pub fn pretrain_span_head(
    model: &mut Model,
    examples: &[Example],
    hidden: usize,
    max_width: usize,
    opts: &TrainOptions,
    progress: &mut dyn FnMut(&Progress),
) -> Result<Value> {
    let states: Vec<Value> = examples.iter().map(|e| e.state.clone()).collect();
    let feats = model.featurize(&states, true);
    let mut label_sets: Vec<Vec<String>> = Vec::new();
    for e in examples {
        let ls: Vec<String> = e
            .answers
            .get("labels")
            .and_then(|l| l.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        label_sets.push(ls);
    }
    let all: Vec<String> = {
        let mut s: Vec<String> = label_sets.iter().flatten().cloned().collect();
        s.sort();
        s.dedup();
        s
    };
    let vecs = model.embed_texts(&all.iter().map(|l| l.replace('_', " ")).collect::<Vec<_>>());
    let id_of: std::collections::HashMap<&str, usize> = all
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let (tr, va) = split(examples.len(), opts.validation, opts.seed);
    let mk = |idx: &[usize]| -> Vec<SpanItem> {
        idx.iter()
            .filter(|i| !label_sets[**i].is_empty())
            .map(|i| {
                let q = Question {
                    name: "spans".into(),
                    instructions: String::new(),
                    kind: Kind::Spans {
                        labels: label_sets[*i]
                            .iter()
                            .map(|l| (l.clone(), String::new()))
                            .collect(),
                        threshold: 0.5,
                    },
                };
                let gold = span_targets(
                    &q,
                    examples[*i].answers.get("spans").unwrap_or(&Value::Null),
                    &feats[*i],
                    max_width,
                );
                SpanItem {
                    features: &feats[*i],
                    label_ids: label_sets[*i].iter().map(|l| id_of[l.as_str()]).collect(),
                    gold,
                }
            })
            .collect()
    };
    let train_items = mk(&tr);
    let val_items = mk(&va);
    let init = SpanHead::new(model.dim(), hidden, max_width, model.device(), opts.seed);
    let mut hist = Vec::new();
    let head = train_span_head(
        model,
        &init,
        &train_items,
        &vecs,
        max_width,
        opts,
        "spans",
        progress,
        &mut hist,
    );
    // validation F1
    let mut pred = Vec::new();
    let mut gold = Vec::new();
    for (k, it) in val_items.iter().enumerate() {
        for g in &it.gold {
            gold.push((k, g.0, g.1, g.2));
        }
        let labs: Vec<Vec<f32>> = it.label_ids.iter().map(|l| vecs[*l].clone()).collect();
        let mut s = model.span_scores(&head, &labs, it.features, 0.5);
        s.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
        let mut taken = vec![false; it.features.words.len()];
        for (i, j, l, _) in s {
            if (i..=j).any(|w| taken[w]) {
                continue;
            }
            (i..=j).for_each(|w| taken[w] = true);
            pred.push((k, i, j, l));
        }
    }
    let m = metrics::spans(&pred, &gold, val_items.len());
    model.install_span_head(head, max_width);
    Ok(json!({"validation": m, "train_items": train_items.len(), "history": hist}))
}
