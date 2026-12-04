//! `Model`: load a bundle, answer decision requests, manage trained tasks.

use crate::api::*;
use crate::bert::{l2_normalize, pool, tensor2, Batch, Bert};
use crate::bundle::{Bundle, Header, Quant, TaskRecord};
use crate::error::{HunchError, Result};
use crate::heads::{candidates, ChoiceHead, Export, SpanHead};
use crate::tokenizer::{Tokenizer, Word};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, softmax};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// A trained head for one question.
#[derive(Debug)]
pub enum QHead {
    Choice(ChoiceHead),
    Spans {
        head: SpanHead,
        labels: Vec<Vec<f32>>,
    },
}

#[derive(Debug)]
pub struct LoadedTask {
    pub record: TaskRecord,
    pub heads: BTreeMap<String, (Question, QHead)>,
}

/// Encoder outputs for one state.
#[derive(Debug, Clone)]
pub struct Features {
    pub rendered: RenderedState,
    /// L2-normalized pooled embedding.
    pub pooled: Vec<f32>,
    pub words: Vec<Word>,
    /// `[n_words * d]` first-subtoken vectors.
    pub word_start: Vec<f32>,
    /// `[n_words * d]` last-subtoken vectors.
    pub word_end: Vec<f32>,
    pub tokens: usize,
    pub truncated: bool,
}

pub struct Model {
    pub header: Header,
    pub tokenizer: Tokenizer,
    pub(crate) encoder: Bert,
    pub(crate) span_head: Option<SpanHead>,
    pub(crate) tasks: BTreeMap<String, LoadedTask>,
    pub(crate) device: Device,
    raw: Vec<u8>,
    cache: Mutex<HashMap<String, Vec<f32>>>,
    counter: Mutex<u64>,
    /// Random per-load salt so decision ids are unique across processes and restarts.
    salt: u64,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("name", &self.header.name)
            .field("tier", &self.header.tier)
            .finish()
    }
}

pub fn default_device() -> Device {
    Device::flex()
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_on(bytes, default_device())
    }

    /// Load from a file path or a model name. Names (no path separator, no `.hunch` suffix)
    /// resolve to `$HUNCH_HOME/<name>.hunch`, default `~/.cache/hunch`. Never downloads.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(name_or_path: &str) -> Result<Self> {
        let path = resolve_model_path(name_or_path);
        let bytes = std::fs::read(&path).map_err(|e| {
            HunchError::Io(format!(
                "model not found at {} ({e}); download it once, Hunch never fetches models itself",
                path.display()
            ))
        })?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes_on(bytes: &[u8], device: Device) -> Result<Self> {
        let bundle = Bundle::from_bytes(bytes)?;
        Self::from_bundle(bundle, bytes.to_vec(), device)
    }

    pub fn from_bundle(bundle: Bundle, raw: Vec<u8>, device: Device) -> Result<Self> {
        let header = bundle.header.clone();
        let tokenizer = Tokenizer::from_vocab_text(&bundle.vocab_text()?, header.lowercase);
        let encoder = Bert::load(&bundle, &header.encoder, &device)?;
        let span_head = if header.span_head.is_some() {
            Some(SpanHead::load(&bundle, "span_head", &device)?)
        } else {
            None
        };
        let mut tasks = BTreeMap::new();
        for (tname, rec) in &header.tasks {
            let mut heads = BTreeMap::new();
            for (qname, qdef) in &rec.questions {
                let q = Question::parse(qname, qdef)?;
                let prefix = format!("task.{tname}.{qname}");
                let h = match q.kind {
                    Kind::Spans { .. } => {
                        let head = SpanHead::load(&bundle, &prefix, &device)?;
                        let (s, d) = bundle.get(&format!("{prefix}.labels"))?;
                        let labels = d.chunks(s[1]).map(|c| c.to_vec()).collect();
                        QHead::Spans { head, labels }
                    }
                    _ => QHead::Choice(ChoiceHead::load(&bundle, &prefix, &device)?),
                };
                heads.insert(qname.clone(), (q, h));
            }
            tasks.insert(
                tname.clone(),
                LoadedTask {
                    record: rec.clone(),
                    heads,
                },
            );
        }
        let mut seed = [0u8; 8];
        let salt = if getrandom::fill(&mut seed).is_ok() {
            u64::from_le_bytes(seed)
        } else {
            crate::util::fnv1a(&raw[..raw.len().min(4096)])
        };
        Ok(Self {
            salt,
            header,
            tokenizer,
            encoder,
            span_head,
            tasks,
            device,
            raw,
            cache: Mutex::new(HashMap::new()),
            counter: Mutex::new(0),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dim(&self) -> usize {
        self.header.encoder.hidden
    }

    pub fn task_names(&self) -> Vec<String> {
        self.tasks.keys().cloned().collect()
    }

    pub fn task(&self, name: &str) -> Option<&LoadedTask> {
        self.tasks.get(name)
    }

    pub fn remove_task(&mut self, name: &str) -> bool {
        self.header.tasks.remove(name);
        self.tasks.remove(name).is_some()
    }

    fn run_encoder(&self, encs: &[Vec<u32>]) -> (Tensor<3>, Tensor<2>) {
        let max_len = encs.iter().map(|e| e.len()).max().unwrap_or(2);
        let batch = Batch {
            ids: encs.to_vec(),
            max_len,
        };
        self.encoder.forward(&batch, &self.device)
    }

    /// Embed short texts (labels, criteria). Normalized, cached.
    pub fn embed_texts(&self, texts: &[String]) -> Vec<Vec<f32>> {
        let mut out: Vec<Option<Vec<f32>>> = {
            let c = self.cache.lock().unwrap();
            texts.iter().map(|t| c.get(t).cloned()).collect()
        };
        let missing: Vec<usize> = (0..texts.len()).filter(|i| out[*i].is_none()).collect();
        let d = self.dim();
        for chunk in missing.chunks(32) {
            let encs: Vec<Vec<u32>> = chunk
                .iter()
                .map(|i| self.tokenizer.encode(&texts[*i], 128).ids)
                .collect();
            let (h, keep) = self.run_encoder(&encs);
            let pooled = l2_normalize(pool(h, keep, &self.header.encoder.pooling));
            let data = pooled.into_data().try_to_vec::<f32>().unwrap();
            let mut c = self.cache.lock().unwrap();
            for (k, i) in chunk.iter().enumerate() {
                let v = data[k * d..(k + 1) * d].to_vec();
                c.insert(texts[*i].clone(), v.clone());
                out[*i] = Some(v);
            }
        }
        out.into_iter().map(|v| v.unwrap()).collect()
    }

    /// Run the encoder over states. `words` also extracts per-word vectors (for spans).
    pub fn featurize(&self, states: &[Value], words: bool) -> Vec<Features> {
        self.featurize_with(states, words, &mut |_, _| {})
    }

    /// [`Model::featurize`] with a `(done, total)` callback after each batch.
    pub fn featurize_with(
        &self,
        states: &[Value],
        words: bool,
        on_batch: &mut dyn FnMut(usize, usize),
    ) -> Vec<Features> {
        let max_len = self.header.encoder.max_len;
        let d = self.dim();
        let rendered: Vec<RenderedState> = states.iter().map(render_state).collect();
        let encs: Vec<_> = rendered
            .iter()
            .map(|r| self.tokenizer.encode(&r.text, max_len))
            .collect();
        let mut order: Vec<usize> = (0..states.len()).collect();
        order.sort_by_key(|i| encs[*i].ids.len());
        let mut out: Vec<Option<Features>> = vec![None; states.len()];
        // Keep batches to roughly 4k tokens.
        let mut start = 0;
        while start < order.len() {
            let longest = encs[order[(start + 15).min(order.len() - 1)]]
                .ids
                .len()
                .max(1);
            let bs = (4096 / longest).clamp(1, 16);
            let idx: Vec<usize> = order[start..(start + bs).min(order.len())].to_vec();
            start += idx.len();
            on_batch(start, order.len());
            let ids: Vec<Vec<u32>> = idx.iter().map(|i| encs[*i].ids.clone()).collect();
            let (h, keep) = self.run_encoder(&ids);
            let l = h.dims()[1];
            let pooled = l2_normalize(pool(h.clone(), keep, &self.header.encoder.pooling))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let hidden = if words {
                Some(h.into_data().try_to_vec::<f32>().unwrap())
            } else {
                None
            };
            for (k, &i) in idx.iter().enumerate() {
                let e = &encs[i];
                let (mut ws, mut we) = (Vec::new(), Vec::new());
                if let Some(hd) = &hidden {
                    let base = k * l * d;
                    for (&f, &la) in e.word_first_token.iter().zip(&e.word_last_token) {
                        ws.extend_from_slice(&hd[base + f * d..base + (f + 1) * d]);
                        we.extend_from_slice(&hd[base + la * d..base + (la + 1) * d]);
                    }
                }
                out[i] = Some(Features {
                    rendered: rendered[i].clone(),
                    pooled: pooled[k * d..(k + 1) * d].to_vec(),
                    words: e.words.clone(),
                    word_start: ws,
                    word_end: we,
                    tokens: e.ids.len(),
                    truncated: e.truncated,
                });
            }
        }
        out.into_iter().map(|f| f.unwrap()).collect()
    }

    /// Zero-shot head for a choice-like question.
    pub fn zero_shot_head(&self, q: &Question) -> ChoiceHead {
        let protos = self.embed_texts(&q.class_texts());
        let scale = match q.kind {
            Kind::Noul { .. } => self.header.zero_shot.noul_scale,
            _ => self.header.zero_shot.scale,
        };
        ChoiceHead::zero_shot(&protos, scale, &self.device)
    }

    /// Find the trained head for a question, if any.
    pub fn trained_head(&self, q: &Question, pinned: Option<&str>) -> Option<(&str, &QHead)> {
        let sig = q.signature();
        for (tname, t) in &self.tasks {
            if pinned.is_some_and(|p| p != tname) {
                continue;
            }
            if let Some((tq, h)) = t.heads.get(&q.name) {
                if tq.signature() == sig {
                    return Some((tname.as_str(), h));
                }
            }
        }
        None
    }

    /// Class probabilities for a choice-like head over a batch of pooled vectors.
    pub fn choice_probs(&self, head: &ChoiceHead, pooled: &[&[f32]]) -> Vec<Vec<f32>> {
        let d = self.dim();
        let flat: Vec<f32> = pooled.iter().flat_map(|p| p.iter().copied()).collect();
        let q = tensor2(&self.device, &[pooled.len(), d], &flat);
        let probs = softmax(head.forward(q), 1);
        let k = probs.dims()[1];
        probs
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
            .chunks(k)
            .map(|c| c.to_vec())
            .collect()
    }

    /// Score every candidate span. Returns `(word_i, word_j, label_idx, prob)` above `threshold`.
    pub fn span_scores(
        &self,
        head: &SpanHead,
        labels: &[Vec<f32>],
        f: &Features,
        threshold: f32,
    ) -> Vec<(usize, usize, usize, f32)> {
        let n = f.words.len();
        if n == 0 || labels.is_empty() {
            return vec![];
        }
        let d = self.dim();
        let max_w = self
            .header
            .span_head
            .as_ref()
            .map(|s| s.max_width)
            .unwrap_or(8);
        let cands = candidates(n, max_w);
        let dev = &self.device;
        let (ci, cj, widths) = span_index(&cands, 0);
        let nc = cands.len();
        let ws = tensor2(dev, &[n, d], &f.word_start);
        let we = tensor2(dev, &[n, d], &f.word_end);
        let ci = Tensor::<1, Int>::from_data(TensorData::new(ci, [nc]), dev);
        let cj = Tensor::<1, Int>::from_data(TensorData::new(cj, [nc]), dev);
        let widths = Tensor::<1, Int>::from_data(TensorData::new(widths, [nc]), dev);
        let lab_flat: Vec<f32> = labels.iter().flatten().copied().collect();
        let lab = tensor2(dev, &[labels.len(), d], &lab_flat);
        let probs =
            sigmoid(head.logits(head.span_reps(ws, we, ci, cj, widths), head.label_reps(lab)));
        let p = probs.into_data().try_to_vec::<f32>().unwrap();
        let nl = labels.len();
        let mut out = Vec::new();
        for (ci, (i, j)) in cands.iter().enumerate() {
            for li in 0..nl {
                let pr = p[ci * nl + li];
                if pr >= threshold {
                    out.push((*i, *j, li, pr));
                }
            }
        }
        out
    }

    /// Greedy flat decoding + mapping word spans back to state paths and UTF-16 offsets.
    pub fn decode_spans(
        &self,
        f: &Features,
        mut scored: Vec<(usize, usize, usize, f32)>,
        label_names: &[String],
    ) -> Vec<Span> {
        scored.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
        let mut taken = vec![false; f.words.len()];
        let mut spans = Vec::new();
        for (i, j, li, p) in scored {
            if (i..=j).any(|w| taken[w]) {
                continue;
            }
            let (cs, ce) = (f.words[i].start, f.words[j].end);
            let Some(seg) = f
                .rendered
                .segments
                .iter()
                .find(|s| s.start <= cs && ce <= s.end)
            else {
                continue;
            };
            for t in taken.iter_mut().take(j + 1).skip(i) {
                *t = true;
            }
            let local: Vec<char> = seg.text.chars().collect();
            let (ls, le) = (cs - seg.start, ce - seg.start);
            let u16map = crate::util::char_to_utf16(&seg.text);
            spans.push(Span {
                label: label_names[li].clone(),
                text: local[ls..le].iter().collect(),
                start: u16map[ls],
                end: u16map[le],
                probability: r4d(p),
                path: seg.path.clone(),
            });
        }
        spans.sort_by_key(|s| (s.path.clone(), s.start));
        spans
    }

    fn next_id(&self) -> String {
        let mut c = self.counter.lock().unwrap();
        *c += 1;
        let h =
            crate::util::fnv1a(format!("{}:{}:{}", self.header.base_id, self.salt, *c).as_bytes());
        format!("dec-{:016x}", h)
    }

    /// Answer a Jev-compatible decision request.
    pub fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse> {
        Ok(self
            .decide_batch(std::slice::from_ref(&req.state), req)?
            .remove(0))
    }

    /// Answer the same questions for many states (one encoder pass per batch).
    pub fn decide_batch(
        &self,
        states: &[Value],
        req: &DecisionRequest,
    ) -> Result<Vec<DecisionResponse>> {
        if let Some(a) = &req.assets {
            if a.as_object().is_some_and(|o| !o.is_empty())
                || a.as_array().is_some_and(|o| !o.is_empty())
            {
                return Err(HunchError::NotImplemented(
                    "image assets; Hunch is text-only".into(),
                ));
            }
        }
        if req.questions.is_empty() {
            return Err(HunchError::invalid("`questions` must not be empty"));
        }
        let questions: Vec<Question> = req
            .questions
            .iter()
            .map(|(k, v)| Question::parse(k, v))
            .collect::<Result<_>>()?;
        let strict = req.strict.unwrap_or(false);
        let pinned = req.task.as_deref();
        if let Some(p) = pinned {
            if !self.tasks.contains_key(p) {
                return Err(HunchError::invalid(format!("unknown task `{p}`")));
            }
        }
        let need_words = questions
            .iter()
            .any(|q| matches!(q.kind, Kind::Spans { .. }));
        let feats = self.featurize(states, need_words);

        let mut answers: Vec<Map<String, Value>> = vec![Map::new(); states.len()];
        let mut warnings: Vec<Warning> = Vec::new();
        for q in &questions {
            let trained = self.trained_head(q, pinned);
            if trained.is_none() && !self.tasks.is_empty() {
                if strict {
                    return Err(HunchError::ZeroShotFallback(q.name.clone()));
                }
                warnings.push(Warning {
                    code: "ZERO_SHOT_FALLBACK".into(),
                    question: Some(q.name.clone()),
                    message: format!(
                        "`{}` is not part of a trained task; answered zero-shot",
                        q.name
                    ),
                });
            }
            match &q.kind {
                Kind::Spans { labels, threshold } => {
                    let names: Vec<String> = labels.iter().map(|l| l.0.clone()).collect();
                    let (head, lab_vecs) = match trained {
                        Some((_, QHead::Spans { head, labels })) => (head, labels.clone()),
                        _ => {
                            let Some(h) = &self.span_head else {
                                warnings.push(Warning {
                                    code: "NO_SPAN_HEAD".into(),
                                    question: Some(q.name.clone()),
                                    message: format!("model `{}` has no generic span head; train this question to extract spans", self.header.name),
                                });
                                for a in answers.iter_mut() {
                                    a.insert(
                                        q.name.clone(),
                                        serde_json::to_value(Answer::Spans { spans: vec![] })?,
                                    );
                                }
                                continue;
                            };
                            (h, self.embed_texts(&q.class_texts()))
                        }
                    };
                    for (k, f) in feats.iter().enumerate() {
                        let scored = self.span_scores(head, &lab_vecs, f, *threshold);
                        let spans = self.decode_spans(f, scored, &names);
                        answers[k].insert(
                            q.name.clone(),
                            serde_json::to_value(Answer::Spans { spans })?,
                        );
                    }
                }
                _ => {
                    let zs;
                    let head = match trained {
                        Some((_, QHead::Choice(h))) => h,
                        _ => {
                            zs = self.zero_shot_head(q);
                            &zs
                        }
                    };
                    let pooled: Vec<&[f32]> = feats.iter().map(|f| f.pooled.as_slice()).collect();
                    let probs = self.choice_probs(head, &pooled);
                    for (k, p) in probs.iter().enumerate() {
                        answers[k]
                            .insert(q.name.clone(), serde_json::to_value(build_answer(q, p))?);
                    }
                }
            }
        }
        let mut out = Vec::new();
        for (k, f) in feats.iter().enumerate() {
            let mut w = warnings.clone();
            if f.truncated {
                w.push(Warning {
                    code: "TRUNCATED".into(),
                    question: None,
                    message: format!(
                        "state exceeded {} tokens and was truncated",
                        self.header.encoder.max_len
                    ),
                });
            }
            out.push(DecisionResponse {
                id: self.next_id(),
                model: req
                    .model
                    .clone()
                    .unwrap_or_else(|| self.header.name.clone()),
                provider: "hunch".into(),
                answers: std::mem::take(&mut answers[k]),
                usage: Usage {
                    input_tokens: f.tokens,
                    output_tokens: 0,
                    cost: 0.0,
                },
                warnings: w,
            });
        }
        Ok(out)
    }

    /// Install a trained task (replacing one with the same name).
    pub fn install_task(
        &mut self,
        name: &str,
        record: TaskRecord,
        heads: BTreeMap<String, (Question, QHead)>,
    ) {
        self.header.tasks.insert(name.to_string(), record.clone());
        self.tasks
            .insert(name.to_string(), LoadedTask { record, heads });
    }

    /// Install a generic span head (used for zero-shot extraction).
    pub fn install_span_head(&mut self, head: SpanHead, max_width: usize) {
        self.header.span_head = Some(crate::bundle::SpanHeadConfig {
            hidden: head.hidden(),
            max_width,
        });
        self.span_head = Some(head);
    }

    pub fn span_head(&self) -> Option<&SpanHead> {
        self.span_head.as_ref()
    }

    /// The quantization the base weights were stored with.
    pub fn base_quant(&self) -> Quant {
        match self.header.quant.values().next().map(|q| q.bits) {
            Some(8) => Quant::Int8,
            Some(4) => Quant::Int4,
            _ => Quant::F32,
        }
    }

    /// Serialize to a `.hunch` bundle (base weights + span head + trained tasks).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.to_bytes_with(self.base_quant())
    }

    pub fn to_bytes_with(&self, quant: Quant) -> Result<Vec<u8>> {
        let mut b = Bundle::from_bytes(&self.raw)?;
        b.tensors
            .retain(|k, _| !k.starts_with("task.") && !k.starts_with("span_head."));
        b.header = self.header.clone();
        let mut ex = Export::new();
        if let Some(h) = &self.span_head {
            h.export("span_head", &mut ex);
        }
        for (tname, t) in &self.tasks {
            for (qname, (_, h)) in &t.heads {
                let prefix = format!("task.{tname}.{qname}");
                match h {
                    QHead::Choice(c) => c.export(&prefix, &mut ex),
                    QHead::Spans { head, labels } => {
                        head.export(&prefix, &mut ex);
                        let d = labels.first().map(|l| l.len()).unwrap_or(0);
                        ex.push((
                            format!("{prefix}.labels"),
                            vec![labels.len(), d],
                            labels.iter().flatten().copied().collect(),
                        ));
                    }
                }
            }
        }
        for (n, s, d) in ex {
            b.tensors.insert(n, (s, d));
        }
        b.to_bytes(quant)
    }

    /// Export the generic heads (span head + zero-shot calibration) as a small safetensors file,
    /// so they can be re-attached to a freshly converted encoder.
    pub fn export_heads(&self) -> Result<Vec<u8>> {
        let mut b = Bundle {
            header: self.header.clone(),
            tensors: Default::default(),
        };
        b.header.tasks.clear();
        let mut ex = Export::new();
        if let Some(h) = &self.span_head {
            h.export("span_head", &mut ex);
        }
        for (n, s, d) in ex {
            b.tensors.insert(n, (s, d));
        }
        b.to_bytes(Quant::F32)
    }

    /// Attach heads exported with [`Model::export_heads`]. Hidden sizes must match.
    pub fn import_heads(&mut self, bytes: &[u8]) -> Result<()> {
        let b = Bundle::from_bytes(bytes)?;
        if b.header.encoder.hidden != self.dim() {
            return Err(HunchError::Bundle(format!(
                "heads are for hidden size {}, model has {}",
                b.header.encoder.hidden,
                self.dim()
            )));
        }
        self.header.zero_shot = b.header.zero_shot.clone();
        if let Some(cfg) = b.header.span_head.clone() {
            let h = SpanHead::load(&b, "span_head", &self.device)?;
            self.install_span_head(h, cfg.max_width);
        }
        Ok(())
    }

    /// Model metadata as JSON (for `hunch inspect` and SDKs).
    pub fn info(&self) -> Value {
        let tasks: Map<String, Value> = self
            .header
            .tasks
            .iter()
            .map(|(k, t)| (k.clone(), json!({"questions": t.questions, "metrics": t.metrics, "examples": t.examples, "method": t.method})))
            .collect();
        json!({
            "name": self.header.name,
            "tier": self.header.tier,
            "source": self.header.source,
            "source_license": self.header.source_license,
            "hidden": self.header.encoder.hidden,
            "layers": self.header.encoder.layers,
            "max_tokens": self.header.encoder.max_len,
            "quant": format!("{:?}", self.base_quant()).to_lowercase(),
            "span_head": self.header.span_head.is_some(),
            "zero_shot": self.header.zero_shot,
            "tasks": tasks,
            "base_id": self.header.base_id,
        })
    }
}

/// Start/end word indices (offset by `offset`) and widths for candidate spans.
pub fn span_index(cands: &[(usize, usize)], offset: usize) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let ci = cands.iter().map(|c| (c.0 + offset) as i64).collect();
    let cj = cands.iter().map(|c| (c.1 + offset) as i64).collect();
    let w = cands.iter().map(|c| (c.1 - c.0) as i64).collect();
    (ci, cj, w)
}

/// Turn class probabilities into a Jev answer.
pub fn build_answer(q: &Question, p: &[f32]) -> Answer {
    match &q.kind {
        Kind::Noul { .. } => Answer::Noul { noul: r4d(p[0]) },
        Kind::Choice { options } => {
            let (best, _) =
                p.iter().enumerate().fold(
                    (0, f32::MIN),
                    |acc, (i, x)| if *x > acc.1 { (i, *x) } else { acc },
                );
            Answer::Choice {
                choice: options[best].0.clone(),
                probabilities: options
                    .iter()
                    .zip(p)
                    .map(|(o, x)| (o.0.clone(), json!(r4d(*x))))
                    .collect(),
                confidence: r4d(confidence(p)),
            }
        }
        Kind::Score { levels } => Answer::Score {
            score: r4d(p.iter().enumerate().map(|(i, x)| i as f32 * x).sum()),
            legend: levels
                .iter()
                .enumerate()
                .map(|(i, l)| (i.to_string(), json!(l)))
                .collect(),
            probabilities: p
                .iter()
                .enumerate()
                .map(|(i, x)| (i.to_string(), json!(r4d(*x))))
                .collect(),
            confidence: r4d(confidence(p)),
        },
        Kind::Spans { .. } => Answer::Spans { spans: vec![] },
    }
}

/// Where a model name or path points: names resolve to `$HUNCH_HOME/<name>.hunch`
/// (default `~/.cache/hunch`); anything else is a path.
#[cfg(not(target_arch = "wasm32"))]
pub fn resolve_model_path(name_or_path: &str) -> std::path::PathBuf {
    let is_name = !name_or_path.contains('/')
        && !name_or_path.contains('\\')
        && !name_or_path.ends_with(".hunch");
    if !is_name {
        return name_or_path.into();
    }
    let home = std::env::var("HUNCH_HOME")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let h = std::env::var("HOME")
                .or_else(|_| std::env::var("USERPROFILE"))
                .unwrap_or_else(|_| ".".into());
            std::path::Path::new(&h).join(".cache").join("hunch")
        });
    home.join(format!("{name_or_path}.hunch"))
}
