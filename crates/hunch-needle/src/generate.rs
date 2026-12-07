//! Schema-constrained generation with option probabilities.
//!
//! The model answers in its trained format: optionally `<think>\n...\n</think>\n`, then
//! `<tool_call>[...]</tool_call>`. Inside `<tool_call>` every token is masked by the
//! [`Matcher`], so the output always parses and fits the schema. Wherever the grammar offers a
//! closed set of options (an enum, a boolean, which tool to call) each option is decoded on a
//! cloned state and scored by its log-likelihood under the model; the scores, normalised, are
//! the option probabilities, and the best option is kept. This is where Hunch's probabilities
//! come from, so they remain meaningful after fine-tuning.

use crate::grammar::{EnumRole, Matcher, TokenTrie, Ty};
use crate::model::{Needle, Output, State};
use crate::tokenizer::{PieceKind, Tokenizer, EOS_ID};
use burn::prelude::*;
use serde_json::Value;

/// A loaded model with its tokenizer and the token trie for constrained decoding.
pub struct Engine {
    pub model: Needle,
    pub tok: Tokenizer,
    trie: TokenTrie,
    think: u32,
    think_end: u32,
    tool_call: u32,
    newline: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct GenOptions {
    /// Subnetwork depth (2..=20).
    pub depth: usize,
    /// Let the model write its short `<think>` derivation first (it is trained to; turning it
    /// off is faster but hurts refusals and argument grounding).
    pub think: bool,
    pub max_think_tokens: usize,
    pub max_answer_tokens: usize,
}

impl Default for GenOptions {
    fn default() -> Self {
        Self { depth: 20, think: true, max_think_tokens: 96, max_answer_tokens: 384 }
    }
}

/// One scored choice among closed options.
#[derive(Debug, Clone)]
pub struct Decision {
    /// Keys down to the value (tool name first for call arguments).
    pub path: Vec<String>,
    pub role: EnumRole,
    /// The options as JSON values.
    pub options: Vec<Value>,
    /// Normalised probabilities, same order as `options`.
    pub probs: Vec<f32>,
    pub chosen: usize,
}

#[derive(Debug, Clone)]
pub struct Completion {
    /// The answer JSON (the calls array, or the value for [`Engine::complete`] grammars).
    pub value: Value,
    pub text: String,
    pub reasoning: Option<String>,
    pub decisions: Vec<Decision>,
    /// Sum of log-probabilities of the generated answer tokens.
    pub logprob: f32,
    pub tokens: usize,
    pub timing: Timing,
}

/// Where a completion's time went, in milliseconds.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Timing {
    pub prefill_ms: f64,
    /// Model steps (one token each), including branch scoring.
    pub steps: usize,
    pub steps_ms: f64,
    pub mask_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum GenError {
    #[error("prompt of {0} tokens is too long")]
    PromptTooLong(usize),
    #[error("answer did not finish within {0} tokens: {1}")]
    Unfinished(usize, String),
}

/// Smallest prompt bucket. Prompts are padded to a power of two (and the KV cache sized to
/// one), so a session sees only a handful of tensor shapes: GPU kernels compile once per
/// shape, and in the browser that compilation is slow.
pub const MIN_BUCKET: usize = 64;
/// Longest prompt accepted.
pub const MAX_PROMPT: usize = 4096;
const NEG: f32 = f32::NEG_INFINITY;

impl Engine {
    pub fn new(model: Needle, tok: Tokenizer) -> Self {
        let tokens: Vec<Option<Vec<u8>>> = (0..tok.vocab_size() as u32)
            .map(|id| match tok.kind(id) {
                Some(PieceKind::Normal | PieceKind::Byte | PieceKind::Unused) => Some(tok.token_bytes(id)),
                _ => None,
            })
            .collect();
        let trie = TokenTrie::new(&tokens);
        let id = |p: &str| tok.id(p).expect("chat marker in vocabulary");
        Self {
            think: id("<think>"),
            think_end: id("</think>"),
            tool_call: id("<tool_call>"),
            newline: tok.encode("\n"),
            model,
            trie,
            tok,
        }
    }

    /// Decode an answer of type `ty` after `prompt` (ids starting with BOS). Blocks; use
    /// [`Engine::complete_async`] in the browser.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn complete(&self, prompt: &[u32], ty: &Ty, opts: &GenOptions) -> Result<Completion, GenError> {
        pollster::block_on(self.complete_async(prompt, ty, opts))
    }

    /// Decode an answer of type `ty` after `prompt` (ids starting with BOS).
    pub async fn complete_async(&self, prompt: &[u32], ty: &Ty, opts: &GenOptions) -> Result<Completion, GenError> {
        if prompt.is_empty() || prompt.len() > MAX_PROMPT {
            return Err(GenError::PromptTooLong(prompt.len()));
        }
        let bucket = prompt.len().max(MIN_BUCKET).next_power_of_two();
        let extra = if opts.think { opts.max_think_tokens + 4 } else { 2 } + opts.max_answer_tokens;
        let capacity = (bucket + extra).next_power_of_two();
        let start = now();
        PROF.with(|p| *p.borrow_mut() = [(0.0, 0); 3]);
        let mut st = self.model.new_state(opts.depth, capacity);
        let t0 = now();
        let mut logits = self.logits(self.model.extend(&mut st, prompt, bucket, Output::Last).logits).await;
        prof(2, t0);

        // Reasoning, then the <tool_call> marker.
        let mut reasoning = None;
        if opts.think {
            let first = argmax_among(&logits, &[self.think, self.tool_call]);
            logits = self.step(&mut st, first).await;
            if first == self.think {
                let mut ids = Vec::new();
                while ids.len() < opts.max_think_tokens {
                    let t = self.free_token(&logits);
                    if t == self.think_end {
                        break;
                    }
                    ids.push(t);
                    logits = self.step(&mut st, t).await;
                }
                for t in std::iter::once(self.think_end).chain(self.newline.iter().copied()).chain([self.tool_call]) {
                    logits = self.step(&mut st, t).await;
                }
                reasoning = Some(self.tok.decode(&ids).trim().to_string());
            }
        } else {
            logits = self.step(&mut st, self.tool_call).await;
        }

        let mut m = Matcher::new(ty);
        let mut bytes = Vec::new();
        let mut decisions = Vec::new();
        let mut logprob = 0.0;
        let mut tokens = 0;
        while !m.is_complete() {
            if tokens >= opts.max_answer_tokens {
                return Err(GenError::Unfinished(tokens, String::from_utf8_lossy(&bytes).into_owned()));
            }
            if let Some((id, role, options)) = m.branch().filter(|(_, r, _)| *r != EnumRole::Key) {
                // Score every option on its own branch and keep the best.
                let path = m.path().to_vec();
                let mut branches = Vec::new();
                for k in 0..options.len() {
                    let mut bm = m.clone();
                    bm.restrict(k);
                    let mut b = Branch { st: st.clone(), m: bm, logits: logits.clone(), bytes: vec![], lp: 0.0, n: 0 };
                    while b.m.alive(id) && !b.m.is_complete() && b.n < opts.max_answer_tokens {
                        self.advance(&mut b).await;
                    }
                    branches.push(b);
                }
                let lps: Vec<f32> = branches.iter().map(|b| b.lp).collect();
                let probs = softmax(&lps);
                let chosen = argmax(&probs);
                let b = branches.swap_remove(chosen);
                decisions.push(Decision {
                    path,
                    role,
                    options: options.iter().map(|o| serde_json::from_slice(o).unwrap_or(Value::Null)).collect(),
                    probs,
                    chosen,
                });
                (st, m, logits) = (b.st, b.m, b.logits);
                bytes.extend(b.bytes);
                logprob += b.lp;
                tokens += b.n;
                continue;
            }
            let mut b = Branch { st, m, logits, bytes: vec![], lp: 0.0, n: 0 };
            self.advance(&mut b).await;
            (st, m, logits) = (b.st, b.m, b.logits);
            bytes.extend(b.bytes);
            logprob += b.lp;
            tokens += b.n;
        }
        let timing = take_timing(start);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let value = serde_json::from_str(&text).unwrap_or(Value::Null);
        Ok(Completion { value, text, reasoning, decisions, logprob, tokens, timing })
    }

    /// One constrained greedy token on a branch.
    async fn advance(&self, b: &mut Branch) {
        let t0 = now();
        let allowed = self.trie.allowed(&b.m);
        prof(0, t0);
        let t = argmax_among(&b.logits, &allowed);
        b.lp += log_softmax_at(&b.logits, t as usize);
        let tb = self.tok.token_bytes(t);
        let ok = b.m.feed_all(&tb);
        debug_assert!(ok, "trie admitted a token the matcher rejects");
        b.bytes.extend(tb);
        b.n += 1;
        if !b.m.is_complete() {
            b.logits = self.step(&mut b.st, t).await;
        }
    }

    /// Any token except control pieces and chat markers other than `</think>`.
    fn free_token(&self, logits: &[f32]) -> u32 {
        let mut best = (EOS_ID, NEG);
        for (i, &l) in logits.iter().enumerate() {
            let id = i as u32;
            let ok = match self.tok.kind(id) {
                Some(PieceKind::Normal | PieceKind::Byte) => true,
                _ => id == self.think_end,
            };
            if ok && l > best.1 {
                best = (id, l);
            }
        }
        best.0
    }

    async fn step(&self, st: &mut State, t: u32) -> Vec<f32> {
        let t0 = now();
        let l = self.logits(self.model.extend(st, &[t], 1, Output::Last).logits).await;
        prof(1, t0);
        l
    }

    async fn logits(&self, t: Tensor<3>) -> Vec<f32> {
        t.into_data_async().await.expect("read logits").convert::<f32>().try_to_vec::<f32>().unwrap()
    }
}

struct Branch {
    st: State,
    m: Matcher,
    logits: Vec<f32>,
    bytes: Vec<u8>,
    lp: f32,
    n: usize,
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, NEG), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0
}

fn argmax_among(logits: &[f32], ids: &[u32]) -> u32 {
    *ids.iter().max_by(|a, b| logits[**a as usize].partial_cmp(&logits[**b as usize]).unwrap()).expect("no allowed token")
}

fn log_softmax_at(logits: &[f32], i: usize) -> f32 {
    let m = logits.iter().copied().fold(NEG, f32::max);
    let z: f32 = logits.iter().map(|&x| (x - m).exp()).sum();
    logits[i] - m - z.ln()
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().copied().fold(NEG, f32::max);
    let e: Vec<f32> = v.iter().map(|&x| (x - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn softmax_sums_to_one() {
        let p = super::softmax(&[0.0, 1.0, -2.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(super::argmax(&p), 1);
    }
}

thread_local! {
    static PROF: std::cell::RefCell<[(f64, usize); 3]> = const { std::cell::RefCell::new([(0.0, 0); 3]) };
}

type Instant = f64;

/// Milliseconds on a monotonic-enough clock (`Date.now()` in the browser).
fn now() -> Instant {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1e3
    }
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
}

/// Accumulate time since `t0` into a slot: mask, model step, prefill.
fn prof(slot: usize, t0: Instant) {
    let dt = now() - t0;
    PROF.with(|p| {
        let mut p = p.borrow_mut();
        p[slot].0 += dt;
        p[slot].1 += 1;
    });
}

/// Collect (and reset) this thread's timing; `HUNCH_PROFILE=1` also prints it (native).
fn take_timing(start: Instant) -> Timing {
    let t = PROF.with(|p| {
        let mut p = p.borrow_mut();
        let t = Timing { prefill_ms: p[2].0, steps: p[1].1, steps_ms: p[1].0, mask_ms: p[0].0, total_ms: now() - start };
        *p = [(0.0, 0); 3];
        t
    });
    #[cfg(not(target_arch = "wasm32"))]
    if std::env::var_os("HUNCH_PROFILE").is_some() {
        eprintln!("  profile: {t:?}");
    }
    t
}
