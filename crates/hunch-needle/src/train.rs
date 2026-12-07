//! LoRA fine-tuning with Burn autodiff, on CPU or WebGPU.
//!
//! Next-token cross-entropy on the answer tokens only (the prompt is context), AdamW with
//! global-norm clipping at 1.0, linear warmup over the first 5% of steps then cosine decay to 0:
//! the same recipe as Cactus's local fine-tune, in float32 (no quantisation-aware training).

use crate::config::ladder_layers;
use crate::lora::{Adapter, SplitMix};
use crate::model::{Needle, Output};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;

/// One training sequence: prompt ids (from BOS) and the answer ids (ending with EOS).
#[derive(Debug, Clone)]
pub struct Example {
    pub prompt: Vec<u32>,
    pub target: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct TrainOptions {
    pub epochs: usize,
    pub lr: f32,
    pub batch: usize,
    pub rank: usize,
    pub alpha: f32,
    pub depth: usize,
    pub seed: u64,
    /// Sequences are truncated to this many tokens (keeping the answer).
    pub max_len: usize,
    pub weight_decay: f32,
    pub clip: f32,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self { epochs: 10, lr: 1e-4, batch: 16, rank: 16, alpha: 32.0, depth: 20, seed: 0, max_len: 1024, weight_decay: 1e-4, clip: 1.0 }
    }
}

#[derive(Debug, Clone)]
pub struct Progress {
    pub step: usize,
    pub total: usize,
    pub epoch: usize,
    pub loss: f32,
    pub lr: f32,
}

#[derive(Debug, Clone, Default)]
pub struct TrainReport {
    pub steps: usize,
    /// Mean training loss per epoch.
    pub epoch_loss: Vec<f32>,
    /// Validation loss per epoch, when validation data was given.
    pub val_loss: Vec<f32>,
    pub stopped_early: bool,
}

/// Sequences are padded to a power of two, at least this long (few shapes: GPU kernels
/// compile once per shape).
const MIN_SEQ: usize = 64;

/// Mean cross-entropy over `ex`'s answer tokens.
pub fn example_loss(model: &Needle, ex: &Example, depth: usize, max_len: usize) -> Tensor<1> {
    let (prompt, target) = truncate(ex, max_len);
    let ids: Vec<u32> = prompt.iter().chain(target).copied().collect();
    let input = &ids[..ids.len() - 1];
    let n = input.len();
    let bucket = n.max(MIN_SEQ).next_power_of_two();
    let mut st = model.new_state(depth, bucket);
    let logits = model.extend(&mut st, input, bucket, Output::All).logits; // [1, bucket, V]
    let dev = model.device();
    let mut next = vec![0i32; bucket];
    let mut mask = vec![0f32; bucket];
    for i in 0..n {
        next[i] = ids[i + 1] as i32;
        if i + 1 >= prompt.len() {
            mask[i] = 1.0;
        }
    }
    let count = mask.iter().sum::<f32>().max(1.0);
    let next = Tensor::<1, Int>::from_data(TensorData::new(next, [bucket]), dev).reshape([1, bucket, 1]);
    let mask: Tensor<3> = Tensor::from_data(TensorData::new(mask, [1, bucket, 1]), dev);
    let picked = log_softmax(logits, 2).gather(2, next);
    (picked * mask).sum().neg().div_scalar(count).reshape([1])
}

fn truncate(ex: &Example, max_len: usize) -> (&[u32], &[u32]) {
    let total = ex.prompt.len() + ex.target.len();
    if total <= max_len {
        return (&ex.prompt, &ex.target);
    }
    // Keep the answer whole; drop prompt tokens after BOS... simplest: keep the prompt's tail.
    let keep = max_len.saturating_sub(ex.target.len()).max(1);
    (&ex.prompt[ex.prompt.len() - keep..], &ex.target)
}

async fn scalar(t: Tensor<1>) -> f32 {
    t.inner().into_data_async().await.expect("read scalar").convert::<f32>().try_to_vec::<f32>().unwrap()[0]
}

/// Learning rate at `step` (0-based) of `total`: linear warmup then cosine decay to 0.
pub fn schedule(step: usize, total: usize, peak: f32) -> f32 {
    let warmup = (total / 20).max(1).min(total.saturating_sub(1).max(1));
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let p = (step - warmup) as f32 / (total - warmup).max(1) as f32;
    peak * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
}

/// Mean validation loss with the current adapter.
pub async fn evaluate(model: &Needle, data: &[Example], depth: usize, max_len: usize) -> f32 {
    if data.is_empty() {
        return f32::NAN;
    }
    let mut sum = 0.0;
    for ex in data {
        sum += scalar(example_loss(model, ex, depth, max_len).inner()).await;
    }
    sum / data.len() as f32
}

/// Blocking [`train_async`] (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn train(model: &mut Needle, data: &[Example], val: &[Example], opts: &TrainOptions, progress: impl FnMut(&Progress) -> bool) -> TrainReport {
    pollster::block_on(train_async(model, data, val, opts, progress))
}

/// Train a fresh adapter on `data`. The adapter is left attached to `model` (not merged).
/// `progress` is called after every step; returning false stops training early.
pub async fn train_async(model: &mut Needle, data: &[Example], val: &[Example], opts: &TrainOptions, mut progress: impl FnMut(&Progress) -> bool) -> TrainReport {
    let dev = model.device().clone();
    let layers = ladder_layers(model.config.num_layers, opts.depth);
    let mut adapter = Adapter::init(&layers, model.config.d_model, model.lora_outs(), opts.rank, opts.alpha, opts.seed, &dev);
    let mut params: Vec<Tensor<2>> = adapter.params().into_iter().map(|p| p.autodiff().require_grad()).collect();
    adapter.set_params(params.clone());
    model.adapter = Some(adapter);
    model.training = true;

    let mut m: Vec<Tensor<2>> = params.iter().map(|p| p.clone().inner().zeros_like()).collect();
    let mut v: Vec<Tensor<2>> = m.clone();
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let per_epoch = data.len().div_ceil(opts.batch).max(1);
    let total = per_epoch * opts.epochs;
    let mut rng = SplitMix(opts.seed ^ 0x5EED);
    let mut report = TrainReport::default();
    let mut step = 0;

    'outer: for epoch in 0..opts.epochs {
        let mut order: Vec<usize> = (0..data.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut epoch_sum = 0.0;
        for chunk in order.chunks(opts.batch) {
            let mut loss: Option<Tensor<1>> = None;
            for &i in chunk {
                let l = example_loss(model, &data[i], opts.depth, opts.max_len);
                loss = Some(match loss {
                    Some(acc) => acc + l,
                    None => l,
                });
            }
            let loss = loss.unwrap().div_scalar(chunk.len() as f32);
            let loss_value = scalar(loss.clone()).await;
            let grads = loss.backward();

            let gs: Vec<Tensor<2>> = params
                .iter()
                .map(|p| p.grad(&grads).unwrap_or_else(|| p.clone().inner().zeros_like()))
                .collect();
            // One readback for the global norm.
            let squares: Vec<Tensor<1>> = gs.iter().map(|g| g.clone().powi_scalar(2).sum()).collect();
            let norm = scalar(Tensor::cat(squares, 0).sum()).await.sqrt();
            let clip = if norm > opts.clip { opts.clip / norm } else { 1.0 };
            let lr = schedule(step, total, opts.lr);
            let t = (step + 1) as i32;
            let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            for i in 0..params.len() {
                let g = gs[i].clone().mul_scalar(clip);
                m[i] = m[i].clone().mul_scalar(b1) + g.clone().mul_scalar(1.0 - b1);
                v[i] = v[i].clone().mul_scalar(b2) + g.powi_scalar(2).mul_scalar(1.0 - b2);
                let update = m[i].clone().div_scalar(c1).div(v[i].clone().div_scalar(c2).sqrt().add_scalar(eps));
                let p = params[i].clone().inner();
                let p = p.clone() - update.mul_scalar(lr) - p.mul_scalar(lr * opts.weight_decay);
                params[i] = p.autodiff().require_grad();
            }
            model.adapter.as_mut().unwrap().set_params(params.clone());
            step += 1;
            epoch_sum += loss_value * chunk.len() as f32;
            if !progress(&Progress { step, total, epoch, loss: loss_value, lr }) {
                report.stopped_early = true;
                break 'outer;
            }
        }
        report.epoch_loss.push(epoch_sum / data.len().max(1) as f32);
        if !val.is_empty() {
            report.val_loss.push(evaluate(model, val, opts.depth, opts.max_len).await);
        }
    }
    report.steps = step;
    model.training = false;
    // Detach the trained tensors from autodiff for inference.
    let plain: Vec<Tensor<2>> = params.into_iter().map(|p| p.inner()).collect();
    model.adapter.as_mut().unwrap().set_params(plain);
    report
}
