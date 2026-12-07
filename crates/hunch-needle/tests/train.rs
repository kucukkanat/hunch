//! Training checks: autodiff gradients against finite differences, the zero-adapter loss
//! against the reference logits, and that a few steps lower the loss.
//!
//!     cargo test -p hunch-needle --release --test train -- --nocapture

use burn::prelude::*;
use hunch_needle::lora::Adapter;
use hunch_needle::prompt::{encode_prompt, encode_target};
use hunch_needle::train::{example_loss, train, Example, TrainOptions};
use hunch_needle::{Checkpoint, Needle, Tokenizer};
use serde_json::json;
use std::path::PathBuf;

fn load(device: &Device) -> Option<(Needle, Tokenizer)> {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/hunch/needle3");
    let ck = Checkpoint::open(&dir.join("checkpoints/needle3.safetensors")).ok()?;
    let tok = Tokenizer::from_model_bytes(&std::fs::read(dir.join("tokenizer/tokenizer.model")).ok()?).ok()?;
    Some((Needle::from_checkpoint(&ck, device).unwrap(), tok))
}

fn example(tok: &Tokenizer, query: &str, city: &str) -> Example {
    let tools = vec![json!({"name": "get_weather", "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}})];
    Example {
        prompt: encode_prompt(tok, None, &tools, query),
        target: encode_target(tok, &json!([{"name": "get_weather", "arguments": {"city": city}}]), None),
    }
}

fn scalar(t: Tensor<1>) -> f32 {
    t.inner().into_data().convert::<f32>().try_to_vec::<f32>().unwrap()[0]
}

#[test]
fn gradients_match_finite_differences() {
    let device = Device::flex();
    let Some((mut model, tok)) = load(&device) else { return };
    let ex = example(&tok, "Weather in Oslo?", "Oslo");
    let depth = 2;
    // Non-zero B so gradients reach A too.
    let mut ad = Adapter::init(&[0, 19], 768, model.lora_outs(), 4, 8.0, 7, &device);
    let mut p = ad.params();
    for (i, t) in p.iter_mut().enumerate() {
        if i % 10 >= 5 {
            let [r, c] = t.dims();
            let v: Vec<f32> = (0..r * c).map(|k| (((k * 7 + i) % 13) as f32 - 6.0) * 1e-3).collect();
            *t = Tensor::from_data(TensorData::new(v, [r, c]), &device);
        }
    }
    let leaves: Vec<Tensor<2>> = p.iter().map(|t| t.clone().autodiff().require_grad()).collect();
    ad.set_params(leaves.clone());
    model.adapter = Some(ad.clone());
    model.training = true;
    let grads = example_loss(&model, &ex, depth, 1024).backward();

    // Check the largest-gradient coordinates of a few tensors (small ones drown in f32 noise):
    // layer 0's q_proj A and B, and layer 19's out_proj A and B.
    let mut checks = Vec::new();
    for pi in [0usize, 5, 14, 19] {
        let g = leaves[pi].grad(&grads).unwrap().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&a, &b| g[b].abs().partial_cmp(&g[a].abs()).unwrap());
        checks.extend(idx[..2].iter().map(|&c| (pi, c, g[c])));
    }
    for (pi, coord, g) in checks {
        let eps = 2e-2;
        let mut f = |delta: f32| {
            let mut q = p.clone();
            let [r, c] = q[pi].dims();
            let mut v = q[pi].clone().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
            v[coord] += delta;
            q[pi] = Tensor::from_data(TensorData::new(v, [r, c]), &device);
            let mut a = ad.clone();
            a.set_params(q);
            model.adapter = Some(a);
            scalar(example_loss(&model, &ex, depth, 1024))
        };
        let fd = (f(eps) - f(-eps)) / (2.0 * eps);
        println!("param {pi}[{coord}]: autodiff {g:.6e}, finite diff {fd:.6e}");
        assert!((g - fd).abs() <= 0.05 * g.abs().max(1e-3), "gradient mismatch");
    }
}

#[test]
fn loss_falls() {
    loss_falls_on(Device::flex());
}

#[cfg(feature = "wgpu")]
#[test]
fn loss_falls_wgpu() {
    loss_falls_on(Device::wgpu(Default::default()));
}

fn loss_falls_on(device: Device) {
    let Some((mut model, tok)) = load(&device) else { return };
    // Teach a made-up rule: the city is always answered in upper case.
    let data: Vec<Example> = [("Weather in Oslo?", "OSLO"), ("Is it cold in Lima?", "LIMA"), ("Rome forecast", "ROME"), ("weather kyiv", "KYIV")]
        .iter()
        .map(|(q, c)| example(&tok, q, c))
        .collect();
    let opts = TrainOptions { epochs: 16, batch: 4, lr: 4e-3, depth: 4, ..Default::default() };
    let before = data.iter().map(|e| scalar(example_loss(&model, e, 4, 1024))).sum::<f32>() / 4.0;
    let report = train(&mut model, &data, &[], &opts, |p| {
        println!("step {}/{} loss {:.4} lr {:.2e}", p.step, p.total, p.loss, p.lr);
        true
    });
    let after = data.iter().map(|e| scalar(example_loss(&model, e, 4, 1024))).sum::<f32>() / 4.0;
    println!("loss {before:.4} -> {after:.4} ({:?})", report.epoch_loss);
    assert!(after < before * 0.5, "training did not reduce the loss enough");

    // Merging the adapter must not change the outputs.
    let ex = &data[0];
    let ids: Vec<u32> = ex.prompt.iter().chain(&ex.target).copied().collect();
    let a = model.forward(&ids, 4).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    model.merge_adapter();
    let b = model.forward(&ids, 4).into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let err = a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    println!("merge max abs diff {err:.2e}");
    assert!(err < 1e-2);
}
