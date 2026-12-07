//! `.hunch` bundles: one safetensors file with the (optionally depth-sliced, quantised) Needle
//! weights, the tokenizer, an optional LoRA adapter, and JSON metadata (task, training report).
//!
//! Weights keep the reference checkpoint's names, so a bundle loads through the same path as
//! `needle3.safetensors`. Matrices are stored as group-wise affine 4- or 8-bit codes
//! (`name#q` packed codes, `name#s` scales, `name#z` minima, group of 64 along the flattened
//! tensor); small tensors stay f16. A depth-sliced bundle keeps only that depth's layers,
//! re-numbered, so slicing it further picks the same nested layers as slicing the full model.

use crate::config::{ladder_layers, Config};
use crate::error::{Error, Result};
use crate::weights::{Checkpoint, HostTensor};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};

pub const FORMAT: &str = "hunch-needle/1";
const GROUP: usize = 64;
/// Tensors with fewer elements than this stay f16.
const SMALL: usize = 4096;
const ADAPTER_PREFIX: &str = "adapter/";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    F16,
    /// Group-wise affine 8-bit.
    Q8,
    /// Group-wise affine 4-bit.
    Q4,
    /// Cactus Quants at 4 bits for every matrix Needle was trained to quantise.
    Cq4,
    /// Cactus Quants in Needle's deployment mix: the token embedding, mHC projections and probe
    /// head at 4 bits; projection matrices and Engram tables at 2. What the model was
    /// post-trained for, and the size Cactus ships.
    Cq2,
}

impl Quant {
    fn bits(self) -> usize {
        match self {
            Quant::F16 => 16,
            Quant::Q8 => 8,
            Quant::Q4 => 4,
            Quant::Cq4 | Quant::Cq2 => 0,
        }
    }
}

impl std::str::FromStr for Quant {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "f16" => Ok(Quant::F16),
            "q8" | "int8" => Ok(Quant::Q8),
            "q4" | "int4" => Ok(Quant::Q4),
            "cq4" => Ok(Quant::Cq4),
            "cq2" | "cq" => Ok(Quant::Cq2),
            _ => Err(Error::Format(format!("unknown quantisation {s:?} (f16, q8, q4, cq4, cq2)"))),
        }
    }
}

/// A bundle in memory: metadata, model weights (f32 on the host), the tokenizer model bytes,
/// and adapter tensors.
#[derive(Clone)]
pub struct Bundle {
    pub meta: Map<String, Value>,
    pub config: Config,
    pub weights: HashMap<String, HostTensor>,
    pub tokenizer: Vec<u8>,
    /// `(name, shape, data)` as produced by [`crate::lora::Adapter::export`].
    pub adapter: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Bundle {
    /// From the reference checkpoint and tokenizer, keeping the layers of `depth`.
    pub fn from_checkpoint(ck: &Checkpoint, tokenizer: Vec<u8>, depth: usize) -> Result<Self> {
        let (config, weights) = slice(ck, depth)?;
        let mut meta = Map::new();
        meta.insert("format".into(), json!(FORMAT));
        meta.insert("depth".into(), json!(depth));
        Ok(Self { meta, config, weights, tokenizer, adapter: vec![] })
    }

    /// As a checkpoint for [`crate::model::Needle::load`].
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint { config: self.config.clone(), tensors: self.weights.clone() }
    }

    /// LoRA rank and alpha, when the bundle carries an adapter.
    pub fn adapter_params(&self) -> Option<(usize, f32)> {
        let a = self.meta.get("adapter")?;
        Some((a.get("rank")?.as_u64()? as usize, a.get("alpha")?.as_f64()? as f32))
    }

    pub fn set_adapter(&mut self, rank: usize, alpha: f32, tensors: Vec<(String, Vec<usize>, Vec<f32>)>) {
        self.meta.insert("adapter".into(), json!({ "rank": rank, "alpha": alpha }));
        self.adapter = tensors;
    }

    pub fn to_bytes(&self, quant: Quant) -> Result<Vec<u8>> {
        let mut owned: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut qmeta = Map::new();
        for (name, t) in &self.weights {
            let n = t.data.len();
            if let Some((bits, transpose)) = cq_policy(name, quant) {
                let (codes, norms, rows, cols) = cq_encode(t, bits, transpose);
                owned.insert(format!("{name}#c"), (Dtype::U8, vec![codes.len()], codes));
                owned.insert(format!("{name}#n"), (Dtype::F16, vec![norms.len()], f16_bytes(&norms)));
                qmeta.insert(name.clone(), json!({ "cq": bits, "group": CQ_GROUP, "shape": t.shape, "transpose": transpose, "rows": rows, "cols": cols }));
                continue;
            }
            if matches!(quant, Quant::F16 | Quant::Cq4 | Quant::Cq2) || n < SMALL {
                owned.insert(name.clone(), (Dtype::F16, t.shape.clone(), f16_bytes(&t.data)));
                continue;
            }
            let (codes, scales, mins) = quantize(&t.data, quant.bits());
            let groups = scales.len();
            owned.insert(format!("{name}#q"), (Dtype::U8, vec![codes.len()], codes));
            owned.insert(format!("{name}#s"), (Dtype::F16, vec![groups], f16_bytes(&scales)));
            owned.insert(format!("{name}#z"), (Dtype::F16, vec![groups], f16_bytes(&mins)));
            qmeta.insert(name.clone(), json!({ "bits": quant.bits(), "group": GROUP, "shape": t.shape }));
        }
        for (name, shape, data) in &self.adapter {
            owned.insert(format!("{ADAPTER_PREFIX}{name}"), (Dtype::F16, shape.clone(), f16_bytes(data)));
        }
        owned.insert("tokenizer.model".into(), (Dtype::U8, vec![self.tokenizer.len()], self.tokenizer.clone()));

        let mut meta = self.meta.clone();
        meta.insert("format".into(), json!(FORMAT));
        meta.insert("quant".into(), Value::Object(qmeta));
        let mut header: HashMap<String, String> = HashMap::new();
        header.insert("hunch".into(), serde_json::to_string(&meta)?);
        header.insert("config".into(), serde_json::to_string(&config_json(&self.config))?);
        let views: Vec<(String, TensorView)> = owned
            .iter()
            .map(|(k, (d, s, b))| Ok((k.clone(), TensorView::new(*d, s.clone(), b).map_err(|e| Error::Format(e.to_string()))?)))
            .collect::<Result<_>>()?;
        Ok(safetensors::serialize(views, Some(header))?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (_, md) = SafeTensors::read_metadata(bytes)?;
        let header = md.metadata().clone().unwrap_or_default();
        let meta: Map<String, Value> = header
            .get("hunch")
            .map(|s| serde_json::from_str(s))
            .transpose()?
            .ok_or_else(|| Error::Format("not a hunch-needle bundle (no `hunch` metadata)".into()))?;
        if meta.get("format").and_then(Value::as_str) != Some(FORMAT) {
            return Err(Error::Format(format!("unsupported bundle format {:?}", meta.get("format"))));
        }
        let config: Config = serde_json::from_str(header.get("config").ok_or_else(|| Error::Format("bundle has no config".into()))?)?;
        let st = SafeTensors::deserialize(bytes)?;
        let qmeta = meta.get("quant").and_then(Value::as_object).cloned().unwrap_or_default();
        let raw = |n: &str| -> Result<Vec<u8>> { Ok(st.tensor(n)?.data().to_vec()) };
        let mut weights = HashMap::new();
        let mut adapter = Vec::new();
        let mut tokenizer = Vec::new();
        for (name, view) in st.tensors() {
            if name == "tokenizer.model" {
                tokenizer = view.data().to_vec();
            } else if let Some(a) = name.strip_prefix(ADAPTER_PREFIX) {
                adapter.push((a.to_string(), view.shape().to_vec(), from_f16(view.data())));
            } else if name.contains('#') {
                continue;
            } else {
                weights.insert(name.clone(), HostTensor { shape: view.shape().to_vec(), data: from_f16(view.data()) });
            }
        }
        for (name, q) in &qmeta {
            if let Some(bits) = q.get("cq").and_then(Value::as_u64) {
                let shape: Vec<usize> = q["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let transpose = q["transpose"].as_bool().unwrap_or(false);
                let (rows, cols) = (q["rows"].as_u64().unwrap() as usize, q["cols"].as_u64().unwrap() as usize);
                let data = cq_decode(&raw(&format!("{name}#c"))?, &from_f16(&raw(&format!("{name}#n"))?), bits as usize, &shape, transpose, rows, cols);
                weights.insert(name.clone(), HostTensor { shape, data });
                continue;
            }
            let bits = q.get("bits").and_then(Value::as_u64).unwrap_or(4) as usize;
            let shape: Vec<usize> = q["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
            let n: usize = shape.iter().product();
            let data = dequantize(&raw(&format!("{name}#q"))?, &from_f16(&raw(&format!("{name}#s"))?), &from_f16(&raw(&format!("{name}#z"))?), bits, n);
            weights.insert(name.clone(), HostTensor { shape, data });
        }
        adapter.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Self { meta, config, weights, tokenizer, adapter })
    }

    /// Copy `original` with new metadata and adapter, keeping its weights byte for byte (no
    /// dequantisation). An empty `adapter` removes any adapter.
    pub fn rewrite(original: &[u8], meta: &Map<String, Value>, adapter: &[(String, Vec<usize>, Vec<f32>)]) -> Result<Vec<u8>> {
        let (_, md) = SafeTensors::read_metadata(original)?;
        let mut header = md.metadata().clone().unwrap_or_default();
        let mut m = meta.clone();
        m.insert("format".into(), json!(FORMAT));
        // Keep the quantisation table of the original weights.
        if let Some(q) = header.get("hunch").and_then(|h| serde_json::from_str::<Map<String, Value>>(h).ok()).and_then(|h| h.get("quant").cloned()) {
            m.insert("quant".into(), q);
        }
        header.insert("hunch".into(), serde_json::to_string(&m)?);
        let st = SafeTensors::deserialize(original)?;
        let adapter_bytes: Vec<(String, Vec<usize>, Vec<u8>)> =
            adapter.iter().map(|(n, s, d)| (format!("{ADAPTER_PREFIX}{n}"), s.clone(), f16_bytes(d))).collect();
        let mut views: Vec<(String, TensorView)> = st
            .tensors()
            .into_iter()
            .filter(|(n, _)| !n.starts_with(ADAPTER_PREFIX))
            .collect();
        for (n, s, b) in &adapter_bytes {
            views.push((n.clone(), TensorView::new(Dtype::F16, s.clone(), b).map_err(|e| Error::Format(e.to_string()))?));
        }
        Ok(safetensors::serialize(views, Some(header))?)
    }

    /// Metadata only, without decoding tensors.
    pub fn read_meta(bytes: &[u8]) -> Result<Map<String, Value>> {
        let (_, md) = SafeTensors::read_metadata(bytes)?;
        let s = md.metadata().as_ref().and_then(|m| m.get("hunch")).ok_or_else(|| Error::Format("not a hunch-needle bundle".into()))?;
        Ok(serde_json::from_str(s)?)
    }
}

/// Keep `depth` layers of a checkpoint, re-numbered: stacked layer tensors, Engram sites and the
/// probe head's rows are sliced, and the config's layer lists remapped.
fn slice(ck: &Checkpoint, depth: usize) -> Result<(Config, HashMap<String, HostTensor>)> {
    let cfg = &ck.config;
    let layers = ladder_layers(cfg.num_layers, depth);
    let remap = |l: usize| layers.iter().position(|&x| x == l);
    let mut out = HashMap::new();
    for (name, t) in &ck.tensors {
        if name.starts_with("mtp_") {
            continue;
        }
        if let Some(rest) = name.strip_prefix("engrams_") {
            let (site, tail) = rest.split_once('/').unwrap_or((rest, ""));
            let site: usize = site.parse().map_err(|_| Error::Format(format!("bad engram name {name}")))?;
            if let Some(new) = remap(cfg.engram_layers[site]) {
                let new_site = cfg.engram_layers.iter().filter(|&&l| remap(l).is_some_and(|p| p < new)).count();
                out.insert(format!("engrams_{new_site}/{tail}"), t.clone());
            }
            continue;
        }
        let stacked = name.starts_with("stack/") && name != "stack/final_norm/scale" && t.shape.first() == Some(&cfg.num_layers);
        if stacked {
            out.insert(name.clone(), take_rows(t, 0, &layers));
        } else if name.starts_with("confidence_head/") && (name.ends_with("probes") || name.ends_with("gain")) {
            let rows: Vec<usize> = std::iter::once(0).chain(layers.iter().map(|l| l + 1)).collect();
            out.insert(name.clone(), take_rows(t, 0, &rows));
        } else if name == "confidence_head/row_bias" {
            let rows: Vec<usize> = std::iter::once(0).chain(layers.iter().map(|l| l + 1)).collect();
            out.insert(name.clone(), take_rows(t, 1, &rows));
        } else {
            out.insert(name.clone(), t.clone());
        }
    }
    let mut c = cfg.clone();
    c.num_layers = depth;
    c.global_layers = cfg.global_layers.iter().filter_map(|&l| remap(l)).collect();
    c.engram_layers = cfg.engram_layers.iter().filter_map(|&l| remap(l)).collect();
    Ok((c, out))
}

/// Select indices `idx` along `axis` (0 or 1).
fn take_rows(t: &HostTensor, axis: usize, idx: &[usize]) -> HostTensor {
    let outer: usize = t.shape[..axis].iter().product();
    let inner: usize = t.shape[axis + 1..].iter().product();
    let n = t.shape[axis];
    let mut data = Vec::with_capacity(outer * idx.len() * inner);
    for o in 0..outer {
        for &i in idx {
            let off = (o * n + i) * inner;
            data.extend_from_slice(&t.data[off..off + inner]);
        }
    }
    let mut shape = t.shape.clone();
    shape[axis] = idx.len();
    HostTensor { shape, data }
}

fn config_json(c: &Config) -> Value {
    json!({
        "vocab_size": c.vocab_size, "d_model": c.d_model, "num_heads": c.num_heads,
        "num_kv_heads": c.num_kv_heads, "num_layers": c.num_layers, "qk_head_dim": c.qk_head_dim,
        "v_head_dim": c.v_head_dim, "max_seq_len": c.max_seq_len, "rope_theta": c.rope_theta,
        "engram_slots": c.engram_slots, "engram_layers": c.engram_layers, "sliding_window": c.sliding_window,
        "global_layers": c.global_layers, "mhc_lanes": c.mhc_lanes, "qkv_conv_taps": c.qkv_conv_taps,
        "out_vocab": c.out_vocab, "confidence_probes": c.confidence_probes, "confidence_queries": c.confidence_queries,
    })
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect()
}

fn from_f16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// Group-wise affine quantisation: per group of 64, `x ~ min + code * scale`.
fn quantize(data: &[f32], bits: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let levels = ((1usize << bits) - 1) as f32;
    let mut codes = Vec::with_capacity(data.len());
    let mut scales = Vec::new();
    let mut mins = Vec::new();
    for g in data.chunks(GROUP) {
        let lo = g.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = g.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Round min/scale through f16 first so dequantisation matches what is stored.
        let lo = half::f16::from_f32(lo).to_f32();
        let scale = half::f16::from_f32(((hi - lo) / levels).max(1e-12)).to_f32();
        for &x in g {
            codes.push(((x - lo) / scale).round().clamp(0.0, levels) as u8);
        }
        scales.push(scale);
        mins.push(lo);
    }
    let packed = if bits == 4 {
        codes.chunks(2).map(|p| p[0] | (p.get(1).copied().unwrap_or(0) << 4)).collect()
    } else {
        codes
    };
    (packed, scales, mins)
}

fn dequantize(packed: &[u8], scales: &[f32], mins: &[f32], bits: usize, n: usize) -> Vec<f32> {
    let code = |i: usize| -> u8 {
        if bits == 4 { (packed[i / 2] >> ((i % 2) * 4)) & 0xF } else { packed[i] }
    };
    (0..n).map(|i| mins[i / GROUP] + code(i) as f32 * scales[i / GROUP]).collect()
}

const CQ_GROUP: usize = 128;
/// Lloyd-Max centroids for a standard Gaussian (the reference's `_lloyd_max_gaussian`,
/// seed 0, 400k samples, 200 iterations); divided by `sqrt(group)` at use.
const CB2: [f32; 4] = [-1.5066708, -0.4514406, 0.4529475, 1.5099326];
const CB4: [f32; 16] = [
    -2.70999, -2.0444555, -1.5947571, -1.2333362, -0.922214, -0.639537, -0.372664, -0.11445072, 0.1438063, 0.40398899,
    0.6726934, 0.9614053, 1.2755258, 1.6370589, 2.0844264, 2.7410142,
];

/// Which tensors get Cactus Quants, at how many bits, and whether their reduction axis is the
/// second-to-last (dense kernels `[in, out]`, mHC projections) so it must be moved last.
fn cq_policy(name: &str, quant: Quant) -> Option<(usize, bool)> {
    if !matches!(quant, Quant::Cq4 | Quant::Cq2) {
        return None;
    }
    let low = if quant == Quant::Cq2 { 2 } else { 4 };
    let leaf = name.rsplit('/').next().unwrap_or(name);
    if name.starts_with("confidence_head/") {
        return match leaf {
            "probes" | "query" => Some((4, false)),
            "kernel" => Some((4, true)),
            _ => None,
        };
    }
    if name == "embedding/embedding" {
        return Some((4, false));
    }
    if leaf == "embedding" {
        // Engram tables: 2-bit in the deployment mix, like Cactus's shipped archive.
        return Some((low, false));
    }
    if leaf.starts_with("mhc_phi") {
        return Some((4, true));
    }
    if leaf == "kernel" {
        return Some((low, true));
    }
    None
}

/// In-place normalised fast Walsh-Hadamard transform (its own inverse).
fn fwht(v: &mut [f32]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    v.iter_mut().for_each(|x| *x *= s);
}

fn codebook(bits: usize) -> Vec<f32> {
    let s = 1.0 / (CQ_GROUP as f32).sqrt();
    match bits {
        2 => CB2.iter().map(|c| c * s).collect(),
        _ => CB4.iter().map(|c| c * s).collect(),
    }
}

/// View `t` as rows along its reduction axis: `(rows, cols)` with the reduction axis last.
fn cq_rows(t: &HostTensor, transpose: bool) -> (Vec<f32>, usize, usize) {
    let nd = t.shape.len();
    let cols_in = t.shape[nd - 1];
    if !transpose {
        return (t.data.clone(), t.data.len() / cols_in, cols_in);
    }
    // [..., a, b] -> [..., b, a]
    let (a, b) = (t.shape[nd - 2], t.shape[nd - 1]);
    let lead = t.data.len() / (a * b);
    let mut out = vec![0f32; t.data.len()];
    for l in 0..lead {
        for i in 0..a {
            for j in 0..b {
                out[l * a * b + j * a + i] = t.data[l * a * b + i * b + j];
            }
        }
    }
    (out, lead * b, a)
}

fn cq_encode(t: &HostTensor, bits: usize, transpose: bool) -> (Vec<u8>, Vec<f32>, usize, usize) {
    let (data, rows, cols) = cq_rows(t, transpose);
    let cb = codebook(bits);
    let padded = cols.div_ceil(CQ_GROUP) * CQ_GROUP;
    let mut codes = Vec::with_capacity(rows * padded);
    let mut norms = Vec::with_capacity(rows * padded / CQ_GROUP);
    let mut g = vec![0f32; CQ_GROUP];
    for r in 0..rows {
        for start in (0..padded).step_by(CQ_GROUP) {
            for (k, x) in g.iter_mut().enumerate() {
                let c = start + k;
                *x = if c < cols { data[r * cols + c] } else { 0.0 };
            }
            fwht(&mut g);
            let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
            norms.push(half::f16::from_f32(norm).to_f32());
            let inv = 1.0 / norm.max(1e-12);
            for &x in &g {
                let u = x * inv;
                let best = cb.iter().enumerate().fold((0, f32::INFINITY), |b, (i, c)| if (u - c).abs() < b.1 { (i, (u - c).abs()) } else { b }).0;
                codes.push(best as u8);
            }
        }
    }
    let per = 8 / bits;
    let packed = codes.chunks(per).map(|ch| ch.iter().enumerate().fold(0u8, |acc, (i, &c)| acc | (c << (i * bits)))).collect();
    (packed, norms, rows, cols)
}

fn cq_decode(packed: &[u8], norms: &[f32], bits: usize, shape: &[usize], transpose: bool, rows: usize, cols: usize) -> Vec<f32> {
    let cb = codebook(bits);
    let per = 8 / bits;
    let mask = (1u8 << bits) - 1;
    let padded = cols.div_ceil(CQ_GROUP) * CQ_GROUP;
    let code = |i: usize| (packed[i / per] >> ((i % per) * bits)) & mask;
    let mut flat = vec![0f32; rows * cols];
    let mut g = vec![0f32; CQ_GROUP];
    for r in 0..rows {
        for (gi, start) in (0..padded).step_by(CQ_GROUP).enumerate() {
            let norm = norms[r * (padded / CQ_GROUP) + gi];
            for (k, x) in g.iter_mut().enumerate() {
                *x = cb[code(r * padded + start + k) as usize] * norm;
            }
            fwht(&mut g);
            for k in 0..CQ_GROUP.min(cols - start) {
                flat[r * cols + start + k] = g[k];
            }
        }
    }
    if !transpose {
        return flat;
    }
    // Back from [..., b, a] to [..., a, b].
    let nd = shape.len();
    let (a, b) = (shape[nd - 2], shape[nd - 1]);
    let lead = flat.len() / (a * b);
    let mut out = vec![0f32; flat.len()];
    for l in 0..lead {
        for j in 0..b {
            for i in 0..a {
                out[l * a * b + i * b + j] = flat[l * a * b + j * a + i];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_is_involution() {
        let mut v: Vec<f32> = (0..128).map(|i| (i as f32).sin()).collect();
        let orig = v.clone();
        fwht(&mut v);
        fwht(&mut v);
        assert!(v.iter().zip(&orig).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn cq_roundtrip_shape() {
        let mut rng = crate::lora::SplitMix(3);
        let t = HostTensor { shape: vec![2, 256, 3], data: (0..1536).map(|_| rng.normal()).collect() };
        let (c, n, r, k) = cq_encode(&t, 4, true);
        let back = cq_decode(&c, &n, 4, &t.shape, true, r, k);
        let err: f32 = back.iter().zip(&t.data).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / t.data.iter().map(|x| x * x).sum::<f32>();
        assert!(err < 0.02, "relative squared error {err}");
    }

    #[test]
    fn quant_roundtrip() {
        let data: Vec<f32> = (0..1000).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        for bits in [4, 8] {
            let (q, s, z) = quantize(&data, bits);
            let back = dequantize(&q, &s, &z, bits, data.len());
            let err = data.iter().zip(&back).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            let bound = 4.0 / ((1 << bits) - 1) as f32; // range / levels, with f16 slack
            assert!(err <= bound * 0.6, "{bits}-bit error {err}");
        }
    }
}
