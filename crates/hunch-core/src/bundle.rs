//! The `.hunch` bundle: a single safetensors file.
//!
//! * `__metadata__["hunch"]` holds the JSON [`Header`].
//! * Quantized tensors are stored as packed `U8` data plus a `<name>::scale` F16 tensor
//!   (group-wise symmetric quantization). Their original shape lives in `Header.quant`.
//! * Everything else is stored as F32.
//!
//! Because it is plain safetensors, any safetensors tool can inspect a bundle.

use crate::error::{HunchError, Result};
use half::f16;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quant {
    F32,
    F16,
    Int8,
    Int4,
}

impl std::str::FromStr for Quant {
    type Err = HunchError;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" => Quant::F32,
            "f16" => Quant::F16,
            "int8" | "q8" => Quant::Int8,
            "int4" | "q4" => Quant::Int4,
            _ => return Err(HunchError::invalid(format!("unknown quantization `{s}`"))),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EncoderConfig {
    pub vocab_size: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub max_position: usize,
    pub type_vocab: usize,
    pub ln_eps: f64,
    /// `cls` or `mean`.
    pub pooling: String,
    /// Max tokens per input for this tier.
    pub max_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ZeroShotConfig {
    /// Logit scale applied to cosine similarities for choice/score.
    pub scale: f32,
    /// Logit scale for noul (true vs false) comparisons.
    pub noul_scale: f32,
}

impl Default for ZeroShotConfig {
    fn default() -> Self {
        Self {
            scale: 30.0,
            noul_scale: 30.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpanHeadConfig {
    pub hidden: usize,
    pub max_width: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantInfo {
    pub bits: u8,
    pub group: usize,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRecord {
    /// Jev-style question definitions this task was trained for.
    pub questions: serde_json::Map<String, serde_json::Value>,
    /// Evaluation metrics on the validation split, per question.
    #[serde(default)]
    pub metrics: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    pub examples: usize,
    #[serde(default)]
    pub method: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub format: u32,
    pub name: String,
    pub tier: String,
    /// Where the encoder weights came from (e.g. `BAAI/bge-small-en-v1.5`).
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub source_license: String,
    pub encoder: EncoderConfig,
    pub lowercase: bool,
    #[serde(default)]
    pub zero_shot: ZeroShotConfig,
    #[serde(default)]
    pub span_head: Option<SpanHeadConfig>,
    #[serde(default)]
    pub tasks: BTreeMap<String, TaskRecord>,
    #[serde(default)]
    pub quant: BTreeMap<String, QuantInfo>,
    /// Identifier of the base model this bundle derives from.
    #[serde(default)]
    pub base_id: String,
}

/// An in-memory bundle: header + f32 tensors.
#[derive(Debug, Clone)]
pub struct Bundle {
    pub header: Header,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Bundle {
    pub fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.tensors
            .get(name)
            .ok_or_else(|| HunchError::Bundle(format!("missing tensor `{name}`")))
    }

    pub fn vocab_text(&self) -> Result<String> {
        let (_, v) = self.get("tokenizer.vocab")?;
        let bytes: Vec<u8> = v.iter().map(|x| *x as u8).collect();
        String::from_utf8(bytes).map_err(|e| HunchError::Bundle(e.to_string()))
    }

    pub fn set_vocab_text(&mut self, vocab: &str) {
        let data: Vec<f32> = vocab.bytes().map(|b| b as f32).collect();
        self.tensors
            .insert("tokenizer.vocab".into(), (vec![data.len()], data));
    }

    /// Serialize. Tensors matching `quantizable` are quantized with `quant`.
    pub fn to_bytes(&self, quant: Quant) -> Result<Vec<u8>> {
        let mut header = self.header.clone();
        header.quant.clear();
        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, (shape, data)) in &self.tensors {
            if name == "tokenizer.vocab" {
                let bytes: Vec<u8> = data.iter().map(|x| *x as u8).collect();
                owned.push((name.clone(), Dtype::U8, shape.clone(), bytes));
                continue;
            }
            let numel: usize = shape.iter().product();
            let quantize = shape.len() == 2 && numel >= 4096 && !name.ends_with("::scale");
            match (quant, quantize) {
                (Quant::Int8 | Quant::Int4, true) => {
                    let bits = if quant == Quant::Int8 { 8 } else { 4 };
                    let group = if bits == 8 { 64 } else { 32 };
                    let (q, scales) = quantize_groups(data, bits, group);
                    header.quant.insert(
                        name.clone(),
                        QuantInfo {
                            bits,
                            group,
                            shape: shape.clone(),
                        },
                    );
                    owned.push((name.clone(), Dtype::U8, vec![q.len()], q));
                    let sb: Vec<u8> = scales
                        .iter()
                        .flat_map(|s| f16::from_f32(*s).to_le_bytes())
                        .collect();
                    owned.push((format!("{name}::scale"), Dtype::F16, vec![scales.len()], sb));
                }
                (Quant::F16, true) => {
                    let b: Vec<u8> = data
                        .iter()
                        .flat_map(|x| f16::from_f32(*x).to_le_bytes())
                        .collect();
                    owned.push((name.clone(), Dtype::F16, shape.clone(), b));
                }
                _ => {
                    let b: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                    owned.push((name.clone(), Dtype::F32, shape.clone(), b));
                }
            }
        }
        let views: Vec<(String, TensorView)> = owned
            .iter()
            .map(|(n, dt, s, b)| {
                Ok((
                    n.clone(),
                    TensorView::new(*dt, s.clone(), b)
                        .map_err(|e| HunchError::Bundle(e.to_string()))?,
                ))
            })
            .collect::<Result<_>>()?;
        let mut meta = HashMap::new();
        meta.insert("hunch".to_string(), serde_json::to_string(&header)?);
        safetensors::serialize(views, Some(meta)).map_err(|e| HunchError::Bundle(e.to_string()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (_, meta) =
            SafeTensors::read_metadata(bytes).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let header_json = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("hunch"))
            .ok_or_else(|| {
                HunchError::Bundle("not a .hunch bundle (missing `hunch` metadata)".into())
            })?;
        let header: Header = serde_json::from_str(header_json)?;
        if header.format > FORMAT_VERSION {
            return Err(HunchError::Bundle(format!(
                "bundle format {} is newer than supported {}",
                header.format, FORMAT_VERSION
            )));
        }
        let st = SafeTensors::deserialize(bytes).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let mut tensors = BTreeMap::new();
        for (name, view) in st.tensors() {
            if name.ends_with("::scale") {
                continue;
            }
            if name == "tokenizer.vocab" {
                let data: Vec<f32> = view.data().iter().map(|b| *b as f32).collect();
                tensors.insert(name, (view.shape().to_vec(), data));
                continue;
            }
            if let Some(q) = header.quant.get(&name) {
                let sv = st
                    .tensor(&format!("{name}::scale"))
                    .map_err(|e| HunchError::Bundle(e.to_string()))?;
                let scales: Vec<f32> = sv
                    .data()
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                let numel: usize = q.shape.iter().product();
                let data = dequantize_groups(view.data(), &scales, q.bits, q.group, numel);
                tensors.insert(name, (q.shape.clone(), data));
                continue;
            }
            let data: Vec<f32> = match view.dtype() {
                Dtype::F32 => view
                    .data()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                Dtype::F16 => view
                    .data()
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect(),
                dt => {
                    return Err(HunchError::Bundle(format!(
                        "unsupported dtype {dt:?} for `{name}`"
                    )))
                }
            };
            tensors.insert(name, (view.shape().to_vec(), data));
        }
        Ok(Self { header, tensors })
    }

    /// Parse only the header (cheap).
    pub fn read_header(bytes: &[u8]) -> Result<Header> {
        let (_, meta) =
            SafeTensors::read_metadata(bytes).map_err(|e| HunchError::Bundle(e.to_string()))?;
        let j = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("hunch"))
            .ok_or_else(|| HunchError::Bundle("not a .hunch bundle".into()))?;
        Ok(serde_json::from_str(j)?)
    }
}

/// Symmetric group-wise quantization. Returns packed bytes and one scale per group.
pub fn quantize_groups(data: &[f32], bits: u8, group: usize) -> (Vec<u8>, Vec<f32>) {
    let qmax = if bits == 8 { 127.0 } else { 7.0 };
    let mut scales = Vec::with_capacity(data.len().div_ceil(group));
    let mut qs: Vec<i8> = Vec::with_capacity(data.len());
    for chunk in data.chunks(group) {
        let amax = chunk.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale = if amax == 0.0 { 1.0 } else { amax / qmax };
        // round-trip scale through f16 so quantization uses the stored value
        let scale = f16::from_f32(scale).to_f32().max(f32::MIN_POSITIVE);
        scales.push(scale);
        for x in chunk {
            qs.push((x / scale).round().clamp(-qmax, qmax) as i8);
        }
    }
    let packed = if bits == 8 {
        qs.iter().map(|q| *q as u8).collect()
    } else {
        qs.chunks(2)
            .map(|p| {
                let lo = (p[0] & 0x0f) as u8;
                let hi = (p.get(1).copied().unwrap_or(0) & 0x0f) as u8;
                lo | (hi << 4)
            })
            .collect()
    };
    (packed, scales)
}

pub fn dequantize_groups(
    packed: &[u8],
    scales: &[f32],
    bits: u8,
    group: usize,
    numel: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(numel);
    for i in 0..numel {
        let q: i8 = if bits == 8 {
            packed[i] as i8
        } else {
            let b = packed[i / 2];
            let n = if i % 2 == 0 { b & 0x0f } else { b >> 4 };
            // sign-extend 4-bit
            ((n << 4) as i8) >> 4
        };
        out.push(q as f32 * scales[i / group]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int4_roundtrip_close() {
        let data: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin()).collect();
        let (p, s) = quantize_groups(&data, 4, 32);
        let d = dequantize_groups(&p, &s, 4, 32, data.len());
        let err: f32 = data
            .iter()
            .zip(&d)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        assert!(err < 0.08, "{err}");
    }

    #[test]
    fn int8_roundtrip_close() {
        let data: Vec<f32> = (0..300).map(|i| ((i as f32) * 0.11).cos() * 3.0).collect();
        let (p, s) = quantize_groups(&data, 8, 64);
        let d = dequantize_groups(&p, &s, 8, 64, data.len());
        let err: f32 = data
            .iter()
            .zip(&d)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        assert!(err < 0.02, "{err}");
    }
}
