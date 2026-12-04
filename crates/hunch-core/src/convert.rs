//! Convert a Hugging Face BERT checkpoint (safetensors + config.json + vocab.txt) to a bundle.

use crate::bundle::{Bundle, EncoderConfig, Header, ZeroShotConfig, FORMAT_VERSION};
use crate::error::{HunchError, Result};
use half::{bf16, f16};
use safetensors::{tensor::Dtype, SafeTensors};
use std::collections::BTreeMap;

pub struct HfSource<'a> {
    pub safetensors: &'a [u8],
    pub config_json: &'a str,
    pub vocab: &'a str,
    pub pooling: &'a str,
    pub lowercase: bool,
}

pub struct ConvertOptions {
    pub name: String,
    pub tier: String,
    pub source: String,
    pub source_license: String,
    pub max_len: usize,
    pub zero_shot: ZeroShotConfig,
}

fn read_f32(st: &SafeTensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let v = st
        .tensor(name)
        .map_err(|e| HunchError::Bundle(format!("{name}: {e}")))?;
    let d = v.data();
    let data = match v.dtype() {
        Dtype::F32 => d
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::F16 => d
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::BF16 => d
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        dt => {
            return Err(HunchError::Bundle(format!(
                "{name}: unsupported dtype {dt:?}"
            )))
        }
    };
    Ok((v.shape().to_vec(), data))
}

/// HF stores linear weights as `[out, in]`; we store `[in, out]`.
fn transpose(shape: &[usize], data: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let (r, c) = (shape[0], shape[1]);
    let mut out = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            out[j * r + i] = data[i * c + j];
        }
    }
    (vec![c, r], out)
}

pub fn convert_hf_bert(src: &HfSource, opts: &ConvertOptions) -> Result<Bundle> {
    let cfg: serde_json::Value = serde_json::from_str(src.config_json)?;
    let gu = |k: &str| {
        cfg.get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| HunchError::Bundle(format!("config missing {k}")))
    };
    let enc = EncoderConfig {
        vocab_size: gu("vocab_size")?,
        hidden: gu("hidden_size")?,
        layers: gu("num_hidden_layers")?,
        heads: gu("num_attention_heads")?,
        intermediate: gu("intermediate_size")?,
        max_position: gu("max_position_embeddings")?,
        type_vocab: gu("type_vocab_size").unwrap_or(2),
        ln_eps: cfg
            .get("layer_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-12),
        pooling: src.pooling.to_string(),
        max_len: opts.max_len.min(gu("max_position_embeddings")?),
    };
    let st =
        SafeTensors::deserialize(src.safetensors).map_err(|e| HunchError::Bundle(e.to_string()))?;
    // Some checkpoints prefix names with `bert.`.
    let prefix = if st.names().iter().any(|n| n.starts_with("bert.")) {
        "bert."
    } else {
        ""
    };
    let mut t = BTreeMap::new();
    let mut put = |dst: &str, src_name: &str, linear: bool| -> Result<()> {
        let (s, d) = read_f32(&st, &format!("{prefix}{src_name}"))?;
        let (s, d) = if linear { transpose(&s, &d) } else { (s, d) };
        t.insert(dst.to_string(), (s, d));
        Ok(())
    };
    put(
        "embeddings.word",
        "embeddings.word_embeddings.weight",
        false,
    )?;
    put(
        "embeddings.position",
        "embeddings.position_embeddings.weight",
        false,
    )?;
    put(
        "embeddings.token_type",
        "embeddings.token_type_embeddings.weight",
        false,
    )?;
    put("embeddings.ln.gamma", "embeddings.LayerNorm.weight", false)?;
    put("embeddings.ln.beta", "embeddings.LayerNorm.bias", false)?;
    for i in 0..enc.layers {
        let s = format!("encoder.layer.{i}");
        let d = format!("encoder.layer.{i}");
        for (dst, src_n) in [
            ("q", "attention.self.query"),
            ("k", "attention.self.key"),
            ("v", "attention.self.value"),
            ("attn_out", "attention.output.dense"),
            ("inter", "intermediate.dense"),
            ("out", "output.dense"),
        ] {
            put(
                &format!("{d}.{dst}.weight"),
                &format!("{s}.{src_n}.weight"),
                true,
            )?;
            put(
                &format!("{d}.{dst}.bias"),
                &format!("{s}.{src_n}.bias"),
                false,
            )?;
        }
        for (dst, src_n) in [
            ("attn_ln", "attention.output.LayerNorm"),
            ("out_ln", "output.LayerNorm"),
        ] {
            put(
                &format!("{d}.{dst}.gamma"),
                &format!("{s}.{src_n}.weight"),
                false,
            )?;
            put(
                &format!("{d}.{dst}.beta"),
                &format!("{s}.{src_n}.bias"),
                false,
            )?;
        }
    }
    let base_id = format!("{}@{:016x}", opts.name, crate::util::fnv1a(src.safetensors));
    let mut bundle = Bundle {
        header: Header {
            format: FORMAT_VERSION,
            name: opts.name.clone(),
            tier: opts.tier.clone(),
            source: opts.source.clone(),
            source_license: opts.source_license.clone(),
            encoder: enc,
            lowercase: src.lowercase,
            zero_shot: opts.zero_shot.clone(),
            span_head: None,
            tasks: BTreeMap::new(),
            quant: BTreeMap::new(),
            base_id,
        },
        tensors: t,
    };
    bundle.set_vocab_text(src.vocab);
    Ok(bundle)
}
