//! Decision and span heads. Both sit on top of a frozen encoder.

use crate::bert::{gelu_t2, l2_normalize, tensor1, tensor2, Dense};
use crate::bundle::Bundle;
use crate::error::Result;
use burn::module::{Module, Param};
use burn::prelude::*;

pub type Export = Vec<(String, Vec<usize>, Vec<f32>)>;

/// Prototype classifier: `logits = scale * cos(q + q·P, proto_k) + bias_k`.
///
/// Zero-shot it is `P = 0`, `proto_k = embed(criteria_k)`, `bias = 0`.
#[derive(Module, Debug)]
pub struct ChoiceHead {
    pub proj: Param<Tensor<2>>,
    pub protos: Param<Tensor<2>>,
    pub bias: Param<Tensor<1>>,
    pub log_scale: Param<Tensor<1>>,
}

impl ChoiceHead {
    pub fn zero_shot(protos: &[Vec<f32>], scale: f32, device: &Device) -> Self {
        let d = protos[0].len();
        let k = protos.len();
        let flat: Vec<f32> = protos.iter().flatten().copied().collect();
        Self {
            proj: Param::from_tensor(Tensor::zeros([d, d], device)),
            protos: Param::from_tensor(tensor2(device, &[k, d], &flat)),
            bias: Param::from_tensor(Tensor::zeros([k], device)),
            log_scale: Param::from_tensor(tensor1(device, &[scale.ln()])),
        }
    }

    /// `q`: normalized pooled embeddings `[n, d]` -> logits `[n, k]`.
    pub fn forward(&self, q: Tensor<2>) -> Tensor<2> {
        let q2 = l2_normalize(q.clone() + q.matmul(self.proj.val()));
        let p = l2_normalize(self.protos.val());
        let sims = q2.matmul(p.transpose());
        sims * self.log_scale.val().exp().unsqueeze_dim::<2>(0)
            + self.bias.val().unsqueeze_dim::<2>(0)
    }

    pub fn export(&self, prefix: &str, out: &mut Export) {
        for (n, t) in [("proj", self.proj.val()), ("protos", self.protos.val())] {
            out.push((
                format!("{prefix}.{n}"),
                t.dims().to_vec(),
                t.into_data().try_to_vec::<f32>().unwrap(),
            ));
        }
        for (n, t) in [
            ("bias", self.bias.val()),
            ("log_scale", self.log_scale.val()),
        ] {
            out.push((
                format!("{prefix}.{n}"),
                t.dims().to_vec(),
                t.into_data().try_to_vec::<f32>().unwrap(),
            ));
        }
    }

    pub fn load(b: &Bundle, prefix: &str, device: &Device) -> Result<Self> {
        let g2 = |n: &str| -> Result<Tensor<2>> {
            let (s, d) = b.get(&format!("{prefix}.{n}"))?;
            Ok(tensor2(device, s, d))
        };
        let g1 = |n: &str| -> Result<Tensor<1>> {
            let (_, d) = b.get(&format!("{prefix}.{n}"))?;
            Ok(tensor1(device, d))
        };
        Ok(Self {
            proj: Param::from_tensor(g2("proj")?),
            protos: Param::from_tensor(g2("protos")?),
            bias: Param::from_tensor(g1("bias")?),
            log_scale: Param::from_tensor(g1("log_scale")?),
        })
    }

    /// Re-create the head on another device (e.g. after training on an autodiff device).
    pub fn to_plain(&self, device: &Device) -> Self {
        let mut ex = Export::new();
        self.export("h", &mut ex);
        let get = |n: &str| ex.iter().find(|e| e.0 == format!("h.{n}")).unwrap();
        let (_, s, d) = get("proj");
        let proj = tensor2(device, s, d);
        let (_, s, d) = get("protos");
        let protos = tensor2(device, s, d);
        Self {
            proj: Param::from_tensor(proj),
            protos: Param::from_tensor(protos),
            bias: Param::from_tensor(tensor1(device, &get("bias").2)),
            log_scale: Param::from_tensor(tensor1(device, &get("log_scale").2)),
        }
    }
}

/// Label-conditioned span scorer (GLiNER-style), over word-level candidate spans.
#[derive(Module, Debug)]
pub struct SpanHead {
    pub start: Dense,
    pub end: Dense,
    pub width: Param<Tensor<2>>,
    pub span_out: Dense,
    pub label_in: Dense,
    pub label_out: Dense,
    pub bias: Param<Tensor<1>>,
}

/// Candidate spans for one text: word indices `(i, j)` inclusive with `j - i < max_width`.
pub fn candidates(n_words: usize, max_width: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for i in 0..n_words {
        for w in 0..max_width {
            let j = i + w;
            if j >= n_words {
                break;
            }
            v.push((i, j));
        }
    }
    v
}

impl SpanHead {
    pub fn new(d: usize, h: usize, max_width: usize, device: &Device, seed: u64) -> Self {
        let mut rng = crate::util::Rng::new(seed ^ 77);
        let w: Vec<f32> = (0..max_width * h).map(|_| rng.normal() * 0.02).collect();
        Self {
            start: Dense::new(d, h, device, seed + 1),
            end: Dense::new(d, h, device, seed + 2),
            width: Param::from_tensor(tensor2(device, &[max_width, h], &w)),
            span_out: Dense::new(h, h, device, seed + 3),
            label_in: Dense::new(d, h, device, seed + 4),
            label_out: Dense::new(h, h, device, seed + 5),
            bias: Param::from_tensor(tensor1(device, &[-2.0])),
        }
    }

    pub fn hidden(&self) -> usize {
        self.span_out.weight.val().dims()[1]
    }

    /// Span representations. `ws`, `we`: `[n_words, d]` first/last-subtoken word vectors;
    /// `ci`, `cj`: start/end word index of each candidate; `widths`: `cj - ci`.
    /// Start/end projections run once per word, then get gathered per candidate.
    pub fn span_reps(
        &self,
        ws: Tensor<2>,
        we: Tensor<2>,
        ci: Tensor<1, Int>,
        cj: Tensor<1, Int>,
        widths: Tensor<1, Int>,
    ) -> Tensor<2> {
        let s = self.start.forward2(ws).select(0, ci);
        let e = self.end.forward2(we).select(0, cj);
        let wemb = self.width.val().select(0, widths);
        self.span_out.forward2(gelu_t2(s + e + wemb))
    }

    pub fn label_reps(&self, labels: Tensor<2>) -> Tensor<2> {
        self.label_out
            .forward2(gelu_t2(self.label_in.forward2(labels)))
    }

    /// Logits `[n_spans, n_labels]`.
    pub fn logits(&self, spans: Tensor<2>, labels: Tensor<2>) -> Tensor<2> {
        let h = self.hidden() as f32;
        spans.matmul(labels.transpose()).div_scalar(h.sqrt())
            + self.bias.val().unsqueeze_dim::<2>(0)
    }

    pub fn export(&self, prefix: &str, out: &mut Export) {
        self.start.export(&format!("{prefix}.start"), out);
        self.end.export(&format!("{prefix}.end"), out);
        self.span_out.export(&format!("{prefix}.span_out"), out);
        self.label_in.export(&format!("{prefix}.label_in"), out);
        self.label_out.export(&format!("{prefix}.label_out"), out);
        let w = self.width.val();
        out.push((
            format!("{prefix}.width"),
            w.dims().to_vec(),
            w.into_data().try_to_vec::<f32>().unwrap(),
        ));
        let b = self.bias.val();
        out.push((
            format!("{prefix}.bias"),
            b.dims().to_vec(),
            b.into_data().try_to_vec::<f32>().unwrap(),
        ));
    }

    pub fn load(b: &Bundle, prefix: &str, device: &Device) -> Result<Self> {
        let (ws, w) = b.get(&format!("{prefix}.width"))?;
        let (_, bias) = b.get(&format!("{prefix}.bias"))?;
        Ok(Self {
            start: Dense::load(b, &format!("{prefix}.start"), device)?,
            end: Dense::load(b, &format!("{prefix}.end"), device)?,
            width: Param::from_tensor(tensor2(device, ws, w)),
            span_out: Dense::load(b, &format!("{prefix}.span_out"), device)?,
            label_in: Dense::load(b, &format!("{prefix}.label_in"), device)?,
            label_out: Dense::load(b, &format!("{prefix}.label_out"), device)?,
            bias: Param::from_tensor(tensor1(device, bias)),
        })
    }

    /// Copy weights onto `device` (detached from any autodiff graph).
    pub fn copy_to(&self, device: &Device) -> Self {
        let mut ex = Export::new();
        self.export("s", &mut ex);
        let mut b = Bundle {
            header: dummy_header(),
            tensors: Default::default(),
        };
        for (n, s, d) in ex {
            b.tensors.insert(n, (s, d));
        }
        Self::load(&b, "s", device).expect("span head copy")
    }
}

pub(crate) fn dummy_header() -> crate::bundle::Header {
    crate::bundle::Header {
        format: 1,
        name: String::new(),
        tier: String::new(),
        source: String::new(),
        source_license: String::new(),
        encoder: crate::bundle::EncoderConfig {
            vocab_size: 0,
            hidden: 0,
            layers: 0,
            heads: 0,
            intermediate: 0,
            max_position: 0,
            type_vocab: 0,
            ln_eps: 0.0,
            pooling: String::new(),
            max_len: 0,
        },
        lowercase: true,
        zero_shot: Default::default(),
        span_head: None,
        tasks: Default::default(),
        quant: Default::default(),
        base_id: String::new(),
    }
}
