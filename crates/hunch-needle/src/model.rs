//! Needle 3 forward pass in Burn, mirroring `cactus/model/architecture.py`.
//!
//! Full-sequence (no KV cache yet), float32, no fake quantization. Runs on any Burn device:
//! `Device::flex()` on CPU, `Device::wgpu(..)` on WebGPU.

use crate::config::{
    ladder_layers, Config, ENGRAM_CONV_TAPS, ENGRAM_ORDERS, ENGRAM_SUB_DIM, HADA_COND_RANK,
    SINKHORN_ITERS,
};
use crate::error::Result;
use crate::lora::{Adapter, LayerLora};
use crate::weights::{Checkpoint, HostTensor};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax};

const EPS: f64 = 1e-6;
const MASKED: f32 = -1e9;
const ENGRAM_SEED: u32 = 0x9E37_79B9;
const ENGRAM_PRIME: u32 = 0x0100_0193;

fn up<const D: usize>(dev: &Device, t: &HostTensor) -> Tensor<D> {
    assert_eq!(t.shape.len(), D, "rank mismatch for shape {:?}", t.shape);
    Tensor::from_data(TensorData::new(t.data.clone(), t.shape.clone()), dev)
}

fn row(dev: &Device, data: &[f32]) -> Tensor<1> {
    Tensor::from_data(TensorData::new(data.to_vec(), [data.len()]), dev)
}

/// `[B, T, i] @ [i, o]`.
fn linear(x: Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    let [b, t, i] = x.dims();
    let o = w.dims()[1];
    mm2(x.reshape([b * t, i]), w.clone()).reshape([b, t, o])
}

/// Whether to use Hunch's matmul kernel for tensors on this device (see `matmul.rs`).
#[inline]
fn custom_mm(_d: &Device) -> bool {
    #[cfg(feature = "wgpu")]
    {
        crate::matmul::enabled() && *_d != Device::flex()
    }
    #[cfg(not(feature = "wgpu"))]
    false
}

/// `[B, M, K] x [B or 1, K, N]`.
fn mm3(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    #[cfg(feature = "wgpu")]
    if custom_mm(&a.device()) && (b.dims()[0] == a.dims()[0] || b.dims()[0] == 1) {
        return crate::matmul::bmm(a, b);
    }
    a.matmul(b)
}

fn mm2(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    if !custom_mm(&a.device()) {
        return a.matmul(b);
    }
    let [m, _] = a.dims();
    let n = b.dims()[1];
    mm3(a.unsqueeze::<3>(), b.unsqueeze::<3>()).reshape([m, n])
}

/// 4-D matmul with matching (or unit) leading dims, merged into one batch.
fn mm4(a: Tensor<4>, b: Tensor<4>) -> Tensor<4> {
    let [a0, a1, m, k] = a.dims();
    let [b0, b1, _, n] = b.dims();
    if !custom_mm(&a.device()) || (a0, a1) != (b0, b1) {
        return a.matmul(b);
    }
    mm3(a.reshape([a0 * a1, m, k]), b.reshape([b0 * b1, k, n])).reshape([a0, a1, m, n])
}

/// Zero-centred RMSNorm: `(1 + scale) * x / rms(x)` over the last axis.
fn zc_norm<const D: usize>(x: Tensor<D>, scale: &Tensor<1>) -> Tensor<D> {
    let rms = x.clone().powi_scalar(2).mean_dim(D - 1).add_scalar(EPS).sqrt();
    x.div(rms).mul(scale.clone().add_scalar(1.0).unsqueeze::<D>())
}

/// `x / rms(x)` over the last axis.
fn rms_unit<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let rms = x.clone().powi_scalar(2).mean_dim(D - 1).add_scalar(EPS).sqrt();
    x.div(rms)
}

/// Doubly-stochastic projection of `[.., n, n]` logits.
///
/// The reference alternates log-space row/column normalisation. Exponentiating once and
/// alternating plain row/column division is the same map with far fewer reductions; the
/// logits are bounded (`a_res * res + b_res`), so `exp` cannot overflow.
fn sinkhorn(l: Tensor<4>) -> Tensor<4> {
    // Subtracting the row max first keeps exp in range without changing the result.
    let mut k = l.clone().sub(l.max_dim(3)).exp();
    for _ in 0..SINKHORN_ITERS {
        k = k.clone().div(k.sum_dim(3));
        k = k.clone().div(k.sum_dim(2));
    }
    k
}

struct Attention {
    /// `[q | k | v | gate]` projections side by side: one matmul instead of four.
    qkvg: Tensor<2>,
    out: Tensor<2>,
    /// `[q | k | v]` conv taps side by side.
    qkv_taps: Tensor<2>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
}

struct HadamardMlp {
    w: [(Tensor<2>, Tensor<2>); 3],
    d1: Tensor<1>,
    d2: Tensor<1>,
    b2: Tensor<1>,
    d3: Tensor<1>,
    d4: Tensor<1>,
    cond_u: Tensor<2>,
    cond_v: Tensor<2>,
    /// Packed parameters for the fused GPU kernel: `[d1, d2, b2, d3, d4]` and the six factors.
    packed: Option<(Tensor<2>, Tensor<3>)>,
}

struct Mhc {
    /// `[phi_pre | phi_post | phi_res]`: one matmul instead of three.
    phi: Tensor<2>,
    b_pre: Tensor<1>,
    b_post: Tensor<1>,
    b_res: Tensor<2>,
    a_pre: f32,
    a_post: f32,
    a_res: f32,
}

struct Layer {
    norm0: Tensor<1>,
    post_attn_norm: Tensor<1>,
    pre_hada_norm: Tensor<1>,
    attn_gate: f32,
    attn: Attention,
    mlp: HadamardMlp,
    mhc: Mhc,
}

/// Attention pooling over the embedding row and every block's hidden state.
struct ProbeHead {
    /// `[L + 1, k, d]`, `[L + 1, k]`, `[q, d]`, `[q, L + 1, k]` on the host; rows are sliced per depth.
    probes: HostTensor,
    gain: HostTensor,
    query: HostTensor,
    row_bias: HostTensor,
}

struct Engram {
    /// `[tables * slots, sub_dim]`, kept on the host in f16: it is only ever read row by row,
    /// so the fetched rows are uploaded per step instead of holding 57 MB per site on the GPU.
    table: Vec<half::f16>,
    key: Tensor<2>,
    value: Tensor<2>,
    taps: Tensor<2>,
}

pub struct Needle {
    pub config: Config,
    device: Device,
    embedding: Tensor<2>,
    embedding_t: Tensor<2>,
    final_norm: Tensor<1>,
    layers: Vec<Layer>,
    engrams: Vec<Engram>,
    perm1: Tensor<1, Int>,
    perm2: Tensor<1, Int>,
    /// Per lane: the mHC read/write offsets (`8 * onehot - 4`, `-4 * (1 - onehot)`).
    lane_offsets: Vec<(Tensor<1>, Tensor<1>)>,
    /// Both permutations as floats `[2, n]`, for the fused kernel.
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    perms_f: Tensor<2>,
    /// Probe-pool head (`confidence_head` in the checkpoint), used for embeddings.
    probe: Option<ProbeHead>,
    /// Attached LoRA adapter, applied on the fly (see [`Needle::merge_adapter`]).
    pub adapter: Option<Adapter>,
    /// Training mode: custom kernels off so gradients flow.
    pub training: bool,
    /// Use the custom CubeCL kernels (any non-Flex device when built with `wgpu`).
    fused: bool,
}

/// Intermediate values for parity checks.
pub struct Trace {
    pub input_embeddings: Tensor<3>,
    pub engram_k: Vec<Tensor<3>>,
    pub engram_v: Vec<Tensor<3>>,
    /// Lane-mean stream after each layer, `[B, T, d]`.
    pub layer_hidden: Vec<Tensor<3>>,
    pub final_hidden: Tensor<3>,
    pub logits: Tensor<3>,
}

/// What [`Needle::extend`] returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Logits for the last real token only, `[1, 1, vocab]`.
    Last,
    /// Logits for every position of the padded chunk, `[1, bucket, vocab]`.
    All,
    /// Every position plus intermediates.
    Trace,
}

/// Decode state for one sequence: a fixed-capacity KV cache plus the causal-conv tails.
#[derive(Clone)]
pub struct State {
    pub capacity: usize,
    /// Tokens consumed so far.
    pub pos: usize,
    history: Vec<u32>,
    layers: Vec<usize>,
    /// Per selected layer: keys `[1, kvh, C, qk]`, values `[1, kvh, C, vd]` (post-RoPE keys).
    kv: Vec<(Tensor<4>, Tensor<4>)>,
    /// Per selected layer: last `taps - 1` pre-conv q/k/v rows.
    conv_tail: Vec<Tensor<3>>,
    /// Per Engram site: last `(taps - 1) * dilation` pre-conv value rows.
    engram_tail: Vec<Tensor<3>>,
}

struct AttnCtx<'a> {
    layer: usize,
    mask: &'a Tensor<4>,
    rope: (&'a Tensor<4>, &'a Tensor<4>),
    cache: &'a mut (Tensor<4>, Tensor<4>),
    conv_tail: &'a mut Tensor<3>,
    place: Option<&'a (Tensor<4>, Tensor<4>)>,
    conv_rows: Option<&'a Tensor<3>>,
}

const PAD_ID: u32 = 0;
/// Chunks up to this many tokens use the fused attention-rows kernel on GPU.
const FUSED_ATTN_MAX_ROWS: usize = 16;
const ENGRAM_DILATION: usize = 3;

/// The Hadamard MLP's two fixed permutations (numpy `RandomState(11)` / `RandomState(13)`
/// `.permutation(1024)` in the reference), as little-endian u16.
const HADA_PERMS: &[u8] = include_bytes!("hada_perms.bin");

impl Needle {
    /// Load from a checkpoint using the built-in Hadamard permutations.
    pub fn from_checkpoint(ck: &Checkpoint, device: &Device) -> Result<Self> {
        let all: Vec<i32> = HADA_PERMS.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as i32).collect();
        let (p1, p2) = all.split_at(all.len() / 2);
        Self::load(ck, (p1, p2), device)
    }

    /// `perms` are the two Hadamard MLP permutations (numpy `RandomState(11/13).permutation(n)`).
    pub fn load(ck: &Checkpoint, perms: (&[i32], &[i32]), device: &Device) -> Result<Self> {
        let cfg = ck.config.clone();
        let dev = device;
        let g = |n: &str| ck.get(n);
        let at = |n: &str, l: usize| -> Result<HostTensor> { Ok(g(n)?.index0(l)) };
        let s = "stack/layers/block";
        let scalar = |n: &str, l: usize| -> Result<f32> { Ok(g(n)?.data[l]) };

        let fused = cfg!(feature = "wgpu") && *device != Device::flex() && cfg.mhc_lanes == 4 && gpu_shapes_ok(&cfg);
        // Browsers cannot autotune Burn's matmul and its fallback is slow there: use ours.
        #[cfg(feature = "wgpu")]
        if *device != Device::flex() && (cfg!(target_arch = "wasm32") || std::env::var("HUNCH_MATMUL").as_deref() == Ok("custom")) {
            crate::matmul::set_enabled(true);
        }
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let a = |n: &str| at(&format!("{s}/self_attn/{n}"), l);
            let h = |n: &str| at(&format!("{s}/hadamard_mlp/{n}"), l);
            let attn = Attention {
                qkvg: up(dev, &hcat(&[
                    a("q_proj/kernel")?,
                    a("k_proj/kernel")?,
                    a("v_proj/kernel")?,
                    a("gate_proj/kernel")?,
                ])),
                out: up(dev, &a("out_proj/kernel")?),
                qkv_taps: up(dev, &hcat(&[a("q_taps")?, a("k_taps")?, a("v_taps")?])),
                q_norm: up(dev, &a("q_norm/scale")?),
                k_norm: up(dev, &a("k_norm/scale")?),
            };
            let mlp = HadamardMlp {
                w: [
                    (up(dev, &h("w1a")?), up(dev, &h("w1b")?)),
                    (up(dev, &h("w2a")?), up(dev, &h("w2b")?)),
                    (up(dev, &h("w3a")?), up(dev, &h("w3b")?)),
                ],
                d1: up(dev, &h("d1")?),
                d2: up(dev, &h("d2")?),
                b2: up(dev, &h("b2")?),
                d3: up(dev, &h("d3")?),
                d4: up(dev, &h("d4")?),
                cond_u: up(dev, &h("cond_u")?),
                cond_v: up(dev, &h("cond_v")?),
                packed: None,
            };
            let mut mlp = mlp;
            if fused {
                let cat = |names: &[&str]| -> Result<HostTensor> {
                    let parts: Vec<HostTensor> = names.iter().map(|n| h(n)).collect::<Result<_>>()?;
                    let mut shape = parts[0].shape.clone();
                    shape.insert(0, parts.len());
                    Ok(HostTensor { shape, data: parts.into_iter().flat_map(|p| p.data).collect() })
                };
                mlp.packed = Some((
                    up(dev, &cat(&["d1", "d2", "b2", "d3", "d4"])?),
                    up(dev, &cat(&["w1a", "w1b", "w2a", "w2b", "w3a", "w3b"])?),
                ));
            }
            let mhc = Mhc {
                phi: up(dev, &hcat(&[
                    at("stack/mhc_phi_pre", l)?,
                    at("stack/mhc_phi_post", l)?,
                    at("stack/mhc_phi_res", l)?,
                ])),
                b_pre: up(dev, &at("stack/mhc_b_pre", l)?),
                b_post: up(dev, &at("stack/mhc_b_post", l)?),
                b_res: up(dev, &at("stack/mhc_b_res", l)?),
                a_pre: scalar("stack/mhc_a_pre", l)?,
                a_post: scalar("stack/mhc_a_post", l)?,
                a_res: scalar("stack/mhc_a_res", l)?,
            };
            layers.push(Layer {
                norm0: up(dev, &at(&format!("{s}/ZCRMSNorm_0/scale"), l)?),
                post_attn_norm: up(dev, &at(&format!("{s}/post_attn_norm/scale"), l)?),
                pre_hada_norm: up(dev, &at(&format!("{s}/pre_hada_norm/scale"), l)?),
                attn_gate: 1.0 / (1.0 + (-scalar(&format!("{s}/attn_gate"), l)?).exp()),
                attn,
                mlp,
                mhc,
            });
        }

        let mut engrams = Vec::new();
        for site in 0..cfg.engram_layers.len() {
            let p = format!("engrams_{site}");
            let t = g(&format!("{p}/embedding"))?;
            engrams.push(Engram {
                table: t.data.iter().map(|&x| half::f16::from_f32(x)).collect(),
                key: up(dev, g(&format!("{p}/key_proj/kernel"))?),
                value: up(dev, g(&format!("{p}/value_proj/kernel"))?),
                taps: up(dev, g(&format!("{p}/taps"))?),
            });
        }

        let embedding: Tensor<2> = up(dev, g("embedding/embedding")?);
        let int = |p: &[i32]| Tensor::<1, Int>::from_data(TensorData::new(p.to_vec(), [p.len()]), dev);
        Ok(Self {
            embedding_t: embedding.clone().transpose(),
            embedding,
            final_norm: up(dev, g("stack/final_norm/scale")?),
            layers,
            engrams,
            perm1: int(perms.0),
            perm2: int(perms.1),
            perms_f: {
                let v: Vec<f32> = perms.0.iter().chain(perms.1).map(|&p| p as f32).collect();
                let n = perms.0.len();
                Tensor::from_data(TensorData::new(v, [2, n]), dev)
            },
            fused,
            adapter: None,
            training: false,
            probe: match (g("confidence_head/probes"), g("confidence_head/gain"), g("confidence_head/query"), g("confidence_head/row_bias")) {
                (Ok(p), Ok(gn), Ok(q), Ok(rb)) => Some(ProbeHead { probes: p.clone(), gain: gn.clone(), query: q.clone(), row_bias: rb.clone() }),
                _ => None,
            },
            lane_offsets: (0..cfg.mhc_lanes)
                .map(|lane| {
                    let onehot: Vec<f32> = (0..cfg.mhc_lanes).map(|i| if i == lane { 1.0 } else { 0.0 }).collect();
                    let pre: Vec<f32> = onehot.iter().map(|o| 8.0 * o - 4.0).collect();
                    let post: Vec<f32> = onehot.iter().map(|o| -4.0 * (1.0 - o)).collect();
                    (row(dev, &pre), row(dev, &post))
                })
                .collect(),
            config: cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Next-token logits `[1, T, vocab]` for one sequence at the given depth (2..=num_layers).
    pub fn forward(&self, tokens: &[u32], depth: usize) -> Tensor<3> {
        self.trace(tokens, depth).logits
    }

    /// Forward pass keeping intermediates.
    pub fn trace(&self, tokens: &[u32], depth: usize) -> Trace {
        let mut state = self.new_state(depth, tokens.len());
        self.extend(&mut state, tokens, tokens.len(), Output::Trace)
    }

    /// Text embedding: the probe pool over the embedding row and every block's lane-mean hidden
    /// state, for `[BOS] + text` ids, L2-normalised. `3072` floats (`queries * d_model`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn embed(&self, ids: &[u32], depth: usize) -> Option<Vec<f32>> {
        pollster::block_on(self.embed_async(ids, depth))
    }

    pub async fn embed_async(&self, ids: &[u32], depth: usize) -> Option<Vec<f32>> {
        let head = self.probe.as_ref()?;
        let tr = self.trace(ids, depth);
        let layers = ladder_layers(self.config.num_layers, depth);
        let v = self.probe_pool(head, &tr, &layers, None);
        let v = v.into_data_async().await.ok()?.convert::<f32>().try_to_vec::<f32>().unwrap();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        Some(v.into_iter().map(|x| x / n).collect())
    }

    /// `probe_pool` from the reference: per row, `k` probes attend over positions; then `q`
    /// queries attend over all `rows * k` pooled vectors. Returns `[q * d]`.
    fn probe_pool(&self, h: &ProbeHead, tr: &Trace, layers: &[usize], keep: Option<&[f32]>) -> Tensor<1> {
        let dev = &self.device;
        let d = self.config.d_model;
        let t = tr.input_embeddings.dims()[1];
        let (rows_total, k, q) = (h.probes.shape[0], h.probes.shape[1], h.query.shape[0]);
        let rows: Vec<usize> = std::iter::once(0).chain(layers.iter().map(|l| l + 1)).collect();
        let l1 = rows.len();
        let pick = |src: &HostTensor, inner: usize| -> Vec<f32> {
            rows.iter().flat_map(|&r| src.data[r * inner..(r + 1) * inner].iter().copied()).collect()
        };
        let probes: Tensor<3> = Tensor::from_data(TensorData::new(pick(&h.probes, k * d), [l1, k, d]), dev);
        let gain: Tensor<3> = Tensor::from_data(TensorData::new(pick(&h.gain, k), [l1, k, 1]), dev);
        let query: Tensor<2> = Tensor::from_data(TensorData::new(h.query.data.clone(), [q, d]), dev);
        // row_bias [q, L+1, k] -> [q, l1 * k] for the selected rows.
        let mut rb = Vec::with_capacity(q * l1 * k);
        for qi in 0..q {
            for &r in &rows {
                let off = (qi * rows_total + r) * k;
                rb.extend_from_slice(&h.row_bias.data[off..off + k]);
            }
        }
        let row_bias: Tensor<2> = Tensor::from_data(TensorData::new(rb, [q, l1 * k]), dev);

        // cells [l1, T, d]
        let cells: Vec<Tensor<3>> = std::iter::once(tr.input_embeddings.clone())
            .chain(tr.layer_hidden.iter().cloned())
            .map(|c| c.reshape([1, t, d]))
            .collect();
        let cells = Tensor::cat(cells, 0);
        let scale = (d as f32).sqrt();
        let mut scores = mm3(probes, cells.clone().swap_dims(1, 2)).div_scalar(scale); // [l1, k, T]
        if let Some(keep) = keep {
            let bias: Vec<f32> = keep.iter().map(|&x| if x > 0.0 { 0.0 } else { MASKED }).collect();
            scores = scores + Tensor::<1>::from_data(TensorData::new(bias, [t]), dev).unsqueeze::<3>();
        }
        let r = mm3(softmax(scores, 2), cells); // [l1, k, d]
        let r = rms_unit(r) * gain;
        let r = r.reshape([l1 * k, d]);
        let u = mm2(query, r.clone().transpose()).div_scalar(scale) + row_bias; // [q, l1*k]
        mm2(softmax(u, 1), r).reshape([q * d])
    }

    /// Empty decode state for up to `capacity` tokens at the given depth.
    pub fn new_state(&self, depth: usize, capacity: usize) -> State {
        let cfg = &self.config;
        let dev = &self.device;
        let layers = ladder_layers(cfg.num_layers, depth);
        let (kvh, qk, vd) = (cfg.num_kv_heads, cfg.qk_head_dim, cfg.v_head_dim);
        let qkv_width = cfg.num_heads * qk + kvh * qk + kvh * vd;
        let conv_pad = cfg.qkv_conv_taps - 1;
        let engram_pad = (ENGRAM_CONV_TAPS - 1) * ENGRAM_DILATION;
        State {
            capacity,
            pos: 0,
            history: Vec::new(),
            kv: layers
                .iter()
                .map(|_| (Tensor::zeros([1, kvh, capacity, qk], dev), Tensor::zeros([1, kvh, capacity, vd], dev)))
                .collect(),
            conv_tail: layers.iter().map(|_| Tensor::zeros([1, conv_pad, qkv_width], dev)).collect(),
            engram_tail: self.engrams.iter().map(|_| Tensor::zeros([1, engram_pad, cfg.d_model], dev)).collect(),
            layers,
        }
    }

    /// Run `tokens` (1..=`bucket` of them) as the next chunk of the sequence in `state`.
    ///
    /// The chunk is padded to `bucket` tokens, so every call with the same bucket and state
    /// capacity has identical tensor shapes: GPU kernels compile once, not once per position.
    /// Decode is `bucket = 1`. Returns logits for the last token, or for every position.
    pub fn extend(&self, st: &mut State, tokens: &[u32], bucket: usize, out: Output) -> Trace {
        let cfg = &self.config;
        let dev = &self.device;
        let n = tokens.len();
        assert!((1..=bucket).contains(&n), "chunk of {n} tokens does not fit bucket {bucket}");
        assert!(st.pos + n <= st.capacity, "state capacity {} exceeded", st.capacity);
        let (p0, d, cap) = (st.pos, cfg.d_model, st.capacity);
        let keep = matches!(out, Output::Trace);
        // A fresh state sized exactly to this chunk needs no placement into the cache.
        let whole = p0 == 0 && n == bucket && bucket == cap;

        let mut padded = tokens.to_vec();
        padded.resize(bucket, PAD_ID);

        // Every per-step host input goes up in one float and one int buffer: on WebGPU each
        // upload costs far more than slicing on the device.
        let mut pk = Pack::default();
        let ids_slot = pk.int(padded.iter().map(|&x| x as i32).collect());
        let (rows, ok) = self.engram_host(st, &padded, n);
        let width = cfg.engram_tables() * ENGRAM_SUB_DIM;
        let fetched_slots: Vec<Slot> = self
            .engrams
            .iter()
            .map(|e| {
                let mut flat = Vec::with_capacity(rows.len() * ENGRAM_SUB_DIM);
                for (&r, &k) in rows.iter().zip(&ok) {
                    let row = &e.table[r * ENGRAM_SUB_DIM..(r + 1) * ENGRAM_SUB_DIM];
                    flat.extend(row.iter().map(|x| x.to_f32() * k));
                }
                pk.float(flat, &[1, bucket, width])
            })
            .collect();
        let engram_pad = (ENGRAM_CONV_TAPS - 1) * ENGRAM_DILATION;
        let tail_slot = pk.float(select_rows_host(n, engram_pad, engram_pad + bucket), &[1, engram_pad, engram_pad + bucket]);
        let (cos, sin) = rope_host(cfg, p0, bucket);
        let half = cfg.qk_head_dim / 2;
        let cos_slot = pk.float(cos, &[1, 1, bucket, half]);
        let sin_slot = pk.float(sin, &[1, 1, bucket, half]);
        let rep = cfg.num_heads / cfg.num_kv_heads;
        let causal_slot = pk.float(mask_host(p0, bucket, cap, usize::MAX, rep), &[1, 1, rep * bucket, cap]);
        // When the cache fits inside the local window both masks are the same.
        let local_slot = (cap + bucket > cfg.sliding_window)
            .then(|| pk.float(mask_host(p0, bucket, cap, cfg.sliding_window, rep), &[1, 1, rep * bucket, cap]));
        let place_slots = (!whole).then(|| {
            let (p, keep) = placement_host(p0, n, bucket, cap);
            (pk.float(p, &[1, 1, cap, bucket]), pk.float(keep, &[1, 1, cap, 1]))
        });
        let conv_pad = cfg.qkv_conv_taps - 1;
        let conv_slot = (!whole).then(|| pk.float(select_rows_host(n, conv_pad, conv_pad + bucket), &[1, conv_pad, conv_pad + bucket]));
        let last_slot = matches!(out, Output::Last).then(|| pk.float(select_rows_host(n - 1, 1, bucket), &[1, 1, bucket]));
        let (fbuf, ibuf) = pk.upload(dev);

        let ids = Pack::get_int(&ibuf, ids_slot);
        let x = self.embedding.clone().select(0, ids).reshape([1, bucket, d]).mul_scalar((d as f32).sqrt());
        let (ek, ev): (Vec<_>, Vec<_>) = self
            .engram_kv(st, fetched_slots.iter().map(|s| Pack::get::<3>(&fbuf, s)).collect(), Pack::get::<3>(&fbuf, &tail_slot))
            .into_iter()
            .unzip();
        let (cos, sin) = (Pack::get::<4>(&fbuf, &cos_slot), Pack::get::<4>(&fbuf, &sin_slot));
        let causal = Pack::get::<4>(&fbuf, &causal_slot);
        let local = local_slot.map(|s| Pack::get::<4>(&fbuf, &s)).unwrap_or_else(|| causal.clone());
        let place = place_slots.map(|(p, k)| (Pack::get::<4>(&fbuf, &p).repeat_dim(1, cfg.num_kv_heads), Pack::get::<4>(&fbuf, &k)));
        let conv_rows = conv_slot.map(|s| Pack::get::<3>(&fbuf, &s));

        let lanes = cfg.mhc_lanes;
        let mut stream = x.clone().unsqueeze_dim::<4>(2).repeat_dim(2, lanes); // [1, T, lanes, d]
        let mut layer_hidden = Vec::new();
        for pos in 0..st.layers.len() {
            let l = st.layers[pos];
            let site = cfg.engram_layers.iter().position(|&e| e == l);
            let mask = if cfg.global_layers.contains(&l) { &causal } else { &local };
            let engram = site.map(|s| (&ek[s], &ev[s]));
            let layer = &self.layers[l];
            let ctx = AttnCtx {
                layer: l,
                mask,
                rope: (&cos, &sin),
                cache: &mut st.kv[pos],
                conv_tail: &mut st.conv_tail[pos],
                place: place.as_ref(),
                conv_rows: conv_rows.as_ref(),
            };
            stream = self.advance(layer, stream, pos % lanes, |u| self.block(layer, u, engram, ctx));
            if keep {
                layer_hidden.push(stream.clone().mean_dim(2).reshape([1, bucket, d]));
            }
        }
        st.pos += n;
        st.history.extend_from_slice(tokens);

        let h = zc_norm(stream.mean_dim(2).reshape([1, bucket, d]), &self.final_norm);
        let logits = match out {
            Output::Last => {
                let last = Pack::get::<3>(&fbuf, last_slot.as_ref().unwrap());
                linear(mm3(last, h.clone()), &self.embedding_t)
            }
            Output::All | Output::Trace => linear(h.clone(), &self.embedding_t),
        };
        Trace {
            input_embeddings: x,
            engram_k: if keep { ek } else { vec![] },
            engram_v: if keep { ev } else { vec![] },
            layer_hidden,
            final_hidden: h,
            logits,
        }
    }

    /// One mHC step: read a mix of lanes, run the block, write back through a Sinkhorn mixer.
    fn advance(&self, layer: &Layer, stream: Tensor<4>, lane: usize, block: impl FnOnce(Tensor<3>) -> Tensor<3>) -> Tensor<4> {
        let [b, t, n, c] = stream.dims();
        let hc = &layer.mhc;
        let (pre_off, post_off) = &self.lane_offsets[lane];

        let nx = rms_unit(stream.clone().reshape([b, t, n * c]));
        let proj = linear(nx, &hc.phi);
        let hpre = sigmoid(
            proj.clone().narrow(2, 0, n).mul_scalar(hc.a_pre)
                + (hc.b_pre.clone() + pre_off.clone()).unsqueeze::<3>(),
        );
        let u = (hpre.unsqueeze_dim::<4>(3) * stream.clone()).sum_dim(2).reshape([b, t, c]);
        let y = block(u.clone()) - u;
        let hpost = sigmoid(
            proj.clone().narrow(2, n, n).mul_scalar(hc.a_post)
                + (hc.b_post.clone() + post_off.clone()).unsqueeze::<3>(),
        )
        .mul_scalar(2.0);
        let res = proj.narrow(2, 2 * n, n * n).reshape([b, t, n, n]).mul_scalar(hc.a_res)
            + hc.b_res.clone().unsqueeze::<4>();
        #[cfg(feature = "wgpu")]
        if self.use_fused() {
            let bt = b * t;
            return crate::kernels::mhc_mix(
                res.reshape([bt, n, n]),
                stream.reshape([bt, n, c]),
                hpost.reshape([bt, n, 1]),
                y.reshape([bt, 1, c]),
                SINKHORN_ITERS as u32,
            )
            .reshape([b, t, n, c]);
        }
        let hres = sinkhorn(res);
        mm4(hres, stream) + hpost.unsqueeze_dim::<4>(3) * y.unsqueeze_dim::<4>(2)
    }

    fn block(&self, layer: &Layer, mut x: Tensor<3>, engram: Option<(&Tensor<3>, &Tensor<3>)>, ctx: AttnCtx) -> Tensor<3> {
        let d = self.config.d_model;
        if let Some((ek, ev)) = engram {
            let alpha = sigmoid(
                (rms_unit(x.clone()) * rms_unit(ek.clone())).sum_dim(2).div_scalar((d as f32).sqrt()),
            );
            x = x + alpha * ev.clone();
        }
        let skip = x.clone();
        let h = zc_norm(x, &layer.norm0);
        let h = self.attention(&layer.attn, h, ctx);
        let h = zc_norm(h, &layer.post_attn_norm);
        let x = skip + h.mul_scalar(layer.attn_gate);
        let skip = x.clone();
        let h = zc_norm(x, &layer.pre_hada_norm);
        skip + self.hadamard_mlp(&layer.mlp, h)
    }

    fn attention(&self, a: &Attention, x: Tensor<3>, ctx: AttnCtx) -> Tensor<3> {
        let cfg = &self.config;
        let [b, t, _] = x.dims();
        let (h, kvh, qk, vd) = (cfg.num_heads, cfg.num_kv_heads, cfg.qk_head_dim, cfg.v_head_dim);

        let (nq, nk, nv) = (h * qk, kvh * qk, kvh * vd);
        let lora = self.adapter.as_ref().and_then(|ad| Some((ad.get(ctx.layer)?, ad.scale())));
        let mut proj = linear(x.clone(), &a.qkvg);
        if let Some((lo, scale)) = lora {
            let parts: Vec<Tensor<3>> = (0..4).map(|i| linear(linear(x.clone(), &lo.a[i]), &lo.b[i])).collect();
            proj = proj + Tensor::cat(parts, 2).mul_scalar(scale);
        }
        let pre = proj.clone().narrow(2, 0, nq + nk + nv);
        let qkv = conv_with_tail(pre, ctx.conv_tail, &a.qkv_taps, 1, ctx.conv_rows);
        let gate = proj.narrow(2, nq + nk + nv, h * vd);
        #[cfg(feature = "wgpu")]
        let qkv = if self.use_fused() {
            let half = qk / 2;
            let (cos, sin) = (ctx.rope.0.clone().reshape([t, half]), ctx.rope.1.clone().reshape([t, half]));
            crate::kernels::qk_norm_rope(qkv.reshape([b * t, nq + nk + nv]), &a.q_norm, &a.k_norm, cos, sin, nq, nk, qk)
                .reshape([b, t, nq + nk + nv])
        } else {
            qkv
        };
        let q = qkv.clone().narrow(2, 0, nq).reshape([b, t, h, qk]).swap_dims(1, 2);
        let k = qkv.clone().narrow(2, nq, nk).reshape([b, t, kvh, qk]).swap_dims(1, 2);
        let v = qkv.narrow(2, nq + nk, nv).reshape([b, t, kvh, vd]).swap_dims(1, 2);
        let (q, k) = if self.use_fused() {
            (q, k)
        } else {
            (apply_rope(zc_norm(q, &a.q_norm), ctx.rope), apply_rope(zc_norm(k, &a.k_norm), ctx.rope))
        };

        // Write this chunk's real keys/values into the fixed-capacity cache.
        let (kc, vc) = ctx.cache;
        match ctx.place {
            None => {
                *kc = k;
                *vc = v;
            }
            Some((p, keep)) => {
                *kc = kc.clone() * keep.clone() + mm4(p.clone(), k);
                *vc = vc.clone() * keep.clone() + mm4(p.clone(), v);
            }
        }

        // GQA without copying k/v: query heads sharing a kv head are consecutive, so view them
        // as one taller query block per kv head. The mask is pre-tiled to match.
        let rep = h / kvh;
        let q = q.reshape([b, kvh, rep * t, qk]);
        #[cfg(feature = "wgpu")]
        if self.use_fused() && b == 1 && t <= FUSED_ATTN_MAX_ROWS {
            let cap = kc.dims()[2];
            let out = crate::kernels::attn_rows(
                q.reshape([kvh, rep * t, qk]),
                kc.clone().reshape([kvh, cap, qk]),
                vc.clone().reshape([kvh, cap, vd]),
                ctx.mask.clone().reshape([rep * t, cap]),
                1.0 / (qk as f32).sqrt(),
            );
            let out = out.reshape([b, h, t, vd]).swap_dims(1, 2).reshape([b, t, h * vd]) * sigmoid(gate);
            return self.out_proj(a, out, lora);
        }
        let scores = mm4(q, kc.clone().swap_dims(2, 3)).div_scalar((qk as f32).sqrt()) + ctx.mask.clone();
        let out = mm4(softmax(scores, 3), vc.clone()).reshape([b, h, t, vd]);
        let out = out.swap_dims(1, 2).reshape([b, t, h * vd]) * sigmoid(gate);
        self.out_proj(a, out, lora)
    }

    fn out_proj(&self, a: &Attention, out: Tensor<3>, lora: Option<(&LayerLora, f32)>) -> Tensor<3> {
        let y = linear(out.clone(), &a.out);
        match lora {
            Some((lo, scale)) => y + linear(linear(out, &lo.a[4]), &lo.b[4]).mul_scalar(scale),
            None => y,
        }
    }

    /// Kernels are forward-only, so training (an attached adapter with gradients) uses the
    /// composed path.
    fn use_fused(&self) -> bool {
        self.fused && !self.training
    }

    /// Fold the attached adapter into the base weights and detach it (fast inference).
    pub fn merge_adapter(&mut self) {
        let Some(ad) = self.adapter.take() else { return };
        let scale = ad.scale();
        for (l, lo) in &ad.layers {
            let delta = |i: usize| lo.a[i].clone().inner().matmul(lo.b[i].clone().inner()).mul_scalar(scale);
            let attn = &mut self.layers[*l].attn;
            attn.qkvg = attn.qkvg.clone() + Tensor::cat((0..4).map(delta).collect(), 1);
            attn.out = attn.out.clone() + delta(4);
        }
    }

    /// Output widths of the five LoRA targets (q, k, v, gate, out).
    pub fn lora_outs(&self) -> [usize; 5] {
        let c = &self.config;
        [c.num_heads * c.qk_head_dim, c.num_kv_heads * c.qk_head_dim, c.num_kv_heads * c.v_head_dim, c.num_heads * c.v_head_dim, c.d_model]
    }

    fn hadamard_mlp(&self, m: &HadamardMlp, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let n = self.config.hada_width();
        let x = x.reshape([b * t, d]);
        let cond = mm2(softmax(mm2(x.clone(), m.cond_v.clone()), 1), m.cond_u.clone()).add_scalar(1.0);
        #[cfg(feature = "wgpu")]
        if let Some((vecs, mats)) = m.packed.as_ref().filter(|_| self.use_fused()) {
            return crate::kernels::hadamard_mlp(x, cond, vecs, mats, &self.perms_f).reshape([b, t, d]);
        }
        let z = if n > d { Tensor::cat(vec![x.clone(), Tensor::zeros([b * t, n - d], &self.device)], 1) } else { x };
        let bc = |v: &Tensor<1>| v.clone().unsqueeze::<2>();
        let z = kron_apply(z.mul(bc(&m.d1)), &m.w[0]).select(1, self.perm1.clone());
        let z = silu(z.mul(bc(&m.d2)).mul(cond).add(bc(&m.b2)));
        let z = kron_apply(z, &m.w[1]).select(1, self.perm2.clone());
        let z = kron_apply(z.mul(bc(&m.d3)), &m.w[2]);
        z.mul(bc(&m.d4)).narrow(1, 0, d).reshape([b, t, d])
    }

    /// Engram table rows and validity for the chunk `padded` (first `n` real), host side.
    fn engram_host(&self, st: &State, padded: &[u32], n: usize) -> (Vec<usize>, Vec<f32>) {
        let cfg = &self.config;
        let bucket = padded.len();
        let p0 = st.pos;
        let max_order = *ENGRAM_ORDERS.iter().max().unwrap();
        // Hash over the previous (max_order - 1) tokens plus this chunk, then drop the prefix.
        let prefix: Vec<u32> = st.history[st.history.len().saturating_sub(max_order - 1)..].to_vec();
        let ctx: Vec<u32> = prefix.iter().chain(padded).copied().collect();
        let idx = &engram_indices(&ctx, cfg.engram_heads(), cfg.engram_slots)[prefix.len()..];
        let tables = cfg.engram_tables();
        let heads = cfg.engram_heads();
        let mut rows = Vec::with_capacity(bucket * tables);
        let mut ok = Vec::with_capacity(bucket * tables);
        for (ti, r) in idx.iter().enumerate() {
            for (tab, &i) in r.iter().enumerate() {
                rows.push(tab * cfg.engram_slots + i as usize);
                let order = ENGRAM_ORDERS[tab / heads];
                ok.push(if ti < n && p0 + ti + 1 >= order { 1.0f32 } else { 0.0 });
            }
        }
        (rows, ok)
    }

    /// Hashed n-gram memory: one `(key, value)` pair `[1, bucket, d]` per Engram site.
    /// Updates the value-conv tails in `st`.
    fn engram_kv(&self, st: &mut State, fetched: Vec<Tensor<3>>, tail_rows: Tensor<3>) -> Vec<(Tensor<3>, Tensor<3>)> {
        self.engrams
            .iter()
            .zip(st.engram_tail.iter_mut())
            .zip(fetched)
            .map(|((e, tail), flat)| {
                let k = linear(flat.clone(), &e.key);
                let v = conv_with_tail(linear(flat, &e.value), tail, &e.taps, ENGRAM_DILATION, Some(&tail_rows));
                (k, v)
            })
            .collect()
    }

}

fn apply_rope(x: Tensor<4>, (cos, sin): (&Tensor<4>, &Tensor<4>)) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.narrow(3, half, half);
    Tensor::cat(
        vec![x1.clone() * cos.clone() - x2.clone() * sin.clone(), x2 * cos.clone() + x1 * sin.clone()],
        3,
    )
}

/// `z [N, a*b]` viewed as `[N, a, b]` -> `A^T Z B`, flattened back.
fn kron_apply(z: Tensor<2>, (a, b): &(Tensor<2>, Tensor<2>)) -> Tensor<2> {
    let n = z.dims()[0];
    let (sa, sb) = (a.dims()[0], b.dims()[0]);
    let zb = mm2(z.reshape([n * sa, sb]), b.clone()).reshape([n, sa, sb]);
    let out = mm2(zb.swap_dims(1, 2).reshape([n * sb, sa]), a.clone()).reshape([n, sb, sa]);
    out.swap_dims(1, 2).reshape([n, sa * sb])
}

/// Additive attention mask `[rep * T, C]` for queries at positions `p0..p0 + T` over a cache of
/// `C` slots: causal, at most `window` tokens back, tiled `rep` times down the rows for grouped
/// query heads.
fn mask_host(p0: usize, t: usize, cap: usize, window: usize, rep: usize) -> Vec<f32> {
    let mut m = vec![MASKED; t * cap];
    for i in 0..t {
        let q = p0 + i;
        for j in 0..cap.min(q + 1) {
            if q - j < window {
                m[i * cap + j] = 0.0;
            }
        }
    }
    m.repeat(rep)
}

/// Placement of a chunk's first `n` (of `bucket`) rows into cache slots `p0..p0 + n`:
/// `P [C, bucket]` and the complementary keep mask `[C]`.
fn placement_host(p0: usize, n: usize, bucket: usize, cap: usize) -> (Vec<f32>, Vec<f32>) {
    let mut p = vec![0f32; cap * bucket];
    let mut keep = vec![1f32; cap];
    for i in 0..n {
        p[(p0 + i) * bucket + i] = 1.0;
        keep[p0 + i] = 0.0;
    }
    (p, keep)
}

/// One-hot row selector `[k, rows]` picking rows `start..start + k`. Selecting by matmul keeps
/// the offset in the data, so shapes (and compiled kernels) do not depend on it.
fn select_rows_host(start: usize, k: usize, rows: usize) -> Vec<f32> {
    let mut s = vec![0f32; k * rows];
    for i in 0..k {
        s[i * rows + start + i] = 1.0;
    }
    s
}

/// RoPE tables `[T, hd / 2]` for positions `p0..p0 + t`.
fn rope_host(cfg: &Config, p0: usize, t: usize) -> (Vec<f32>, Vec<f32>) {
    let hd = cfg.qk_head_dim;
    let half = hd / 2;
    let mut cos = Vec::with_capacity(t * half);
    let mut sin = Vec::with_capacity(t * half);
    for p in p0..p0 + t {
        for i in 0..half {
            let f = 1.0 / cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
            let a = p as f32 * f;
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    (cos, sin)
}

/// Host data for one step, uploaded as one float and one int buffer and sliced on the device.
#[derive(Default)]
struct Pack {
    f: Vec<f32>,
    i: Vec<i32>,
}

struct Slot {
    off: usize,
    shape: Vec<usize>,
}

impl Pack {
    fn float(&mut self, data: Vec<f32>, shape: &[usize]) -> Slot {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let off = self.f.len();
        self.f.extend(data);
        Slot { off, shape: shape.to_vec() }
    }

    fn int(&mut self, data: Vec<i32>) -> (usize, usize) {
        let off = self.i.len();
        let len = data.len();
        self.i.extend(data);
        (off, len)
    }

    fn upload(self, dev: &Device) -> (Tensor<1>, Tensor<1, Int>) {
        let (nf, ni) = (self.f.len(), self.i.len());
        (
            Tensor::from_data(TensorData::new(self.f, [nf]), dev),
            Tensor::from_data(TensorData::new(self.i, [ni]), dev),
        )
    }

    fn get<const D: usize>(buf: &Tensor<1>, s: &Slot) -> Tensor<D> {
        let len = s.shape.iter().product();
        let shape: [usize; D] = s.shape.clone().try_into().expect("slot rank");
        buf.clone().narrow(0, s.off, len).reshape(shape)
    }

    fn get_int(buf: &Tensor<1, Int>, (off, len): (usize, usize)) -> Tensor<1, Int> {
        buf.clone().narrow(0, off, len)
    }
}

/// Causal depthwise conv over `[tail ; x]`, updating `tail` to the last rows before the padding.
/// `rows` selects the new tail; `None` means the chunk is unpadded and the tail is unused after.
fn conv_with_tail(x: Tensor<3>, tail: &mut Tensor<3>, taps: &Tensor<2>, dilation: usize, rows: Option<&Tensor<3>>) -> Tensor<3> {
    let [n, c] = taps.dims();
    let t = x.dims()[1];
    let pad = (n - 1) * dilation;
    let xp = Tensor::cat(vec![tail.clone(), x], 1);
    if let Some(r) = rows {
        *tail = mm3(r.clone(), xp.clone());
    }
    (0..n)
        .map(|j| xp.clone().narrow(1, pad - j * dilation, t) * taps.clone().narrow(0, j, 1).reshape([1, 1, c]))
        .reduce(|a, b| a + b)
        .unwrap()
}

/// The fused GPU kernels are written for Needle 3's geometry.
fn gpu_shapes_ok(cfg: &Config) -> bool {
    #[cfg(feature = "wgpu")]
    {
        cfg.hada_width() == crate::kernels::HADA_N && cfg.hada_blocks() == (crate::kernels::HADA_B, crate::kernels::HADA_B)
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = cfg;
        false
    }
}

/// Concatenate 2-D host tensors along the last axis.
fn hcat(parts: &[HostTensor]) -> HostTensor {
    let rows = parts[0].shape[0];
    let width: usize = parts.iter().map(|p| p.shape[1]).sum();
    let mut data = Vec::with_capacity(rows * width);
    for r in 0..rows {
        for p in parts {
            let w = p.shape[1];
            data.extend_from_slice(&p.data[r * w..(r + 1) * w]);
        }
    }
    HostTensor { shape: vec![rows, width], data }
}

/// Engram hash indices `[T][tables]`, tables ordered (order, head).
pub fn engram_indices(tokens: &[u32], heads: usize, slots: usize) -> Vec<Vec<u32>> {
    let t = tokens.len();
    let mut out = vec![Vec::with_capacity(ENGRAM_ORDERS.len() * heads); t];
    for (oi, &order) in ENGRAM_ORDERS.iter().enumerate() {
        for h in 0..heads {
            let seed = ENGRAM_SEED.wrapping_mul((oi * heads + h + 1) as u32);
            for (p, row) in out.iter_mut().enumerate() {
                let mut acc = seed;
                for j in 0..order {
                    let tok = if p >= j { tokens[p - j] } else { 0 };
                    acc = (acc ^ tok).wrapping_mul(ENGRAM_PRIME);
                }
                acc ^= acc >> 15;
                row.push(acc % slots as u32);
            }
        }
    }
    out
}

#[allow(dead_code)]
const _: () = assert!(HADA_COND_RANK == 8 && ENGRAM_CONV_TAPS == 4);
