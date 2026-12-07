//! Needle 3 forward pass in Burn, mirroring `cactus/model/architecture.py`.
//!
//! Full-sequence (no KV cache yet), float32, no fake quantization. Runs on any Burn device:
//! `Device::flex()` on CPU, `Device::wgpu(..)` on WebGPU.

use crate::config::{
    ladder_layers, Config, ENGRAM_CONV_TAPS, ENGRAM_ORDERS, ENGRAM_SUB_DIM, HADA_COND_RANK,
    SINKHORN_ITERS,
};
use crate::error::Result;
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
    x.reshape([b * t, i]).matmul(w.clone()).reshape([b, t, o])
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

/// Causal depthwise conv: `sum_j taps[j] * shift_right(x, j * dilation)`, from one padded copy.
fn causal_taps(x: Tensor<3>, taps: &Tensor<2>, dilation: usize) -> Tensor<3> {
    let [n, c] = taps.dims();
    let [b, t, _] = x.dims();
    let pad = (n - 1) * dilation;
    let xp = Tensor::cat(vec![Tensor::zeros([b, pad, c], &x.device()), x], 1);
    (0..n)
        .map(|j| xp.clone().narrow(1, pad - j * dilation, t) * taps.clone().narrow(0, j, 1).reshape([1, 1, c]))
        .reduce(|a, b| a + b)
        .unwrap()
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

struct Engram {
    /// `[tables * slots, sub_dim]`.
    table: Tensor<2>,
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
    /// Both permutations as floats `[2, n]`, for the fused kernel.
    perms_f: Tensor<2>,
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

impl Needle {
    /// `perms` are the two Hadamard MLP permutations (numpy `RandomState(11/13).permutation(n)`).
    pub fn load(ck: &Checkpoint, perms: (&[i32], &[i32]), device: &Device) -> Result<Self> {
        let cfg = ck.config.clone();
        let dev = device;
        let g = |n: &str| ck.get(n);
        let at = |n: &str, l: usize| -> Result<HostTensor> { Ok(g(n)?.index0(l)) };
        let s = "stack/layers/block";
        let scalar = |n: &str, l: usize| -> Result<f32> { Ok(g(n)?.data[l]) };

        let fused = cfg!(feature = "wgpu") && *device != Device::flex() && cfg.mhc_lanes == 4 && gpu_shapes_ok(&cfg);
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
            let flat = HostTensor { shape: vec![t.shape[0] * t.shape[1], t.shape[2]], data: t.data.clone() };
            engrams.push(Engram {
                table: up(dev, &flat),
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
            config: cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Next-token logits `[1, T, vocab]` for one sequence at the given depth (2..=num_layers).
    pub fn forward(&self, tokens: &[u32], depth: usize) -> Tensor<3> {
        self.run(tokens, depth, false).logits
    }

    /// Forward pass keeping intermediates.
    pub fn trace(&self, tokens: &[u32], depth: usize) -> Trace {
        self.run(tokens, depth, true)
    }

    fn run(&self, tokens: &[u32], depth: usize, keep: bool) -> Trace {
        let cfg = &self.config;
        let dev = &self.device;
        let t = tokens.len();
        let d = cfg.d_model;

        let ids: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        let ids = Tensor::<1, Int>::from_data(TensorData::new(ids, [t]), dev);
        let x = self.embedding.clone().select(0, ids).reshape([1, t, d]).mul_scalar((d as f32).sqrt());

        let (ek, ev): (Vec<_>, Vec<_>) = self.engram_kv(tokens).into_iter().unzip();
        let (cos, sin) = self.rope(t);
        let rep = cfg.num_heads / cfg.num_kv_heads;
        let causal = mask_bias(dev, t, usize::MAX, rep);
        let local = mask_bias(dev, t, cfg.sliding_window, rep);

        let lanes = cfg.mhc_lanes;
        let mut stream = x.clone().unsqueeze_dim::<4>(2).repeat_dim(2, lanes); // [1, T, lanes, d]
        let mut layer_hidden = Vec::new();
        for (pos, &l) in ladder_layers(cfg.num_layers, depth).iter().enumerate() {
            let lane = pos % lanes;
            let site = cfg.engram_layers.iter().position(|&e| e == l);
            let mask = if cfg.global_layers.contains(&l) { &causal } else { &local };
            let engram = site.map(|s| (&ek[s], &ev[s]));
            stream = self.advance(&self.layers[l], stream, lane, mask, (&cos, &sin), engram);
            if keep {
                layer_hidden.push(stream.clone().mean_dim(2).reshape([1, t, d]));
            }
        }
        let h = zc_norm(stream.mean_dim(2).reshape([1, t, d]), &self.final_norm);
        let logits = linear(h.clone(), &self.embedding_t);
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
    fn advance(
        &self,
        layer: &Layer,
        stream: Tensor<4>,
        lane: usize,
        mask: &Tensor<4>,
        rope: (&Tensor<4>, &Tensor<4>),
        engram: Option<(&Tensor<3>, &Tensor<3>)>,
    ) -> Tensor<4> {
        let [b, t, n, c] = stream.dims();
        let dev = &self.device;
        let hc = &layer.mhc;
        let onehot: Vec<f32> = (0..n).map(|i| if i == lane { 1.0 } else { 0.0 }).collect();
        let pre_off: Vec<f32> = onehot.iter().map(|o| 8.0 * o - 4.0).collect();
        let post_off: Vec<f32> = onehot.iter().map(|o| -4.0 * (1.0 - o)).collect();

        let nx = rms_unit(stream.clone().reshape([b, t, n * c]));
        let proj = linear(nx, &hc.phi);
        let hpre = sigmoid(
            proj.clone().narrow(2, 0, n).mul_scalar(hc.a_pre)
                + (hc.b_pre.clone() + row(dev, &pre_off)).unsqueeze::<3>(),
        );
        let u = (hpre.unsqueeze_dim::<4>(3) * stream.clone()).sum_dim(2).reshape([b, t, c]);
        let y = self.block(layer, u.clone(), mask, rope, engram) - u;
        let hpost = sigmoid(
            proj.clone().narrow(2, n, n).mul_scalar(hc.a_post)
                + (hc.b_post.clone() + row(dev, &post_off)).unsqueeze::<3>(),
        )
        .mul_scalar(2.0);
        let res = proj.narrow(2, 2 * n, n * n).reshape([b, t, n, n]).mul_scalar(hc.a_res)
            + hc.b_res.clone().unsqueeze::<4>();
        #[cfg(feature = "wgpu")]
        if self.fused {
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
        hres.matmul(stream) + hpost.unsqueeze_dim::<4>(3) * y.unsqueeze_dim::<4>(2)
    }

    fn block(
        &self,
        layer: &Layer,
        mut x: Tensor<3>,
        mask: &Tensor<4>,
        rope: (&Tensor<4>, &Tensor<4>),
        engram: Option<(&Tensor<3>, &Tensor<3>)>,
    ) -> Tensor<3> {
        let d = self.config.d_model;
        if let Some((ek, ev)) = engram {
            let alpha = sigmoid(
                (rms_unit(x.clone()) * rms_unit(ek.clone())).sum_dim(2).div_scalar((d as f32).sqrt()),
            );
            x = x + alpha * ev.clone();
        }
        let skip = x.clone();
        let h = zc_norm(x, &layer.norm0);
        let h = self.attention(&layer.attn, h, mask, rope);
        let h = zc_norm(h, &layer.post_attn_norm);
        let x = skip + h.mul_scalar(layer.attn_gate);
        let skip = x.clone();
        let h = zc_norm(x, &layer.pre_hada_norm);
        skip + self.hadamard_mlp(&layer.mlp, h)
    }

    fn attention(&self, a: &Attention, x: Tensor<3>, mask: &Tensor<4>, rope: (&Tensor<4>, &Tensor<4>)) -> Tensor<3> {
        let cfg = &self.config;
        let [b, t, _] = x.dims();
        let (h, kvh, qk, vd) = (cfg.num_heads, cfg.num_kv_heads, cfg.qk_head_dim, cfg.v_head_dim);

        let (nq, nk, nv) = (h * qk, kvh * qk, kvh * vd);
        let proj = linear(x, &a.qkvg);
        let qkv = causal_taps(proj.clone().narrow(2, 0, nq + nk + nv), &a.qkv_taps, 1);
        let gate = proj.narrow(2, nq + nk + nv, h * vd);
        let q = qkv.clone().narrow(2, 0, nq).reshape([b, t, h, qk]).swap_dims(1, 2);
        let k = qkv.clone().narrow(2, nq, nk).reshape([b, t, kvh, qk]).swap_dims(1, 2);
        let v = qkv.narrow(2, nq + nk, nv).reshape([b, t, kvh, vd]).swap_dims(1, 2);
        let q = apply_rope(zc_norm(q, &a.q_norm), rope);
        let k = apply_rope(zc_norm(k, &a.k_norm), rope);

        // GQA without copying k/v: query heads sharing a kv head are consecutive, so view them
        // as one taller query block per kv head. The mask is pre-tiled to match.
        let rep = h / kvh;
        let q = q.reshape([b, kvh, rep * t, qk]);
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar((qk as f32).sqrt()) + mask.clone();
        let out = softmax(scores, 3).matmul(v).reshape([b, h, t, vd]);
        let out = out.swap_dims(1, 2).reshape([b, t, h * vd]) * sigmoid(gate);
        linear(out, &a.out)
    }

    fn hadamard_mlp(&self, m: &HadamardMlp, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d] = x.dims();
        let n = self.config.hada_width();
        let x = x.reshape([b * t, d]);
        let cond = softmax(x.clone().matmul(m.cond_v.clone()), 1).matmul(m.cond_u.clone()).add_scalar(1.0);
        #[cfg(feature = "wgpu")]
        if let Some((vecs, mats)) = &m.packed {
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

    /// Hashed n-gram memory: one `(key, value)` pair `[1, T, d]` per Engram site.
    fn engram_kv(&self, tokens: &[u32]) -> Vec<(Tensor<3>, Tensor<3>)> {
        let cfg = &self.config;
        let t = tokens.len();
        let idx = engram_indices(tokens, cfg.engram_heads(), cfg.engram_slots);
        let tables = cfg.engram_tables();
        let heads = cfg.engram_heads();
        let mut rows = Vec::with_capacity(t * tables);
        let mut ok = Vec::with_capacity(t * tables);
        for (ti, r) in idx.iter().enumerate() {
            for (tab, &i) in r.iter().enumerate() {
                rows.push((tab * cfg.engram_slots + i as usize) as i32);
                let order = ENGRAM_ORDERS[tab / heads];
                ok.push(if ti + 1 >= order { 1.0f32 } else { 0.0 });
            }
        }
        let dev = &self.device;
        let rows = Tensor::<1, Int>::from_data(TensorData::new(rows, [t * tables]), dev);
        let ok: Tensor<2> = Tensor::from_data(TensorData::new(ok, [t * tables, 1]), dev);
        let dilation = *ENGRAM_ORDERS.iter().max().unwrap();
        self.engrams
            .iter()
            .map(|e| {
                let fetched = e.table.clone().select(0, rows.clone()) * ok.clone();
                let flat = fetched.reshape([1, t, tables * ENGRAM_SUB_DIM]);
                let k = linear(flat.clone(), &e.key);
                let v = causal_taps(linear(flat, &e.value), &e.taps, dilation);
                (k, v)
            })
            .collect()
    }

    fn rope(&self, t: usize) -> (Tensor<4>, Tensor<4>) {
        let hd = self.config.qk_head_dim;
        let half = hd / 2;
        let theta = self.config.rope_theta;
        let mut cos = Vec::with_capacity(t * half);
        let mut sin = Vec::with_capacity(t * half);
        for p in 0..t {
            for i in 0..half {
                let f = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
                let a = p as f32 * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        let mk = |v: Vec<f32>| Tensor::from_data(TensorData::new(v, [1, 1, t, half]), &self.device);
        (mk(cos), mk(sin))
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
    let zb = z.reshape([n * sa, sb]).matmul(b.clone()).reshape([n, sa, sb]);
    let out = zb.swap_dims(1, 2).reshape([n * sb, sa]).matmul(a.clone()).reshape([n, sb, sa]);
    out.swap_dims(1, 2).reshape([n, sa * sb])
}

/// Additive attention mask `[1, 1, rep * T, T]`: causal, limited to `window` tokens back,
/// tiled `rep` times down the rows for grouped query heads.
fn mask_bias(dev: &Device, t: usize, window: usize, rep: usize) -> Tensor<4> {
    let mut m = vec![MASKED; t * t];
    for i in 0..t {
        for j in 0..=i {
            if i - j < window {
                m[i * t + j] = 0.0;
            }
        }
    }
    let m = m.repeat(rep);
    Tensor::from_data(TensorData::new(m, [1, 1, rep * t, t]), dev)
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
