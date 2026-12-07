//! LoRA adapters on the attention projections of every layer.
//!
//! Same recipe as Cactus's local fine-tune: targets `q`, `k`, `v`, `gate` and `out` projections,
//! `A ~ N(0, 1) / rank`, `B = 0`, update `x @ A @ B * (alpha / rank)`.

use burn::prelude::*;

/// LoRA targets in order, as named in the reference.
pub const TARGETS: [&str; 5] = ["q_proj", "k_proj", "v_proj", "gate_proj", "out_proj"];

/// One layer's adapters: `a[i] [d_in, r]`, `b[i] [r, d_out]` for each target.
#[derive(Clone)]
pub struct LayerLora {
    pub a: Vec<Tensor<2>>,
    pub b: Vec<Tensor<2>>,
}

/// Adapters for a set of layers (original layer indices).
#[derive(Clone)]
pub struct Adapter {
    pub rank: usize,
    pub alpha: f32,
    pub layers: Vec<(usize, LayerLora)>,
}

impl Adapter {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    /// Fresh adapter for `layers`, with output widths `outs` per target (input width `d`).
    pub fn init(layers: &[usize], d: usize, outs: [usize; 5], rank: usize, alpha: f32, seed: u64, device: &Device) -> Self {
        let mut rng = SplitMix(seed);
        let layers = layers
            .iter()
            .map(|&l| {
                let a = (0..5)
                    .map(|_| {
                        let v: Vec<f32> = (0..d * rank).map(|_| rng.normal() / rank as f32).collect();
                        Tensor::from_data(TensorData::new(v, [d, rank]), device)
                    })
                    .collect();
                let b = outs.iter().map(|&o| Tensor::zeros([rank, o], device)).collect();
                (l, LayerLora { a, b })
            })
            .collect();
        Self { rank, alpha, layers }
    }

    pub fn get(&self, layer: usize) -> Option<&LayerLora> {
        self.layers.iter().find(|(l, _)| *l == layer).map(|(_, x)| x)
    }

    /// All trainable tensors, `a` then `b` per layer.
    pub fn params(&self) -> Vec<Tensor<2>> {
        self.layers.iter().flat_map(|(_, l)| l.a.iter().chain(&l.b).cloned()).collect()
    }

    /// Replace the trainable tensors (same order as [`Adapter::params`]).
    pub fn set_params(&mut self, mut p: Vec<Tensor<2>>) {
        p.reverse();
        for (_, l) in &mut self.layers {
            for t in l.a.iter_mut().chain(l.b.iter_mut()) {
                *t = p.pop().expect("param count");
            }
        }
    }

    /// Host copy: `(name, shape, data)` per tensor, named `layers.{l}.{target}.{a|b}`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        pollster::block_on(self.export_async())
    }

    /// Host copy, reading back asynchronously (required on WebGPU in the browser).
    pub async fn export_async(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut out = Vec::new();
        for (l, lora) in &self.layers {
            for (i, t) in TARGETS.iter().enumerate() {
                for (ab, x) in [("a", &lora.a[i]), ("b", &lora.b[i])] {
                    let x = x.clone().inner();
                    let shape = x.dims().to_vec();
                    let data = x.into_data_async().await.expect("read adapter").convert::<f32>().try_to_vec::<f32>().unwrap();
                    out.push((format!("layers.{l}.{t}.{ab}"), shape, data));
                }
            }
        }
        out
    }

    /// Rebuild from [`Adapter::export`] tensors.
    pub fn import(rank: usize, alpha: f32, tensors: &[(String, Vec<usize>, Vec<f32>)], device: &Device) -> Option<Self> {
        let mut layers: Vec<usize> = tensors
            .iter()
            .filter_map(|(n, _, _)| n.strip_prefix("layers.")?.split('.').next()?.parse().ok())
            .collect();
        layers.sort_unstable();
        layers.dedup();
        let find = |name: String| -> Option<Tensor<2>> {
            let (_, s, d) = tensors.iter().find(|(n, _, _)| *n == name)?;
            Some(Tensor::from_data(TensorData::new(d.clone(), [s[0], s[1]]), device))
        };
        let layers = layers
            .into_iter()
            .map(|l| {
                let a = TARGETS.iter().map(|t| find(format!("layers.{l}.{t}.a"))).collect::<Option<Vec<_>>>()?;
                let b = TARGETS.iter().map(|t| find(format!("layers.{l}.{t}.b"))).collect::<Option<Vec<_>>>()?;
                Some((l, LayerLora { a, b }))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { rank, alpha, layers })
    }
}

/// Small deterministic RNG (SplitMix64 + Box-Muller) so adapters init the same everywhere.
pub struct SplitMix(pub u64);

impl SplitMix {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    pub fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}
