//! BERT encoder in Burn. Weight layout: linear weights are `[in, out]`.

use crate::bundle::{Bundle, EncoderConfig};
use crate::error::Result;
use burn::module::{Module, Param};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};

pub fn tensor2(device: &Device, shape: &[usize], data: &[f32]) -> Tensor<2> {
    Tensor::from_data(TensorData::new(data.to_vec(), [shape[0], shape[1]]), device)
}

pub fn tensor1(device: &Device, data: &[f32]) -> Tensor<1> {
    Tensor::from_data(TensorData::new(data.to_vec(), [data.len()]), device)
}

#[derive(Module, Debug)]
pub struct Dense {
    pub weight: Param<Tensor<2>>,
    pub bias: Param<Tensor<1>>,
}

impl Dense {
    pub fn load(b: &Bundle, prefix: &str, device: &Device) -> Result<Self> {
        let (ws, w) = b.get(&format!("{prefix}.weight"))?;
        let (_, bi) = b.get(&format!("{prefix}.bias"))?;
        Ok(Self {
            weight: Param::from_tensor(tensor2(device, ws, w)),
            bias: Param::from_tensor(tensor1(device, bi)),
        })
    }

    pub fn new(input: usize, output: usize, device: &Device, seed: u64) -> Self {
        let k = (1.0 / input as f32).sqrt();
        let mut rng = crate::util::Rng::new(seed);
        let w: Vec<f32> = (0..input * output).map(|_| rng.uniform(-k, k)).collect();
        Self {
            weight: Param::from_tensor(tensor2(device, &[input, output], &w)),
            bias: Param::from_tensor(Tensor::zeros([output], device)),
        }
    }

    pub fn forward2(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weight.val()) + self.bias.val().unsqueeze_dim(0)
    }

    pub fn forward3(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let out = self.forward2(x.reshape([b * l, d]));
        let o = out.dims()[1];
        out.reshape([b, l, o])
    }

    pub fn export(&self, prefix: &str, out: &mut Vec<(String, Vec<usize>, Vec<f32>)>) {
        let w = self.weight.val();
        out.push((
            format!("{prefix}.weight"),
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
}

#[derive(Module, Debug)]
pub struct LayerNorm {
    pub gamma: Param<Tensor<1>>,
    pub beta: Param<Tensor<1>>,
    #[module(skip)]
    pub eps: f64,
}

impl LayerNorm {
    pub fn load(b: &Bundle, prefix: &str, eps: f64, device: &Device) -> Result<Self> {
        let (_, g) = b.get(&format!("{prefix}.gamma"))?;
        let (_, be) = b.get(&format!("{prefix}.beta"))?;
        Ok(Self {
            gamma: Param::from_tensor(tensor1(device, g)),
            beta: Param::from_tensor(tensor1(device, be)),
            eps,
        })
    }

    pub fn forward3(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(2);
        let xc = x - mean;
        let var = xc.clone().powi_scalar(2).mean_dim(2);
        let xn = xc / var.add_scalar(self.eps).sqrt();
        xn * self.gamma.val().unsqueeze_dims::<3>(&[0, 1])
            + self.beta.val().unsqueeze_dims::<3>(&[0, 1])
    }
}

#[derive(Module, Debug)]
pub struct Layer {
    pub q: Dense,
    pub k: Dense,
    pub v: Dense,
    pub attn_out: Dense,
    pub attn_ln: LayerNorm,
    pub inter: Dense,
    pub out: Dense,
    pub out_ln: LayerNorm,
    #[module(skip)]
    pub heads: usize,
}

impl Layer {
    pub fn forward(&self, x: Tensor<3>, mask_bias: Tensor<4>) -> Tensor<3> {
        let [b, l, h] = x.dims();
        let dh = h / self.heads;
        let split = |t: Tensor<3>| t.reshape([b, l, self.heads, dh]).swap_dims(1, 2);
        let q = split(self.q.forward3(x.clone()));
        let k = split(self.k.forward3(x.clone()));
        let v = split(self.v.forward3(x.clone()));
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar((dh as f32).sqrt()) + mask_bias;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, l, h]);
        let x = self.attn_ln.forward3(x + self.attn_out.forward3(ctx));
        let inter = gelu(self.inter.forward3(x.clone()));
        self.out_ln.forward3(x + self.out.forward3(inter))
    }
}

#[derive(Module, Debug)]
pub struct Bert {
    pub word: Param<Tensor<2>>,
    pub pos: Param<Tensor<2>>,
    pub token_type: Param<Tensor<2>>,
    pub emb_ln: LayerNorm,
    pub layers: Vec<Layer>,
}

/// A padded batch ready for the encoder.
pub struct Batch {
    pub ids: Vec<Vec<u32>>,
    pub max_len: usize,
}

impl Bert {
    pub fn load(b: &Bundle, cfg: &EncoderConfig, device: &Device) -> Result<Self> {
        let get2 = |n: &str| -> Result<Tensor<2>> {
            let (s, d) = b.get(n)?;
            Ok(tensor2(device, s, d))
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("encoder.layer.{i}");
            layers.push(Layer {
                q: Dense::load(b, &format!("{p}.q"), device)?,
                k: Dense::load(b, &format!("{p}.k"), device)?,
                v: Dense::load(b, &format!("{p}.v"), device)?,
                attn_out: Dense::load(b, &format!("{p}.attn_out"), device)?,
                attn_ln: LayerNorm::load(b, &format!("{p}.attn_ln"), cfg.ln_eps, device)?,
                inter: Dense::load(b, &format!("{p}.inter"), device)?,
                out: Dense::load(b, &format!("{p}.out"), device)?,
                out_ln: LayerNorm::load(b, &format!("{p}.out_ln"), cfg.ln_eps, device)?,
                heads: cfg.heads,
            });
        }
        Ok(Self {
            word: Param::from_tensor(get2("embeddings.word")?),
            pos: Param::from_tensor(get2("embeddings.position")?),
            token_type: Param::from_tensor(get2("embeddings.token_type")?),
            emb_ln: LayerNorm::load(b, "embeddings.ln", cfg.ln_eps, device)?,
            layers,
        })
    }

    /// Returns hidden states `[B, L, H]` and the pad mask as `[B, L]` floats (1 = real token).
    pub fn forward(&self, batch: &Batch, device: &Device) -> (Tensor<3>, Tensor<2>) {
        let bsz = batch.ids.len();
        let l = batch.max_len;
        let mut flat = Vec::with_capacity(bsz * l);
        let mut keep = Vec::with_capacity(bsz * l);
        let mut bias = Vec::with_capacity(bsz * l);
        for row in &batch.ids {
            for j in 0..l {
                if j < row.len() {
                    flat.push(row[j] as i64);
                    keep.push(1.0f32);
                    bias.push(0.0f32);
                } else {
                    flat.push(0);
                    keep.push(0.0);
                    bias.push(-10000.0);
                }
            }
        }
        let hdim = self.word.val().dims()[1];
        let ids = Tensor::<1, Int>::from_data(TensorData::new(flat, [bsz * l]), device);
        let words = self.word.val().select(0, ids).reshape([bsz, l, hdim]);
        let pos = self.pos.val().narrow(0, 0, l).unsqueeze_dim::<3>(0);
        let tt = self.token_type.val().narrow(0, 0, 1).unsqueeze_dim::<3>(0);
        let mut x = self.emb_ln.forward3(words + pos + tt);
        let mask_bias =
            Tensor::<2>::from_data(TensorData::new(bias, [bsz, l]), device).reshape([bsz, 1, 1, l]);
        for layer in &self.layers {
            x = layer.forward(x, mask_bias.clone());
        }
        let keep = Tensor::<2>::from_data(TensorData::new(keep, [bsz, l]), device);
        (x, keep)
    }
}

/// Pool hidden states into one vector per sequence.
pub fn pool(hidden: Tensor<3>, keep: Tensor<2>, pooling: &str) -> Tensor<2> {
    let [b, _, h] = hidden.dims();
    if pooling == "cls" {
        hidden.narrow(1, 0, 1).reshape([b, h])
    } else {
        let k3 = keep.clone().unsqueeze_dim::<3>(2);
        let summed = (hidden * k3).sum_dim(1).reshape([b, h]);
        let count = keep.sum_dim(1).clamp_min(1.0);
        summed / count
    }
}

/// L2-normalize rows.
pub fn l2_normalize(x: Tensor<2>) -> Tensor<2> {
    let n = x.clone().powi_scalar(2).sum_dim(1).sqrt().clamp_min(1e-12);
    x / n
}

/// GELU on a 2D tensor (exact, erf-based).
pub fn gelu_t2(x: Tensor<2>) -> Tensor<2> {
    gelu(x)
}
