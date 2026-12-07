//! Needle 3 geometry, read from the checkpoint's `config` metadata.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub max_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub engram_slots: usize,
    pub engram_layers: Vec<usize>,
    pub sliding_window: usize,
    pub global_layers: Vec<usize>,
    pub mhc_lanes: usize,
    pub qkv_conv_taps: usize,
    #[serde(default)]
    pub out_vocab: usize,
    #[serde(default = "default_probes")]
    pub confidence_probes: usize,
    #[serde(default = "default_probes")]
    pub confidence_queries: usize,
}

fn default_rope_theta() -> f32 {
    100_000.0
}
fn default_probes() -> usize {
    4
}

/// N-gram orders hashed by every Engram site.
pub const ENGRAM_ORDERS: [usize; 2] = [2, 3];
/// Width of one hashed sub-embedding.
pub const ENGRAM_SUB_DIM: usize = 128;
/// Causal taps of the Engram value convolution (dilated by the largest order).
pub const ENGRAM_CONV_TAPS: usize = 4;
/// Rank of the input-conditioned scale inside the Hadamard MLP.
pub const HADA_COND_RANK: usize = 8;
/// Sinkhorn iterations for the residual lane mixer.
pub const SINKHORN_ITERS: usize = 20;

impl Config {
    /// Hash heads per n-gram order (3 for d_model 768).
    pub fn engram_heads(&self) -> usize {
        (self.d_model / (ENGRAM_ORDERS.len() * ENGRAM_SUB_DIM)).max(1)
    }

    pub fn engram_tables(&self) -> usize {
        ENGRAM_ORDERS.len() * self.engram_heads()
    }

    /// Hadamard MLP width: d_model rounded up to a power of two.
    pub fn hada_width(&self) -> usize {
        self.d_model.next_power_of_two()
    }

    /// Kronecker factor sizes for the Hadamard MLP.
    pub fn hada_blocks(&self) -> (usize, usize) {
        let n = self.hada_width();
        let bits = usize::BITS - (n - 1).leading_zeros();
        let a = 1usize << (bits / 2);
        (a, n / a)
    }
}

/// The original layers kept by a depth-`depth` subnetwork: both endpoints, then interior
/// layers by repeatedly bisecting the largest gap. Nested: depth 4 contains depth 2, and so on.
pub fn ladder_layers(num_layers: usize, depth: usize) -> Vec<usize> {
    assert!((2..=num_layers).contains(&depth), "depth must be in [2, {num_layers}]");
    let mut selected = vec![0, num_layers - 1];
    let mut order = selected.clone();
    while order.len() < num_layers {
        selected.sort_unstable();
        let (_, left, right) = selected
            .windows(2)
            .filter(|w| w[1] - w[0] > 1)
            .map(|w| (w[1] - w[0], w[0], w[1]))
            // Largest gap; ties go to the leftmost gap.
            .max_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)))
            .expect("a gap remains");
        let mid = (left + right) / 2;
        selected.push(mid);
        order.push(mid);
    }
    let mut out = order[..depth].to_vec();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_matches_reference() {
        assert_eq!(ladder_layers(20, 2), vec![0, 19]);
        assert_eq!(ladder_layers(20, 4), vec![0, 9, 14, 19]);
        assert_eq!(ladder_layers(20, 8), vec![0, 4, 6, 9, 11, 14, 16, 19]);
        assert_eq!(
            ladder_layers(20, 16),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 16, 17, 19]
        );
        assert_eq!(ladder_layers(20, 20), (0..20).collect::<Vec<_>>());
    }
}
