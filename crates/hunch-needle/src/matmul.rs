//! Batched matmul kernel for the GPU, with an autodiff backward.
//!
//! Burn picks its matmul kernel by autotuning, which browsers cannot do (no GPU timers); its
//! untuned fallback is slow for Needle's shapes (a `[1, 768] x [768, 768]` product took ~13 ms
//! in Chrome). This kernel is simple and predictable: a GEMV path when the left side has few
//! rows (decoding), and 16x16 shared-memory tiles otherwise.

use burn::backend::autodiff::checkpoint::{base::Checkpointer, strategy::CheckpointStrategy};
use burn::backend::autodiff::grads::Gradients;
use burn::backend::autodiff::ops::{Backward, Ops, OpsKind};
use burn::backend::autodiff::{Autodiff, NodeId};
use burn::backend::{backend_extension, tensor::FloatTensor, Dispatch, TensorMetadata};
use burn::tensor::{Shape, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor, CubeBackend};
use cubecl::{CubeCount, CubeDim};
use std::sync::atomic::{AtomicBool, Ordering};

/// Left sides with at most this many rows use the GEMV kernel.
const GEMV_ROWS: usize = 8;
const TILE: u32 = 16;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Route the model's matmuls through this kernel (GPU devices only).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

mod gpu {
    use cubecl::{cube, prelude::*};

    /// `out[b, m, n] = sum_k a[b, m, k] * w[b?, k, n]` for few rows: one unit per output
    /// column `n`, all rows at once; reads of `w` are coalesced across units.
    #[cube(launch)]
    pub fn gemv_kernel<F: Float>(a: &Tensor<F>, w: &Tensor<F>, out: &mut Tensor<F>, w_batched: u32, #[define(F)] _dtype: ElemType) {
        let batch = CUBE_POS_Y as usize;
        let n = ABSOLUTE_POS_X as usize;
        let rows = a.shape(1);
        let k_dim = a.shape(2);
        let cols = w.shape(2);
        if n >= cols {
            terminate!();
        }
        let a_base = batch * rows * k_dim;
        let w_base = batch * (w_batched as usize) * k_dim * cols;
        let mut acc = Array::<F>::new(8usize);
        #[unroll]
        for r in 0..8usize {
            acc[r] = F::new(0.0_f32);
        }
        for k in 0..k_dim {
            let wv = w[w_base + k * cols + n];
            #[unroll]
            for r in 0..8usize {
                if r < rows {
                    acc[r] += a[a_base + r * k_dim + k] * wv;
                }
            }
        }
        #[unroll]
        for r in 0..8usize {
            if r < rows {
                out[(batch * rows + r) * cols + n] = acc[r];
            }
        }
    }

    /// Tiled batched matmul: 16x16 output tiles, 16x16 shared-memory tiles of each operand.
    #[cube(launch)]
    pub fn tiled_kernel<F: Float>(a: &Tensor<F>, w: &Tensor<F>, out: &mut Tensor<F>, w_batched: u32, #[define(F)] _dtype: ElemType) {
        let batch = CUBE_POS_Z as usize;
        let rows = a.shape(1);
        let k_dim = a.shape(2);
        let cols = w.shape(2);
        let tx = UNIT_POS_X as usize;
        let ty = UNIT_POS_Y as usize;
        let m = CUBE_POS_Y as usize * 16usize + ty;
        let n = CUBE_POS_X as usize * 16usize + tx;
        let a_base = batch * rows * k_dim;
        let w_base = batch * (w_batched as usize) * k_dim * cols;
        let mut sa = Shared::<[F]>::new_slice(256usize);
        let mut sw = Shared::<[F]>::new_slice(256usize);
        let mut acc = F::new(0.0_f32);
        let tiles = (k_dim + 15) / 16;
        for t in 0..tiles {
            let ka = t * 16 + tx;
            let mut va = F::new(0.0_f32);
            if m < rows && ka < k_dim {
                va = a[a_base + m * k_dim + ka];
            }
            sa[ty * 16 + tx] = va;
            let kw = t * 16 + ty;
            let mut vw = F::new(0.0_f32);
            if kw < k_dim && n < cols {
                vw = w[w_base + kw * cols + n];
            }
            sw[ty * 16 + tx] = vw;
            sync_cube();
            #[unroll]
            for k in 0..16usize {
                acc += sa[ty * 16 + k] * sw[k * 16 + tx];
            }
            sync_cube();
        }
        if m < rows && n < cols {
            out[(batch * rows + m) * cols + n] = acc;
        }
    }
}

#[backend_extension(Autodiff, Cube, Fusion: cfg(feature = "fusion"))]
pub trait NeedleMatmul: burn::backend::Backend {
    /// `a [B, M, K] x w [B or 1, K, N] -> [B, M, N]`.
    #[fusion(dtype = a, shape = bmm_shape(a, w))]
    fn bmm(a: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
}

fn bmm_shape(a: &Shape, w: &Shape) -> Shape {
    Shape::from([a[0], a[1], w[2]])
}

impl NeedleMatmul for CubeBackend {
    fn bmm(a: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        let (a, w) = (into_contiguous(a), into_contiguous(w));
        let dtype = a.dtype;
        let shape = bmm_shape(a.meta.shape(), w.meta.shape());
        let (batch, rows, cols) = (shape[0], shape[1], shape[2]);
        let w_batched = (w.meta.shape()[0] > 1) as u32;
        let buffer = a.client.empty(shape.num_elements() * dtype.size());
        let out = CubeTensor::new_contiguous(a.client.clone(), a.device.clone(), shape, buffer, dtype);
        let elem = burn::backend::cubecl::dtype_to_storage_type(dtype);
        if rows <= GEMV_ROWS {
            let count = CubeCount::Static((cols as u32).div_ceil(256), batch as u32, 1);
            gpu::gemv_kernel::launch(&out.client, count, CubeDim::new_1d(256), a.into_tensor_arg(), w.into_tensor_arg(), out.clone().into_tensor_arg(), w_batched, elem);
        } else {
            let count = CubeCount::Static((cols as u32).div_ceil(TILE), (rows as u32).div_ceil(TILE), batch as u32);
            gpu::tiled_kernel::launch(&out.client, count, CubeDim::new_2d(TILE, TILE), a.into_tensor_arg(), w.into_tensor_arg(), out.clone().into_tensor_arg(), w_batched, elem);
        }
        out
    }
}

impl<B: NeedleMatmul, C: CheckpointStrategy> NeedleMatmul for Autodiff<B, C> {
    fn bmm(a: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct BmmBackward;

        impl<B: NeedleMatmul> Backward<B, 2> for BmmBackward {
            type State = (NodeId, NodeId, Shape);

            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, checkpointer: &mut Checkpointer) {
                let [node_a, node_w] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let (a_state, w_state, w_shape) = ops.state;
                let a: FloatTensor<B> = checkpointer.retrieve_node_output(a_state);
                let w: FloatTensor<B> = checkpointer.retrieve_node_output(w_state);
                if let Some(node) = node_a {
                    // dA = dC x W^T
                    let wt = B::float_swap_dims(w, 1, 2);
                    grads.register::<B>(node.id, B::bmm(grad.clone(), wt));
                }
                if let Some(node) = node_w {
                    // dW = A^T x dC, summed over the batch when W was broadcast.
                    let at = B::float_swap_dims(a, 1, 2);
                    let mut gw = B::bmm(at, grad);
                    if w_shape[0] == 1 && gw.shape()[0] > 1 {
                        gw = B::float_sum_dim(gw, 0);
                    }
                    grads.register::<B>(node.id, gw);
                }
            }
        }

        match BmmBackward.prepare::<C>([a.node(), w.node()]).compute_bound().stateful() {
            OpsKind::Tracked(mut prep) => {
                let a_state = prep.checkpoint(&a);
                let w_state = prep.checkpoint(&w);
                let w_shape = w.primitive().shape();
                let out = B::bmm(a.primitive().clone(), w.into_primitive());
                prep.finish((a_state, w_state, w_shape), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::bmm(a.into_primitive(), w.into_primitive())),
        }
    }
}

/// Batched matmul on tensors: `[B, M, K] x [B or 1, K, N]`.
pub fn bmm(a: Tensor<3>, w: Tensor<3>) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::bmm(a.into_dispatch(), w.into_dispatch()))
}
