//! Custom GPU kernels (CubeCL), used on the Cube backends (WebGPU, Metal, CUDA).
//!
//! The model is launch-bound at small batch: per layer it issues dozens of tiny kernels. These
//! kernels fuse the worst offenders into one launch each. CPU keeps the composed tensor path.

use burn::backend::{backend_extension, tensor::FloatTensor, Dispatch};
use burn::tensor::{Shape, Tensor};
use burn_cubecl::{kernel::into_contiguous, tensor::CubeTensor, CubeBackend};
use cubecl::{calculate_cube_count_elemwise, CubeDim};
use gpu::{hadamard_mlp_kernel, mhc_mix_kernel};
pub use gpu::{HADA_B, HADA_N};

mod gpu {
    use cubecl::{cube, prelude::*};

    /// One unit per output element. Each unit recomputes its token's 4x4 Sinkhorn in registers
    /// (640 flops at 20 iterations), which is far cheaper than the ~80 reduction launches it replaces.
    #[cube(launch)]
    pub fn mhc_mix_kernel<F: Float>(
        logits: &Tensor<F>,
        stream: &Tensor<F>,
        hpost: &Tensor<F>,
        y: &Tensor<F>,
        output: &mut Tensor<F>,
        iters: u32,
        #[define(F)] _dtype: ElemType,
    ) {
        let pos = ABSOLUTE_POS as usize;
        if pos >= output.len() {
            terminate!();
        }
        let channels = y.shape(y.rank() - 1);
        let c = pos % channels;
        let lane_row = pos / channels;
        let i = lane_row % 4;
        let n = lane_row / 4;

        let base = n * 16;
        let mut k = Array::<F>::new(16usize);
        #[unroll]
        for r in 0..4usize {
            let row = base + r * 4;
            let m = F::max(F::max(logits[row], logits[row + 1]), F::max(logits[row + 2], logits[row + 3]));
            #[unroll]
            for col in 0..4usize {
                k[r * 4 + col] = F::exp(logits[row + col] - m);
            }
        }
        for _ in 0..iters {
            #[unroll]
            for r in 0..4usize {
                let s = k[r * 4] + k[r * 4 + 1] + k[r * 4 + 2] + k[r * 4 + 3];
                #[unroll]
                for col in 0..4usize {
                    k[r * 4 + col] = k[r * 4 + col] / s;
                }
            }
            #[unroll]
            for col in 0..4usize {
                let s = k[col] + k[4 + col] + k[8 + col] + k[12 + col];
                #[unroll]
                for r in 0..4usize {
                    k[r * 4 + col] = k[r * 4 + col] / s;
                }
            }
        }

        let mut acc = hpost[n * 4 + i] * y[n * channels + c];
        #[unroll]
        for j in 0..4usize {
            acc += k[i * 4 + j] * stream[(n * 4 + j) * channels + c];
        }
        output[pos] = acc;
    }

    /// Hadamard MLP width, Kronecker block, and threads per token. The kernel is written for these.
    pub const HADA_N: usize = 1024;
    pub const HADA_B: usize = 32;
    pub const HADA_THREADS: usize = 256;

    /// `z <- A^T (z viewed as 32x32) B`, in shared memory. `tmp` is scratch.
    #[cube]
    fn kron_apply<F: Float>(
        z: &mut Shared<[F]>,
        tmp: &mut Shared<[F]>,
        mats: &Tensor<F>,
        a_off: usize,
        b_off: usize,
        tid: usize,
    ) {
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let i = o / 32usize;
            let l = o % 32usize;
            let mut s = F::new(0.0);
            for j in 0..32usize {
                s += z[i * 32usize + j] * mats[b_off + j * 32usize + l];
            }
            tmp[o] = s;
        }
        sync_cube();
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let k = o / 32usize;
            let l = o % 32usize;
            let mut s = F::new(0.0);
            for i in 0..32usize {
                s += mats[a_off + i * 32usize + k] * tmp[i * 32usize + l];
            }
            z[o] = s;
        }
        sync_cube();
    }

    /// The whole Hadamard MLP for one token per cube (256 units, 1024-wide shared buffers).
    ///
    /// `vecs [5, 1024]` = d1, d2, b2, d3, d4; `mats [6, 32, 32]` = w1a, w1b, w2a, w2b, w3a, w3b;
    /// `perms [2, 1024]` hold the two permutations as floats.
    #[cube(launch)]
    pub fn hadamard_mlp_kernel<F: Float>(
        x: &Tensor<F>,
        cond: &Tensor<F>,
        vecs: &Tensor<F>,
        mats: &Tensor<F>,
        perms: &Tensor<F>,
        output: &mut Tensor<F>,
        #[define(F)] _dtype: ElemType,
    ) {
        let n = CUBE_POS as usize;
        let tokens = x.shape(0);
        if n >= tokens {
            terminate!();
        }
        let d = x.shape(1);
        let tid = UNIT_POS as usize;
        let mut z = Shared::<[F]>::new_slice(1024usize);
        let mut tmp = Shared::<[F]>::new_slice(1024usize);

        // z = pad(x) * d1
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let mut v = F::new(0.0);
            if o < d {
                v = x[n * d + o];
            }
            z[o] = v * vecs[o];
        }
        sync_cube();
        kron_apply::<F>(&mut z, &mut tmp, mats, 0usize, 1024usize, tid);

        // z = silu(d2 * cond * z[p1] + b2)
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let p = usize::cast_from(perms[o]);
            tmp[o] = z[p];
        }
        sync_cube();
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let a = vecs[1024usize + o] * cond[n * 1024usize + o] * tmp[o] + vecs[2048usize + o];
            z[o] = a / (F::new(1.0) + F::exp(F::new(0.0) - a));
        }
        sync_cube();
        kron_apply::<F>(&mut z, &mut tmp, mats, 2048usize, 3072usize, tid);

        // z = d3 * z[p2]
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            let p = usize::cast_from(perms[1024usize + o]);
            tmp[o] = z[p];
        }
        sync_cube();
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            z[o] = vecs[3072usize + o] * tmp[o];
        }
        sync_cube();
        kron_apply::<F>(&mut z, &mut tmp, mats, 4096usize, 5120usize, tid);

        // out = (d4 * z)[:d]
        #[unroll]
        for r in 0..4usize {
            let o = tid + r * 256usize;
            if o < d {
                output[n * d + o] = vecs[4096usize + o] * z[o];
            }
        }
    }
}

/// Lanes in the mHC residual stream. The kernel is written for exactly 4.
pub const LANES: usize = 4;

#[backend_extension(Cube, Fusion)]
pub trait NeedleKernels: burn::backend::Backend {
    /// mHC write-back: `sinkhorn(logits) @ stream + hpost * y`.
    ///
    /// `logits [N, 4, 4]`, `stream [N, 4, C]`, `hpost [N, 4, 1]`, `y [N, 1, C]` -> `[N, 4, C]`.
    #[fusion(dtype = stream, shape = stream)]
    fn mhc_mix(
        logits: FloatTensor<Self>,
        stream: FloatTensor<Self>,
        hpost: FloatTensor<Self>,
        y: FloatTensor<Self>,
        iters: u32,
    ) -> FloatTensor<Self>;

    /// Hadamard MLP for `x [N, d]` given `cond [N, 1024]` (the input-conditioned scale); see
    /// `gpu::hadamard_mlp_kernel` for the packed parameter layout. Returns `[N, d]`.
    #[fusion(dtype = x, shape = x)]
    fn hadamard_mlp(
        x: FloatTensor<Self>,
        cond: FloatTensor<Self>,
        vecs: FloatTensor<Self>,
        mats: FloatTensor<Self>,
        perms: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

impl NeedleKernels for CubeBackend {
    fn mhc_mix(
        logits: FloatTensor<Self>,
        stream: FloatTensor<Self>,
        hpost: FloatTensor<Self>,
        y: FloatTensor<Self>,
        iters: u32,
    ) -> FloatTensor<Self> {
        let logits = into_contiguous(logits);
        let stream = into_contiguous(stream);
        let hpost = into_contiguous(hpost);
        let y = into_contiguous(y);
        let dtype = stream.dtype;
        let shape: Shape = stream.meta.shape().clone();
        let total = shape.num_elements();
        let buffer = stream.client.empty(total * dtype.size());
        let output = CubeTensor::new_contiguous(stream.client.clone(), stream.device.clone(), shape, buffer, dtype);

        let cube_dim = CubeDim::new(&stream.client, total);
        let cube_count = calculate_cube_count_elemwise(&stream.client, total, cube_dim);
        mhc_mix_kernel::launch(
            &output.client,
            cube_count,
            cube_dim,
            logits.into_tensor_arg(),
            stream.into_tensor_arg(),
            hpost.into_tensor_arg(),
            y.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            iters,
            burn::backend::cubecl::dtype_to_storage_type(dtype),
        );
        output
    }

    fn hadamard_mlp(
        x: FloatTensor<Self>,
        cond: FloatTensor<Self>,
        vecs: FloatTensor<Self>,
        mats: FloatTensor<Self>,
        perms: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let x = into_contiguous(x);
        let cond = into_contiguous(cond);
        let vecs = into_contiguous(vecs);
        let mats = into_contiguous(mats);
        let perms = into_contiguous(perms);
        let dtype = x.dtype;
        let shape: Shape = x.meta.shape().clone();
        let tokens = shape[0];
        let buffer = x.client.empty(shape.num_elements() * dtype.size());
        let output = CubeTensor::new_contiguous(x.client.clone(), x.device.clone(), shape, buffer, dtype);
        let cube_count = calculate_cube_count_elemwise(&x.client, tokens * gpu::HADA_THREADS, CubeDim::new_1d(gpu::HADA_THREADS as u32));
        hadamard_mlp_kernel::launch(
            &output.client,
            cube_count,
            CubeDim::new_1d(gpu::HADA_THREADS as u32),
            x.into_tensor_arg(),
            cond.into_tensor_arg(),
            vecs.into_tensor_arg(),
            mats.into_tensor_arg(),
            perms.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            burn::backend::cubecl::dtype_to_storage_type(dtype),
        );
        output
    }
}

/// Fused Hadamard MLP over `x [N, d]`.
pub fn hadamard_mlp(x: Tensor<2>, cond: Tensor<2>, vecs: &Tensor<2>, mats: &Tensor<3>, perms: &Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(Dispatch::hadamard_mlp(
        x.into_dispatch(),
        cond.into_dispatch(),
        vecs.clone().into_dispatch(),
        mats.clone().into_dispatch(),
        perms.clone().into_dispatch(),
    ))
}

/// Tensor-level entry point. Shapes as in [`NeedleKernels::mhc_mix`], each with a leading batch
/// axis flattened into `N`.
pub fn mhc_mix(logits: Tensor<3>, stream: Tensor<3>, hpost: Tensor<3>, y: Tensor<3>, iters: u32) -> Tensor<3> {
    Tensor::from_dispatch(Dispatch::mhc_mix(
        logits.into_dispatch(),
        stream.into_dispatch(),
        hpost.into_dispatch(),
        y.into_dispatch(),
        iters,
    ))
}
