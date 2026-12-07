//! Needle 3 (Cactus Compute, Apache-2.0) ported to Burn.
//!
//! Phase 0 of `docs/plan/needle.md`: a full-sequence float32 forward pass, parity-tested against
//! the JAX reference (`scripts/needle-ref/dump.py`), running on CPU (`Device::flex()`) and WebGPU.

pub mod bundle;
pub mod config;
pub mod error;
pub mod generate;
pub mod grammar;
pub mod lora;
#[cfg(feature = "wgpu")]
pub mod matmul;
#[cfg(feature = "wgpu")]
pub mod kernels;
pub mod model;
pub mod prompt;
pub mod tokenizer;
pub mod train;
pub mod weights;

pub use config::Config;
pub use error::{Error, Result};
pub use model::{Needle, Output, State, Trace};
pub use tokenizer::Tokenizer;
pub use weights::Checkpoint;
