//! # hunch-core
//!
//! Typed questions (Jev-compatible decisions and entity spans), tool calling and embeddings on
//! Cactus Compute's Needle 3, post-trained on your own data with LoRA. Runs natively and in
//! WASM, on CPU or WebGPU. The model engine lives in `hunch-needle`.

pub mod api;
pub mod error;
pub mod metrics;
pub mod model;
pub mod schema;
pub mod task;
pub mod train;
pub mod typed;
pub mod util;

pub use api::{Answer, DecisionRequest, DecisionResponse, Kind, Question, Span, Usage, Warning};
pub use error::{HunchError, Result};
pub use burn;
pub use hunch_needle;
pub use hunch_needle::bundle::{Bundle, Quant};
pub use model::{DecodeOptions, Model, TaskRecord, ToolRequest, ToolResponse};
pub use train::{Example, Progress, TrainOptions, TrainReport};

#[cfg(feature = "derive")]
pub use hunch_derive::{Choice, Task};
pub use serde_json;
pub use typed::{Answers, Choice, Noul, Score, Spans};
