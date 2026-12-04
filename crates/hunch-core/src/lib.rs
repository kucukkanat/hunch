//! # hunch-core
//!
//! Tiny models for typed decisions (Jev-compatible) and entity extraction.
//! Runs on CPU natively and in WASM; trains small heads on top of a frozen encoder.

pub mod api;
pub mod bert;
pub mod bundle;
pub mod convert;
pub mod error;
pub mod heads;
pub mod metrics;
pub mod model;
pub mod schema;
pub mod tokenizer;
pub mod train;
pub mod typed;
pub mod util;

pub use api::{Answer, DecisionRequest, DecisionResponse, Kind, Question, Span, Usage, Warning};
pub use bundle::{Bundle, Header, Quant};
pub use error::{HunchError, Result};
pub use model::Model;

pub use train::{Example, Progress, TrainOptions, TrainReport};

#[cfg(feature = "derive")]
pub use hunch_derive::{Choice, Task};
pub use serde_json;
pub use typed::{Answers, Choice, Noul, Score, Spans};
