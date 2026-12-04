use thiserror::Error;

/// Every error carries a stable machine-readable `code()`.
#[derive(Debug, Error)]
pub enum HunchError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("invalid criteria for question `{question}`: {reason}")]
    InvalidCriteria { question: String, reason: String },
    #[error("question `{0}` is not part of any trained task (strict mode)")]
    ZeroShotFallback(String),
    #[error("bundle error: {0}")]
    Bundle(String),
    #[error("training error: {0}")]
    Training(String),
    #[error("not implemented: {0}")]
    NotImplemented(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(String),
}

impl HunchError {
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::InvalidRequest(msg.into())
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) => "INVALID_REQUEST",
            Self::InvalidCriteria { .. } => "INVALID_CRITERIA",
            Self::ZeroShotFallback(_) => "ZERO_SHOT_FALLBACK",
            Self::Bundle(_) => "BUNDLE_ERROR",
            Self::Training(_) => "TRAINING_ERROR",
            Self::NotImplemented(_) => "NOT_IMPLEMENTED",
            Self::Json(_) => "INVALID_JSON",
            Self::Io(_) => "IO_ERROR",
        }
    }
}

impl From<std::io::Error> for HunchError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, HunchError>;
