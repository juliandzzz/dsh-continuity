//! Shared error type and result alias for the continuity crate.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContinuityError {
    #[error("{0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("{0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    InvalidInput(String),

    #[error("{0}")]
    Http(String),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, ContinuityError>;

impl From<String> for ContinuityError {
    fn from(s: String) -> Self {
        ContinuityError::Other(s)
    }
}

impl From<&str> for ContinuityError {
    fn from(s: &str) -> Self {
        ContinuityError::Other(s.to_string())
    }
}

impl<T> From<std::sync::PoisonError<T>> for ContinuityError {
    fn from(e: std::sync::PoisonError<T>) -> Self {
        ContinuityError::Other(e.to_string())
    }
}

impl From<tokio::task::JoinError> for ContinuityError {
    fn from(e: tokio::task::JoinError) -> Self {
        ContinuityError::Other(e.to_string())
    }
}

impl From<ContinuityError> for napi::Error {
    fn from(e: ContinuityError) -> Self {
        napi::Error::from_reason(e.to_string())
    }
}
