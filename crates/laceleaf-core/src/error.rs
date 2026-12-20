use thiserror::Error;

pub type CoreResult<T> = Result<T, CoreError>;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid_argument: {0}")]
    InvalidArgument(String),

    #[error("not_found: {0}")]
    NotFound(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("read_only: {0}")]
    ReadOnly(String),

    #[error("unsupported_version: {0}")]
    UnsupportedVersion(String),

    #[error("citation_mismatch: {0}")]
    CitationMismatch(String),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("arrow: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    #[error("parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    #[error("query_error: {0}")]
    Query(String),

    #[error("internal: {0}")]
    Internal(String),
}

impl CoreError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "invalid_argument",
            Self::NotFound(_) => "not_found",
            Self::Conflict(_) => "conflict",
            Self::ReadOnly(_) => "read_only",
            Self::UnsupportedVersion(_) => "unsupported_version",
            Self::CitationMismatch(_) => "citation_mismatch",
            Self::Io(_) => "io",
            Self::Sqlite(_) => "sqlite",
            Self::Json(_) => "json",
            Self::Arrow(_) => "arrow",
            Self::Parquet(_) => "parquet",
            Self::Query(_) => "query_error",
            Self::Internal(_) => "internal",
        }
    }

    pub fn to_error_json(&self) -> String {
        serde_json::json!({
            "code": self.code(),
            "message": self.to_string(),
        })
        .to_string()
    }
}
