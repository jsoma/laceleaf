//! Read-only SQL over one bucket revision. The catalog is snapshotted under `LOCK_SH`, exposed to DuckDB,
//! and streamed as Arrow batches; the returned reader keeps `LOCK_SH` until it is dropped.

mod export;
pub mod views;

pub use export::{Export, ExportedTable};

use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Mutex;
use std::thread::JoinHandle;

use arrow::datatypes::SchemaRef;
use arrow::error::ArrowError;
use arrow::record_batch::{RecordBatch, RecordBatchReader};
use duckdb::types::Value as DuckValue;
use serde_json::Value;

use crate::error::{CoreError, CoreResult};
use crate::lock::SharedGcGuard;
use crate::Bucket;

/// Batches buffered between the DuckDB thread and the consumer.
const CHANNEL_DEPTH: usize = 2;

fn duck(e: duckdb::Error) -> CoreError {
    CoreError::Query(e.to_string())
}

/// One DuckDB database per open bucket; each query runs on its own cloned connection with its own temp views.
pub struct QueryEngine {
    db: Mutex<duckdb::Connection>,
}

fn parse_params(params_json: Option<&str>) -> CoreResult<Vec<DuckValue>> {
    let Some(text) = params_json.filter(|t| !t.trim().is_empty()) else {
        return Ok(Vec::new());
    };
    let items = match serde_json::from_str::<Value>(text)? {
        Value::Null => return Ok(Vec::new()),
        Value::Array(items) => items,
        _ => return Err(CoreError::InvalidArgument("params must be a JSON list".into())),
    };
    items
        .into_iter()
        .map(|item| match item {
            Value::Null => Ok(DuckValue::Null),
            Value::Bool(b) => Ok(DuckValue::Boolean(b)),
            Value::Number(n) => match (n.as_i64(), n.as_f64()) {
                (Some(i), _) => Ok(DuckValue::BigInt(i)),
                (None, Some(f)) => Ok(DuckValue::Double(f)),
                _ => Err(CoreError::InvalidArgument(format!("unsupported number {n}"))),
            },
            Value::String(s) => Ok(DuckValue::Text(s)),
            other => Err(CoreError::InvalidArgument(format!("params must be scalars, got {other}"))),
        })
        .collect()
}

/// Wrap the caller's text as a subquery so only one read-only SELECT can run.
fn wrap_select(sql: &str) -> CoreResult<String> {
    let trimmed = sql.trim().trim_end_matches(';').trim_end();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidArgument("empty query".into()));
    }
    Ok(format!("SELECT * FROM ({trimmed}\n) AS __ll_query"))
}

impl QueryEngine {
    pub fn open(bucket: &Bucket) -> CoreResult<Self> {
        let db = duckdb::Connection::open_in_memory().map_err(duck)?;
        let tables = bucket.path().join("tables");
        let dir = tables.to_string_lossy().replace('\'', "''");
        db.execute_batch(&format!(
            "SET autoinstall_known_extensions = false; SET autoload_known_extensions = false; \
             SET allowed_directories = ['{dir}']; SET enable_external_access = false; SET lock_configuration = true;"
        ))
        .map_err(duck)?;
        Ok(Self { db: Mutex::new(db) })
    }

    /// A fresh connection to the sandboxed engine; each carries its own temp views.
    fn connection(&self) -> CoreResult<duckdb::Connection> {
        self.db
            .lock()
            .map_err(|_| CoreError::Internal("query engine mutex poisoned".into()))?
            .try_clone()
            .map_err(duck)
    }

    /// Run one read-only query. The reader yields the schema even for zero rows and holds `LOCK_SH` until dropped.
    pub fn query(&self, bucket: &Bucket, sql: &str, params_json: Option<&str>) -> CoreResult<QueryReader> {
        let values = parse_params(params_json)?;
        let wrapped = wrap_select(sql)?;
        let mut needed = Default::default();
        let (guard, snap) = bucket.open_snapshot_for(|rels, targets| {
            needed = views::reachable(sql, rels, targets);
            views::want(&needed, rels, targets)
        })?;
        let rev = snap.head_rev;
        let conn = self.connection()?;
        let (tx, rx) = sync_channel::<Message>(CHANNEL_DEPTH);
        let handle = std::thread::spawn(move || {
            let run = || -> CoreResult<()> {
                views::install(&conn, &snap, &needed)?;
                let mut stmt = conn.prepare(&wrapped).map_err(duck)?;
                let stream = stmt.stream_arrow(duckdb::params_from_iter(values.iter())).map_err(duck)?;
                if tx.send(Message::Schema(stream.get_schema())).is_err() {
                    return Ok(());
                }
                for batch in stream {
                    let item = batch.map_err(duck);
                    let failed = item.is_err();
                    if tx.send(Message::Batch(item)).is_err() || failed {
                        break;
                    }
                }
                Ok(())
            };
            if let Err(e) = run() {
                let _ = tx.send(Message::Failed(e));
            }
        });
        let schema = match rx.recv() {
            Ok(Message::Schema(s)) => s,
            Ok(Message::Failed(e)) => {
                let _ = handle.join();
                return Err(e);
            }
            Ok(Message::Batch(_)) | Err(_) => {
                let _ = handle.join();
                return Err(CoreError::Internal("query thread ended before sending a schema".into()));
            }
        };
        Ok(QueryReader { rev, schema, rx: Some(rx), handle: Some(handle), _guard: guard })
    }
}

enum Message {
    Schema(SchemaRef),
    Batch(CoreResult<RecordBatch>),
    Failed(CoreError),
}

/// Owned stream of one query's batches. `next_batch` returns `None` only at a clean end; a failure mid-stream
/// is returned as `Some(Err(..))`. Dropping the reader joins its thread and then releases `LOCK_SH`.
pub struct QueryReader {
    rev: i64,
    schema: SchemaRef,
    rx: Option<Receiver<Message>>,
    handle: Option<JoinHandle<()>>,
    _guard: SharedGcGuard,
}

impl QueryReader {
    pub fn snapshot_rev(&self) -> i64 {
        self.rev
    }

    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    pub fn next_batch(&mut self) -> Option<CoreResult<RecordBatch>> {
        let rx = self.rx.as_ref()?;
        match rx.recv() {
            Ok(Message::Batch(Ok(b))) => Some(Ok(b)),
            Ok(Message::Batch(Err(e))) | Ok(Message::Failed(e)) => {
                self.rx = None;
                Some(Err(e))
            }
            Ok(Message::Schema(_)) => {
                self.rx = None;
                Some(Err(CoreError::Internal("query thread sent a second schema".into())))
            }
            Err(_) => {
                self.rx = None;
                None
            }
        }
    }
}

impl Iterator for QueryReader {
    type Item = Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch().map(|r| r.map_err(|e| ArrowError::ExternalError(Box::new(e))))
    }
}

impl RecordBatchReader for QueryReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Drop for QueryReader {
    fn drop(&mut self) {
        self.rx = None;
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
