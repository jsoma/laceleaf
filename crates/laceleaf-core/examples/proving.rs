//! Subprocess for tests/core_v1/proving.py. Open and drain are separate so another
//! process can commit and attempt collection while the stream is still alive.
use laceleaf_core::Bucket;
use serde_json::{Value, json};
use std::io::{self, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bucket = Bucket::open(std::env::args_os().nth(1).expect("bucket path"))?;
    #[cfg(feature = "query")]
    let mut pending = None;
    #[cfg(feature = "query")]
    let engine = laceleaf_core::query::QueryEngine::open(&bucket)?;
    for line in io::stdin().lines() {
        let request = line?;
        let op: Value = serde_json::from_str(&request)?;
        let result = match op["op"].as_str() {
            #[cfg(feature = "query")]
            Some("query") => {
                pending = Some(engine.query(&bucket, op["sql"].as_str().unwrap(), None)?);
                Ok(Value::Null)
            }
            #[cfg(feature = "query")]
            Some("drain") => {
                let reader = pending.take().expect("query before drain");
                let path = bucket.path().join(format!("{}.ipc", std::process::id()));
                let mut writer = arrow::ipc::writer::StreamWriter::try_new(
                    std::fs::File::create(&path)?,
                    &reader.schema(),
                )?;
                for batch in reader {
                    writer.write(&batch?)?;
                }
                writer.finish()?;
                Ok(json!(path))
            }
            _ => bucket.call(&request, None),
        };
        let response = match result {
            Ok(value) => json!({"ok":value}),
            Err(e) => json!({"error":e.to_string()}),
        };
        println!("{response}");
        io::stdout().flush()?;
    }
    Ok(())
}
