//! The 8 exported `ll_*` symbols. Every entry point catches panics, checks its pointers, and reports failures
//! as `{"code","message"}` JSON through `out_err`. Strings returned to the caller are freed with
//! `ll_free_str`; IPC chunks with `ll_free_bytes`.

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::OnceLock;

use arrow::ipc::writer::StreamWriter;
use lcore::error::CoreError;
use lcore::query::{QueryEngine, QueryReader};
use lcore::Bucket;
use serde_json::Value;

pub struct LlHandle {
    bucket: Bucket,
    engine: OnceLock<QueryEngine>,
}

pub struct LlStream {
    reader: QueryReader,
    writer: Option<StreamWriter<Vec<u8>>>,
    pending: Option<Vec<u8>>,
    done: bool,
}

const OK: i32 = 0;
const ERR: i32 = -1;

fn err_json(code: &str, message: &str) -> String {
    serde_json::json!({ "code": code, "message": message }).to_string()
}

fn core_err(e: &CoreError) -> String {
    e.to_error_json()
}

unsafe fn put_str(out: *mut *mut c_char, s: String) {
    if out.is_null() {
        return;
    }
    let c = CString::new(s.replace('\0', "\u{FFFD}")).unwrap_or_default();
    unsafe { *out = c.into_raw() };
}

unsafe fn put_err(out_err: *mut *mut c_char, s: String) {
    unsafe { put_str(out_err, s) };
}

unsafe fn read_str<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(err_json("invalid_argument", &format!("{what} is NULL")));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| err_json("invalid_argument", &format!("{what} is not UTF-8")))
}

/// Run `f`, turning a panic or `Err` into `ERR` plus error JSON in `out_err`.
fn guarded(out_err: *mut *mut c_char, f: impl FnOnce() -> Result<i32, String>) -> i32 {
    if !out_err.is_null() {
        unsafe { *out_err = std::ptr::null_mut() };
    }
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(rc)) => rc,
        Ok(Err(e)) => {
            unsafe { put_err(out_err, e) };
            ERR
        }
        Err(_) => {
            unsafe { put_err(out_err, err_json("internal", "panic inside laceleaf")) };
            ERR
        }
    }
}

fn give_bytes(out_bytes: *mut *mut u8, out_len: *mut usize, bytes: Vec<u8>) {
    let boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    unsafe {
        *out_bytes = ptr;
        *out_len = len;
    }
}

/// Open a bucket. `opts_json` may be NULL or `{"read_only": bool}`; read-write opens create the bucket.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_open(
    path: *const c_char,
    opts_json: *const c_char,
    out_h: *mut *mut LlHandle,
    out_err: *mut *mut c_char,
) -> i32 {
    guarded(out_err, || {
        if out_h.is_null() {
            return Err(err_json("invalid_argument", "out_h is NULL"));
        }
        unsafe { *out_h = std::ptr::null_mut() };
        let path = unsafe { read_str(path, "path") }?;
        let read_only = if opts_json.is_null() {
            false
        } else {
            let text = unsafe { read_str(opts_json, "opts_json") }?;
            let opts: Value = serde_json::from_str(text).map_err(|e| err_json("invalid_argument", &e.to_string()))?;
            opts.get("read_only").and_then(Value::as_bool).unwrap_or(false)
        };
        let bucket = if read_only { Bucket::open_read_only(Path::new(path)) } else { Bucket::open(Path::new(path)) }
            .map_err(|e| core_err(&e))?;
        let handle = Box::new(LlHandle { bucket, engine: OnceLock::new() });
        unsafe { *out_h = Box::into_raw(handle) };
        Ok(OK)
    })
}

/// Close a handle. Streams opened from it must be closed first.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_close(h: *mut LlHandle) {
    if !h.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(h) })));
    }
}

/// Run one JSON operation (`{"op": ...}`); `in_bytes` may be NULL when `in_len` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_call(
    h: *mut LlHandle,
    op_json: *const c_char,
    in_bytes: *const u8,
    in_len: usize,
    out_json: *mut *mut c_char,
    out_err: *mut *mut c_char,
) -> i32 {
    guarded(out_err, || {
        if !out_json.is_null() {
            unsafe { *out_json = std::ptr::null_mut() };
        }
        let handle = unsafe { h.as_ref() }.ok_or_else(|| err_json("invalid_argument", "handle is NULL"))?;
        let op = unsafe { read_str(op_json, "op_json") }?;
        let bytes = if in_bytes.is_null() || in_len == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(in_bytes, in_len) })
        };
        let result = handle.bucket.call(op, bytes).map_err(|e| core_err(&e))?;
        unsafe { put_str(out_json, result.to_string()) };
        Ok(OK)
    })
}

/// Start a read-only query. `params_json` may be NULL or a JSON list of scalars bound to `?` placeholders.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_query_open(
    h: *mut LlHandle,
    sql: *const c_char,
    params_json: *const c_char,
    out_s: *mut *mut LlStream,
    out_err: *mut *mut c_char,
) -> i32 {
    guarded(out_err, || {
        if out_s.is_null() {
            return Err(err_json("invalid_argument", "out_s is NULL"));
        }
        unsafe { *out_s = std::ptr::null_mut() };
        let handle = unsafe { h.as_ref() }.ok_or_else(|| err_json("invalid_argument", "handle is NULL"))?;
        let sql = unsafe { read_str(sql, "sql") }?;
        let params = if params_json.is_null() { None } else { Some(unsafe { read_str(params_json, "params_json") }?) };
        let engine = match handle.engine.get() {
            Some(e) => e,
            None => {
                let e = QueryEngine::open(&handle.bucket).map_err(|e| core_err(&e))?;
                let _ = handle.engine.set(e);
                handle.engine.get().expect("engine was just set")
            }
        };
        let reader = engine.query(&handle.bucket, sql, params).map_err(|e| core_err(&e))?;
        let schema = reader.schema();
        let mut writer =
            StreamWriter::try_new(Vec::new(), &schema).map_err(|e| err_json("arrow", &e.to_string()))?;
        let first = std::mem::take(writer.get_mut());
        let stream = Box::new(LlStream { reader, writer: Some(writer), pending: Some(first), done: false });
        unsafe { *out_s = Box::into_raw(stream) };
        Ok(OK)
    })
}

/// Next chunk of the query's Arrow IPC stream: returns 1 with a chunk, 0 at a clean end, -1 on error.
/// The first chunk always holds the schema, so an empty result still names its columns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_query_next_ipc(
    s: *mut LlStream,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
    out_err: *mut *mut c_char,
) -> i32 {
    guarded(out_err, || {
        if out_bytes.is_null() || out_len.is_null() {
            return Err(err_json("invalid_argument", "out_bytes and out_len must not be NULL"));
        }
        unsafe {
            *out_bytes = std::ptr::null_mut();
            *out_len = 0;
        }
        let stream = unsafe { s.as_mut() }.ok_or_else(|| err_json("invalid_argument", "stream is NULL"))?;
        if let Some(first) = stream.pending.take() {
            give_bytes(out_bytes, out_len, first);
            return Ok(1);
        }
        if stream.done {
            return Ok(0);
        }
        let Some(writer) = stream.writer.as_mut() else {
            return Ok(0);
        };
        match stream.reader.next_batch() {
            Some(Ok(batch)) => {
                writer.write(&batch).map_err(|e| err_json("arrow", &e.to_string()))?;
                let chunk = std::mem::take(writer.get_mut());
                give_bytes(out_bytes, out_len, chunk);
                Ok(1)
            }
            Some(Err(e)) => {
                stream.done = true;
                stream.writer = None;
                Err(core_err(&e))
            }
            None => {
                stream.done = true;
                let mut writer = stream.writer.take().expect("writer present");
                writer.finish().map_err(|e| err_json("arrow", &e.to_string()))?;
                let tail = writer.into_inner().map_err(|e| err_json("arrow", &e.to_string()))?;
                if tail.is_empty() {
                    return Ok(0);
                }
                give_bytes(out_bytes, out_len, tail);
                Ok(1)
            }
        }
    })
}

/// Close a stream and release its hold on retired Parquet parts. Closing before the end is allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_query_close(s: *mut LlStream) {
    if !s.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(s) })));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_free_str(p: *mut c_char) {
    if !p.is_null() {
        drop(unsafe { CString::from_raw(p) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ll_free_bytes(p: *mut u8, len: usize) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)) });
    }
}
