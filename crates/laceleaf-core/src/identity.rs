use std::collections::BTreeMap;

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use sha2::{Digest as Sha2Digest, Sha256};

use crate::error::{CoreError, CoreResult};

/// Format an `f64` identically to CPython `repr(float)` / `json.dumps(float)`.
pub fn format_py_float(x: f64) -> CoreResult<String> {
    if !x.is_finite() {
        return Err(CoreError::InvalidArgument(format!(
            "non-finite float is not valid portable JSON: {x}"
        )));
    }
    if x == 0.0 {
        return Ok(if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        });
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let sci = format!("{:e}", x.abs());
    let (mant, exp_str) = sci
        .split_once('e')
        .ok_or_else(|| CoreError::Internal(format!("unexpected float format: {sci}")))?;
    let e: i32 = exp_str
        .parse()
        .map_err(|err| CoreError::Internal(format!("invalid float exponent: {err}")))?;
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&e) {
        if e >= 0 {
            let int_len = (e + 1) as usize;
            if digits.len() <= int_len {
                let zeros = "0".repeat(int_len - digits.len());
                Ok(format!("{sign}{digits}{zeros}.0"))
            } else {
                Ok(format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..]))
            }
        } else {
            let zeros = "0".repeat((-e - 1) as usize);
            Ok(format!("{sign}0.{zeros}{digits}"))
        }
    } else if digits.len() == 1 {
        Ok(format!("{sign}{digits}e{e:+03}"))
    } else {
        Ok(format!("{sign}{}.{}e{e:+03}", &digits[..1], &digits[1..]))
    }
}

/// Format a JSON string identically to CPython `json.dumps(s, ensure_ascii=True)`.
fn write_py_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if c.is_ascii() => out.push(c),
            c if (c as u32) <= 0xFFFF => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
        }
    }
    out.push('"');
}

fn write_py_number(n: &Number, out: &mut String) -> CoreResult<()> {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
    } else if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
    } else if let Some(f) = n.as_f64() {
        out.push_str(&format_py_float(f)?);
    } else {
        return Err(CoreError::InvalidArgument(format!("unsupported number: {n}")));
    }
    Ok(())
}

fn write_py_json_value(v: &Value, compact: bool, out: &mut String) -> CoreResult<()> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_py_number(n, out)?,
        Value::String(s) => write_py_json_string(s, out),
        Value::Array(arr) => {
            out.push('[');
            let sep = if compact { "," } else { ", " };
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push_str(sep);
                }
                write_py_json_value(item, compact, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let item_sep = if compact { "," } else { ", " };
            let kv_sep = if compact { ":" } else { ": " };
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            for (idx, (k, val)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push_str(item_sep);
                }
                write_py_json_string(k, out);
                out.push_str(kv_sep);
                write_py_json_value(val, compact, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serialize JSON identically to Python `json.dumps(v, sort_keys=True, ensure_ascii=True)`.
pub fn py_json_dumps(v: &Value, compact: bool) -> CoreResult<String> {
    let mut out = String::new();
    write_py_json_value(v, compact, &mut out)?;
    Ok(out)
}

/// Canonical compact JSON for location/meta/key records (matches `plugins.canonical_json`).
pub fn canonical_json(v: &Value) -> CoreResult<String> {
    py_json_dumps(v, true)
}

/// Deterministic blake2b hex digest matching `laceleaf.schema.digest(*parts, size=size)`.
pub fn digest(parts: &[Value], size: usize) -> CoreResult<String> {
    if size == 0 || size > 64 {
        return Err(CoreError::InvalidArgument(format!(
            "digest size must be in 1..=64, got {size}"
        )));
    }
    let arr = Value::Array(parts.to_vec());
    let serialized = py_json_dumps(&arr, false)?;
    let mut hasher = Blake2bVar::new(size)
        .map_err(|e| CoreError::InvalidArgument(format!("blake2b size error: {e}")))?;
    hasher.update(serialized.as_bytes());
    let mut buf = vec![0u8; size];
    hasher
        .finalize_variable(&mut buf)
        .map_err(|e| CoreError::Internal(format!("blake2b finalize error: {e}")))?;
    Ok(hex::encode(buf))
}

/// Deterministic SHA-256 row hash matching `laceleaf.storage.row_types._row_hash(row, columns)`.
pub fn row_hash(row: &Map<String, Value>, columns: &[String]) -> CoreResult<String> {
    let payload: Vec<Value> = columns
        .iter()
        .map(|col| {
            let val = row.get(col).cloned().unwrap_or(Value::Null);
            Value::Array(vec![Value::String(col.clone()), val])
        })
        .collect();
    let raw = py_json_dumps(&Value::Array(payload), true)?;
    let mut hasher = Sha256::new();
    Sha2Digest::update(&mut hasher, raw.as_bytes());
    Ok(hex::encode(hasher.finalize()))
}

/// Explicit versioned tool identity matching `tests/fixtures/identity_v2.json` ("tool").
pub fn tool_identity(name: &str, version: &Value, tag: &Value) -> CoreResult<String> {
    let d = digest(
        &[
            Value::String("version".to_string()),
            Value::String(name.to_string()),
            version.clone(),
            tag.clone(),
        ],
        8,
    )?;
    Ok(format!("version:{d}"))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Location {
    WholeUnit,
    WholeFile,
    TextSpan {
        ranges: Vec<(usize, usize)>,
        #[serde(default)]
        field: Option<String>,
        #[serde(default)]
        page: Option<i64>,
    },
    Box {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        #[serde(default)]
        page: Option<i64>,
    },
    TimeRange {
        t0: f64,
        t1: f64,
    },
    OpaqueLocation {
        #[serde(rename = "plugin_kind")]
        kind: String,
        version: i64,
        payload: Value,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CitationOptions {
    #[serde(default)]
    pub quote: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub meta: Option<Value>,
}

fn extra_ref_tag(label: Option<&str>, meta: Option<&Value>) -> CoreResult<String> {
    if label.is_none() && meta.is_none() {
        return Ok(String::new());
    }
    let meta_json = match meta {
        Some(m) => {
            if !m.is_object() {
                return Err(CoreError::CitationMismatch(
                    "citation meta must be a JSON object".into(),
                ));
            }
            Value::String(canonical_json(m)?)
        }
        None => Value::Null,
    };
    let label_val = match label {
        Some(l) => Value::String(l.to_string()),
        None => Value::Null,
    };
    let tag = digest(&[label_val, meta_json], 4)?;
    Ok(format!("~{tag}"))
}

fn f64_val(v: f64) -> CoreResult<Value> {
    Number::from_f64(v)
        .map(Value::Number)
        .ok_or_else(|| CoreError::CitationMismatch(format!("non-finite coordinate: {v}")))
}

/// Extract Unicode code-point quote slice for a `TextSpan` (matches Python `TextSpan.quote_of`).
pub fn text_span_quote_of(ranges: &[(usize, usize)], text: &str) -> CoreResult<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::with_capacity(ranges.len());
    for &(s, e) in ranges {
        if s >= e || e > chars.len() {
            return Err(CoreError::CitationMismatch(format!(
                "text span [{s}, {e}) out of bounds for length {}",
                chars.len()
            )));
        }
        pieces.push(chars[s..e].iter().collect::<String>());
    }
    Ok(pieces.join(" "))
}

/// Normalized whitespace-collapsing quote search returning Unicode code-point `(start, end)` spans.
pub fn find_normalized_spans(text: &str, quote: &str, case_sensitive: bool) -> Vec<(usize, usize)> {
    let norm = |s: &str| -> Vec<(char, usize)> {
        let mut out = Vec::new();
        let mut prev_ws = true;
        for (idx, ch) in s.chars().enumerate() {
            if ch.is_whitespace() {
                if !prev_ws {
                    out.push((' ', idx));
                    prev_ws = true;
                }
            } else {
                if case_sensitive {
                    out.push((ch, idx));
                } else {
                    for lc in ch.to_lowercase() {
                        out.push((lc, idx));
                    }
                }
                prev_ws = false;
            }
        }
        if matches!(out.last(), Some((' ', _))) {
            out.pop();
        }
        out
    };
    let hay = norm(text);
    let needle: Vec<char> = norm(quote).into_iter().map(|(c, _)| c).collect();
    if needle.is_empty() || needle.len() > hay.len() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for i in 0..=hay.len() - needle.len() {
        if hay[i..i + needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|((hc, _), nc)| hc == nc)
        {
            let start = hay[i].1;
            let end = hay[i + needle.len() - 1].1 + 1;
            hits.push((start, end));
        }
    }
    hits
}

/// Compute canonical citation ref matching `laceleaf.units.citation_model.citation_ref`.
pub fn citation_ref(unit_ref: &str, loc: &Location, opts: &CitationOptions) -> CoreResult<String> {
    let label = opts.label.as_deref();
    let meta = opts.meta.as_ref();
    let quote = opts.quote.as_deref();
    match loc {
        Location::WholeUnit => {
            if label.is_none() && meta.is_none() {
                Ok(format!("unit:{unit_ref}"))
            } else {
                Ok(format!("{unit_ref}#unit{}", extra_ref_tag(label, meta)?))
            }
        }
        Location::WholeFile => Ok(format!("{unit_ref}#file{}", extra_ref_tag(label, meta)?)),
        Location::TextSpan { ranges, field, .. } => {
            if ranges.is_empty() {
                return Err(CoreError::CitationMismatch(
                    "TextSpan requires at least one range".into(),
                ));
            }
            for &(s, e) in ranges {
                if s >= e {
                    return Err(CoreError::CitationMismatch(format!(
                        "TextSpan range [{s}, {e}) must satisfy start < end"
                    )));
                }
            }
            let prefix = match field {
                Some(f) => format!("{f}:"),
                None => String::new(),
            };
            let span_str = ranges
                .iter()
                .map(|(s, e)| format!("{s}-{e}"))
                .collect::<Vec<_>>()
                .join(",");
            Ok(format!(
                "{unit_ref}#{prefix}{span_str}{}",
                extra_ref_tag(label, meta)?
            ))
        }
        Location::Box { x0, y0, x1, y1, .. } => {
            let mut parts = vec![
                Value::String(unit_ref.to_string()),
                Value::Array(vec![
                    f64_val(*x0)?,
                    f64_val(*y0)?,
                    f64_val(*x1)?,
                    f64_val(*y1)?,
                ]),
                match quote {
                    Some(q) => Value::String(q.to_string()),
                    None => Value::Null,
                },
            ];
            if label.is_some() || meta.is_some() {
                parts.push(match label {
                    Some(l) => Value::String(l.to_string()),
                    None => Value::Null,
                });
                parts.push(match meta {
                    Some(m) => Value::String(canonical_json(m)?),
                    None => Value::Null,
                });
            }
            let tag = digest(&parts, 6)?;
            Ok(format!(
                "{unit_ref}#b:{},{},{},{}:{tag}",
                format_py_float(*x0)?,
                format_py_float(*y0)?,
                format_py_float(*x1)?,
                format_py_float(*y1)?,
            ))
        }
        Location::TimeRange { t0, t1 } => {
            let mut parts = vec![
                f64_val(*t0)?,
                f64_val(*t1)?,
                match quote {
                    Some(q) => Value::String(q.to_string()),
                    None => Value::Null,
                },
            ];
            if label.is_some() || meta.is_some() {
                parts.push(match label {
                    Some(l) => Value::String(l.to_string()),
                    None => Value::Null,
                });
                parts.push(match meta {
                    Some(m) => Value::String(canonical_json(m)?),
                    None => Value::Null,
                });
            }
            let tag = digest(&parts, 6)?;
            Ok(format!(
                "{unit_ref}#t:{}-{}:{tag}",
                format_py_float(*t0)?,
                format_py_float(*t1)?,
            ))
        }
        Location::OpaqueLocation {
            kind,
            version,
            payload,
        } => {
            validate_plugin_kind(kind)?;
            if *version < 1 {
                return Err(CoreError::CitationMismatch(format!(
                    "location version must be >= 1, got {version}"
                )));
            }
            if !payload.is_object() {
                return Err(CoreError::CitationMismatch(
                    "OpaqueLocation payload must be a JSON object".into(),
                ));
            }
            let loc_json = canonical_json(payload)?;
            let meta_json = match meta {
                Some(m) => {
                    if !m.is_object() {
                        return Err(CoreError::CitationMismatch(
                            "citation meta must be a JSON object".into(),
                        ));
                    }
                    Value::String(canonical_json(m)?)
                }
                None => Value::Null,
            };
            let tag = digest(
                &[
                    Value::String(unit_ref.to_string()),
                    Value::String(kind.clone()),
                    Value::Number(Number::from(*version)),
                    Value::String(loc_json),
                    match quote {
                        Some(q) => Value::String(q.to_string()),
                        None => Value::Null,
                    },
                    match label {
                        Some(l) => Value::String(l.to_string()),
                        None => Value::Null,
                    },
                    meta_json,
                ],
                6,
            )?;
            Ok(format!("{unit_ref}#k:{kind}:{tag}"))
        }
    }
}

pub fn validate_plugin_kind(kind: &str) -> CoreResult<()> {
    let bytes = kind.as_bytes();
    if bytes.is_empty()
        || !bytes[0].is_ascii_lowercase()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
    {
        return Err(CoreError::CitationMismatch(format!(
            "invalid plugin location kind: {kind:?}"
        )));
    }
    Ok(())
}

/// Parse a location from the fixture/ABI tuple format (`kind`, `args`).
pub fn location_from_fixture_args(kind: &str, args: &[Value]) -> CoreResult<Location> {
    match kind {
        "WholeUnit" => Ok(Location::WholeUnit),
        "WholeFile" => Ok(Location::WholeFile),
        "TextSpan" => {
            if args.len() < 2 {
                return Err(CoreError::InvalidArgument(
                    "TextSpan args require [start, end, optional field, optional page]".into(),
                ));
            }
            let s = args[0]
                .as_u64()
                .ok_or_else(|| CoreError::InvalidArgument("TextSpan start must be uint".into()))?
                as usize;
            let e = args[1]
                .as_u64()
                .ok_or_else(|| CoreError::InvalidArgument("TextSpan end must be uint".into()))?
                as usize;
            let field = args.get(2).and_then(|v| v.as_str()).map(String::from);
            let page = args.get(3).and_then(|v| v.as_i64());
            Ok(Location::TextSpan {
                ranges: vec![(s, e)],
                field,
                page,
            })
        }
        "Box" => {
            if args.len() < 4 {
                return Err(CoreError::InvalidArgument(
                    "Box args require [x0, y0, x1, y1, optional page]".into(),
                ));
            }
            let f = |v: &Value| -> CoreResult<f64> {
                v.as_f64()
                    .ok_or_else(|| CoreError::InvalidArgument("Box coordinate must be number".into()))
            };
            Ok(Location::Box {
                x0: f(&args[0])?,
                y0: f(&args[1])?,
                x1: f(&args[2])?,
                y1: f(&args[3])?,
                page: args.get(4).and_then(|v| v.as_i64()),
            })
        }
        "TimeRange" => {
            if args.len() < 2 {
                return Err(CoreError::InvalidArgument(
                    "TimeRange args require [t0, t1]".into(),
                ));
            }
            let f = |v: &Value| -> CoreResult<f64> {
                v.as_f64()
                    .ok_or_else(|| CoreError::InvalidArgument("TimeRange bound must be number".into()))
            };
            Ok(Location::TimeRange {
                t0: f(&args[0])?,
                t1: f(&args[1])?,
            })
        }
        "OpaqueLocation" => {
            if args.len() != 3 {
                return Err(CoreError::InvalidArgument(
                    "OpaqueLocation args require [kind, version, payload]".into(),
                ));
            }
            let k = args[0]
                .as_str()
                .ok_or_else(|| CoreError::InvalidArgument("OpaqueLocation kind must be str".into()))?;
            let v = args[1]
                .as_i64()
                .ok_or_else(|| CoreError::InvalidArgument("OpaqueLocation version must be int".into()))?;
            Ok(Location::OpaqueLocation {
                kind: k.to_string(),
                version: v,
                payload: args[2].clone(),
            })
        }
        other => Err(CoreError::InvalidArgument(format!(
            "unknown location kind: {other}"
        ))),
    }
}

/// Handle `ll_call` `identity` op for cross-language golden conformance testing.
pub fn handle_identity_op(req: &Value) -> CoreResult<Value> {
    let category = req
        .get("category")
        .and_then(|v| v.as_str())
        .ok_or_else(|| CoreError::InvalidArgument("identity op requires 'category'".into()))?;
    match category {
        "digest" => {
            let parts = req
                .get("parts")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CoreError::InvalidArgument("digest requires 'parts' array".into()))?;
            let size = req.get("size").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            let result = digest(parts, size)?;
            Ok(serde_json::json!({ "result": result }))
        }
        "row_hash" => {
            let row = req
                .get("row")
                .and_then(|v| v.as_object())
                .ok_or_else(|| CoreError::InvalidArgument("row_hash requires 'row' object".into()))?;
            let cols: Vec<String> = req
                .get("columns")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CoreError::InvalidArgument("row_hash requires 'columns' array".into()))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(String::from)
                        .ok_or_else(|| CoreError::InvalidArgument("column name must be string".into()))
                })
                .collect::<CoreResult<_>>()?;
            let result = row_hash(row, &cols)?;
            Ok(serde_json::json!({ "result": result }))
        }
        "citation_ref" => {
            let unit = req
                .get("unit")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CoreError::InvalidArgument("citation_ref requires 'unit'".into()))?;
            let kind = req
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CoreError::InvalidArgument("citation_ref requires 'kind'".into()))?;
            let args = req
                .get("args")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CoreError::InvalidArgument("citation_ref requires 'args' array".into()))?;
            let opts: CitationOptions = match req.get("options") {
                Some(o) => serde_json::from_value(o.clone())?,
                None => CitationOptions::default(),
            };
            let loc = location_from_fixture_args(kind, args)?;
            let quote = match (&loc, req.get("text").and_then(|v| v.as_str())) {
                (Location::TextSpan { ranges, .. }, Some(text)) => {
                    Some(text_span_quote_of(ranges, text)?)
                }
                _ => None,
            };
            let result = citation_ref(unit, &loc, &opts)?;
            Ok(serde_json::json!({ "result": result, "quote": quote }))
        }
        "tool" => {
            let name = req
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| CoreError::InvalidArgument("tool requires 'name'".into()))?;
            let version = req
                .get("version")
                .ok_or_else(|| CoreError::InvalidArgument("tool requires 'version'".into()))?;
            let tag = req.get("tag").cloned().unwrap_or(Value::Null);
            let result = tool_identity(name, version, &tag)?;
            Ok(serde_json::json!({ "result": result }))
        }
        other => Err(CoreError::InvalidArgument(format!(
            "unknown identity category: {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_identity_v2_vectors() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture_path = manifest_dir.join("../../tests/fixtures/identity_v2.json");
        let raw = std::fs::read_to_string(&fixture_path)
            .expect("read tests/fixtures/identity_v2.json");
        let v: Value = serde_json::from_str(&raw).expect("parse fixture json");

        for case in v["digest"].as_array().unwrap() {
            let mut req = case.clone();
            req.as_object_mut()
                .unwrap()
                .insert("category".into(), Value::String("digest".into()));
            let out = handle_identity_op(&req).unwrap();
            assert_eq!(out["result"], case["expected"], "digest case: {case}");
        }

        for case in v["row_hash"].as_array().unwrap() {
            let mut req = case.clone();
            req.as_object_mut()
                .unwrap()
                .insert("category".into(), Value::String("row_hash".into()));
            let out = handle_identity_op(&req).unwrap();
            assert_eq!(out["result"], case["expected"], "row_hash case: {case}");
        }

        for case in v["citation_ref"].as_array().unwrap() {
            let mut req = case.clone();
            req.as_object_mut()
                .unwrap()
                .insert("category".into(), Value::String("citation_ref".into()));
            let out = handle_identity_op(&req).unwrap();
            assert_eq!(out["result"], case["expected"], "citation_ref case: {case}");
            if let Some(exp_q) = case.get("expected_quote") {
                assert_eq!(&out["quote"], exp_q, "quote case: {case}");
            }
        }

        for case in v["tool"].as_array().unwrap() {
            let mut req = case.clone();
            req.as_object_mut()
                .unwrap()
                .insert("category".into(), Value::String("tool".into()));
            let out = handle_identity_op(&req).unwrap();
            assert_eq!(out["result"], case["expected"], "tool case: {case}");
        }
    }
}
