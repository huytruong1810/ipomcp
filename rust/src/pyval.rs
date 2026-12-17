//! Python values as the domains use them (states, observations, a model's attributes), with the three texts that Python makes of
//! them: `canonical.stable_value` as JSON (loose or compact), `repr` and `str`.

use std::fmt::Write;
use std::hash::{Hash, Hasher};

use crate::num::float_hex;

#[derive(Clone, Debug)]
pub enum V {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Float(f64),
    /// A tuple or a list.
    Seq(Vec<V>),
    /// A set or frozenset.
    Set(Vec<V>),
    Dict(Vec<(V, V)>),
    /// A dataclass: module, qualified name, fields in declaration order.
    Obj(&'static str, &'static str, Vec<(&'static str, V)>),
}

impl PartialEq for V {
    fn eq(&self, other: &V) -> bool {
        use V::*;
        match (self, other) {
            (None, None) => true,
            (Bool(a), Bool(b)) => a == b,
            (Int(a), Int(b)) => a == b,
            (Str(a), Str(b)) => a == b,
            (Float(a), Float(b)) => a.to_bits() == b.to_bits(),
            (Seq(a), Seq(b)) | (Set(a), Set(b)) => a == b,
            (Dict(a), Dict(b)) => a == b,
            (Obj(m, q, f), Obj(n, r, g)) => m == n && q == r && f == g,
            _ => false,
        }
    }
}
impl Eq for V {}

impl Hash for V {
    fn hash<H: Hasher>(&self, h: &mut H) {
        use V::*;
        std::mem::discriminant(self).hash(h);
        match self {
            None => {}
            Bool(b) => b.hash(h),
            Int(i) => i.hash(h),
            Str(s) => s.hash(h),
            Float(x) => x.to_bits().hash(h),
            Seq(v) | Set(v) => v.hash(h),
            Dict(v) => v.hash(h),
            Obj(m, q, f) => {
                m.hash(h);
                q.hash(h);
                f.hash(h)
            }
        }
    }
}

pub fn s(text: &str) -> V {
    V::Str(text.to_string())
}

/// `json.dumps` of a string (ensure_ascii).
pub fn json_str(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{:04x}", u);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

impl V {
    /// `json.dumps(stable_value(self))` (loose) or with `separators=(",", ":")` (compact).
    pub fn stable(&self, loose: bool) -> String {
        let mut out = String::new();
        self.write_stable(&mut out, loose);
        out
    }

    pub fn write_stable(&self, out: &mut String, loose: bool) {
        let sep = if loose { ", " } else { "," };
        match self {
            V::None => out.push_str("null"),
            V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            V::Int(i) => {
                let _ = write!(out, "{i}");
            }
            V::Str(t) => json_str(out, t),
            V::Float(x) => {
                out.push_str("[\"float\"");
                out.push_str(sep);
                json_str(out, &float_hex(*x + 0.0)); // one zero: -0.0 is written as 0.0
                out.push(']');
            }
            V::Seq(items) => {
                out.push_str("[\"sequence\"");
                out.push_str(sep);
                write_list(out, items.iter().map(|v| v.stable(loose)), sep);
                out.push(']');
            }
            V::Set(items) => {
                out.push_str("[\"set\"");
                out.push_str(sep);
                let mut texts: Vec<(String, String)> = items.iter().map(|v| (v.stable(true), v.stable(loose))).collect();
                texts.sort();
                write_list(out, texts.into_iter().map(|(_, t)| t), sep);
                out.push(']');
            }
            V::Dict(items) => {
                out.push_str("[\"dict\"");
                out.push_str(sep);
                let mut texts: Vec<(String, String)> = items
                    .iter()
                    .map(|(k, v)| {
                        let pair = |l: bool| {
                            let s = if l { ", " } else { "," };
                            format!("[{}{s}{}]", k.stable(l), v.stable(l))
                        };
                        (pair(true), pair(loose))
                    })
                    .collect();
                texts.sort();
                write_list(out, texts.into_iter().map(|(_, t)| t), sep);
                out.push(']');
            }
            V::Obj(module, qual, fields) => {
                out.push('[');
                json_str(out, module);
                out.push_str(sep);
                json_str(out, qual);
                out.push_str(sep);
                let items = fields.iter().map(|(name, v)| {
                    let mut t = String::from("[");
                    json_str(&mut t, name);
                    t.push_str(sep);
                    v.write_stable(&mut t, loose);
                    t.push(']');
                    t
                });
                write_list(out, items, sep);
                out.push(']');
            }
        }
    }

    /// Python's `repr`.
    pub fn repr(&self) -> String {
        match self {
            V::None => "None".into(),
            V::Bool(b) => (if *b { "True" } else { "False" }).into(),
            V::Int(i) => i.to_string(),
            V::Str(t) => py_str_repr(t),
            V::Float(x) => py_float_repr(*x),
            V::Seq(items) => {
                let inner: Vec<String> = items.iter().map(V::repr).collect();
                if items.len() == 1 { format!("({},)", inner[0]) } else { format!("({})", inner.join(", ")) }
            }
            V::Set(_) | V::Dict(_) | V::Obj(..) => unimplemented!("repr of a set, dict or dataclass"),
        }
    }

    /// Python's `str`.
    pub fn py_str(&self) -> String {
        match self {
            V::Str(t) => t.clone(),
            other => other.repr(),
        }
    }

    /// The value as JSON (tuples become lists), as `json.dumps` writes it into a row.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            V::None => J::Null,
            V::Bool(b) => J::Bool(*b),
            V::Int(i) => J::from(*i),
            V::Str(t) => J::String(t.clone()),
            V::Float(x) => J::from(*x),
            V::Seq(items) => J::Array(items.iter().map(V::to_json).collect()),
            _ => unimplemented!("JSON of a set, dict or dataclass"),
        }
    }

    /// `_decoded` of reachable_decisions: JSON lists back to tuples.
    pub fn from_json(value: &serde_json::Value) -> V {
        use serde_json::Value as J;
        match value {
            J::Null => V::None,
            J::Bool(b) => V::Bool(*b),
            J::Number(n) => match n.as_i64() {
                Some(i) => V::Int(i),
                None => V::Float(n.as_f64().unwrap()),
            },
            J::String(t) => V::Str(t.clone()),
            J::Array(items) => V::Seq(items.iter().map(V::from_json).collect()),
            J::Object(_) => panic!("an object where a domain value was expected"),
        }
    }
}

fn write_list(out: &mut String, items: impl Iterator<Item = String>, sep: &str) {
    out.push('[');
    for (k, item) in items.enumerate() {
        if k > 0 {
            out.push_str(sep);
        }
        out.push_str(&item);
    }
    out.push(']');
}

/// `repr` of a str: single quotes unless the text holds a single quote and no double quote.
pub fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c)
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `repr` of a float (shortest text that reads back, as Python writes it).
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits; Python switches to exponent form outside 1e-4 <= |x| < 1e16.
    let e = format!("{x:e}");
    let (mantissa, exponent) = e.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if negative { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let n = digits.len() as i32;
        let point = exponent + 1;
        if point <= 0 {
            format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
        } else if point >= n {
            format!("{sign}{digits}{}.0", "0".repeat((point - n) as usize))
        } else {
            format!("{sign}{}.{}", &digits[..point as usize], &digits[point as usize..])
        }
    } else {
        let m = if digits.len() == 1 { digits.clone() } else { format!("{}.{}", &digits[..1], &digits[1..]) };
        format!("{sign}{m}e{}{:02}", if exponent < 0 { "-" } else { "+" }, exponent.abs())
    }
}
