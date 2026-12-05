// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Syntax scanner matching Go's `encoding/json.Valid`. TiDB uses it for
//! `JSON_VALID` and to distinguish overly deep documents from malformed
//! ones when `serde_json` reaches its recursion limit.
//!
//! The scanner checks syntax only: string contents are any bytes from 0x20
//! up (no UTF-8 or surrogate validation), and nesting is capped at
//! `maxNestingDepth` (10000).

/// Go `maxNestingDepth`.
const MAX_NESTING_DEPTH: usize = 10000;

fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn skip_space(mut data: &[u8]) -> &[u8] {
    // Handle short gaps between tokens before checking whole words.
    for _ in 0..4 {
        match data {
            [b, rest @ ..] if is_space(*b) => data = rest,
            _ => return data,
        }
    }
    while let Some((block, rest)) = data.split_first_chunk::<8>() {
        let word = u64::from_le_bytes(*block);
        let low = word & !HIGH;
        // Adding 0x7f to a nonzero 7-bit lane sets its high bit
        // without carrying. Tab and CR differ only in bit 2.
        let different = |bytes: u64, c: u8| (bytes ^ (ONES * u64::from(c))) + !HIGH;
        let stop = (word
            | (different(low, b' ') & different(low, b'\n') & different(low | (ONES * 4), b'\r')))
            & HIGH;
        if stop != 0 {
            return &data[(stop.trailing_zeros() / 8) as usize..];
        }
        data = rest;
    }
    let n = data
        .iter()
        .position(|&b| !is_space(b))
        .unwrap_or(data.len());
    &data[n..]
}

const ONES: u64 = u64::from_le_bytes([1; 8]);
const HIGH: u64 = ONES * 0x80;

#[inline]
fn digits(data: &[u8]) -> Option<&[u8]> {
    let (b, rest) = data.split_first()?;
    b.is_ascii_digit().then(|| skip_digits(rest))
}

#[inline]
fn skip_digits(mut data: &[u8]) -> &[u8] {
    while let Some((block, rest)) = data.split_first_chunk::<8>() {
        let word = u64::from_le_bytes(*block);
        // No carry or borrow can escape a digit lane. The first high
        // bit marks a non-ASCII byte, a byte below '0', or one above '9'.
        let below = word.wrapping_sub(ONES * u64::from(b'0'));
        let above = word.wrapping_add(ONES * u64::from(0x7f - b'9'));
        let stop = (word | below | above) & HIGH;
        if stop != 0 {
            return &data[(stop.trailing_zeros() / 8) as usize..];
        }
        data = rest;
    }
    let n = data
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(data.len());
    &data[n..]
}

#[inline]
fn number_tail(mut data: &[u8]) -> Option<&[u8]> {
    if let Some(rest) = data.strip_prefix(b".") {
        data = digits(rest)?;
    }
    if let [b'e' | b'E', rest @ ..] = data {
        data = match rest {
            [b'+' | b'-', rest @ ..] => digits(rest)?,
            _ => digits(rest)?,
        };
    }
    Some(data)
}

// The opening quote has already been consumed. Go allows all bytes >= 0x20
// except for the two delimiters, even when they don't form valid UTF-8.
#[inline]
fn string(mut data: &[u8]) -> Option<&[u8]> {
    // A short field often ends within the first few bytes.
    if let Some(first) = data.first_chunk::<6>() {
        for (i, &byte) in first.iter().enumerate() {
            match byte {
                b'"' => return Some(&data[i + 1..]),
                0..=0x1f | b'\\' => break,
                _ => {}
            }
        }
    }
    loop {
        if let [b'"', rest @ ..] = data {
            return Some(rest);
        }
        // A borrow can mark extra lanes after a match. Little-endian order
        // makes the lowest marked lane the first delimiter or control byte.
        if data.first() != Some(&b'\\') {
            while let Some((block, rest)) = data.split_first_chunk::<8>() {
                let word = u64::from_le_bytes(*block);
                let eq = |byte: u8| {
                    let x = word ^ (ONES * u64::from(byte));
                    x.wrapping_sub(ONES) & !x
                };
                let control = word.wrapping_sub(ONES * 0x20) & !word;
                let special = (control | eq(b'"') | eq(b'\\')) & HIGH;
                if special != 0 {
                    data = &data[(special.trailing_zeros() / 8) as usize..];
                    break;
                }
                data = rest;
            }
        }
        match data {
            [b'"', rest @ ..] => return Some(rest),
            [b'\\', b'b' | b'f' | b'n' | b'r' | b't' | b'\\' | b'/' | b'"', rest @ ..] => {
                data = rest
            }
            [b'\\', b'u', rest @ ..] => {
                let (hex, rest) = rest.split_first_chunk::<4>()?;
                if !hex.iter().all(u8::is_ascii_hexdigit) {
                    return None;
                }
                data = rest;
            }
            [] | [0..=0x1f | b'\\', ..] => return None,
            [_, rest @ ..] => data = rest,
        }
    }
}

#[inline]
fn object_key(data: &[u8]) -> Option<&[u8]> {
    let rest = string(data.strip_prefix(b"\"")?)?;
    skip_space(rest).strip_prefix(b":")
}

fn document(mut data: &[u8]) -> Option<()> {
    // Keep the innermost delimiter handy between elements. For an open
    // container, the current nesting depth is parents.len() + 1.
    let mut parents = smallvec::SmallVec::<[u8; 16]>::new();
    let mut current = None;
    loop {
        data = skip_space(data);
        data = match data {
            [open @ (b'[' | b'{'), rest @ ..] => {
                if parents.len() == MAX_NESTING_DEPTH - 1 {
                    return None;
                }
                let close = if *open == b'[' { b']' } else { b'}' };
                data = skip_space(rest);
                if data.first() == Some(&close) {
                    &data[1..]
                } else {
                    if let Some(parent) = current.replace(close) {
                        parents.push(parent);
                    }
                    if close == b'}' {
                        data = object_key(data)?;
                    }
                    continue;
                }
            }
            [b'"', rest @ ..] => string(rest)?,
            [b'n', ..] => data.strip_prefix(b"null")?,
            [b't', ..] => data.strip_prefix(b"true")?,
            [b'f', ..] => data.strip_prefix(b"false")?,
            [b'0'..=b'9', b',' | b']' | b'}', ..] => &data[1..],
            [b'0', rest @ ..] | [b'-', b'0', rest @ ..] => number_tail(rest)?,
            [b'1'..=b'9', rest @ ..] | [b'-', b'1'..=b'9', rest @ ..] => {
                number_tail(skip_digits(rest))?
            }
            _ => return None,
        };
        loop {
            data = skip_space(data);
            let Some(close) = current else {
                return data.is_empty().then_some(());
            };
            let (&next, rest) = data.split_first()?;
            data = rest;
            if next == close {
                current = parents.pop();
            } else if next == b',' {
                if close == b'}' {
                    data = object_key(skip_space(data))?;
                }
                break;
            } else {
                return None;
            }
        }
    }
}

/// Go `json.Valid`: whether the input contains exactly one JSON value.
#[must_use]
pub fn valid(data: &[u8]) -> bool {
    document(data).is_some()
}

/// Formats valid JSON like Go's `json.Indent(&dst, src, "", indent)`.
/// Preserve string escapes, number spelling and trailing whitespace.
#[must_use]
pub fn indent(src: &str, indent: &str) -> String {
    let src = &src[src.len() - skip_space(src.as_bytes()).len()..];
    if !matches!(src.as_bytes().first(), Some(b'{' | b'[')) {
        // A scalar needs no additional layout.
        return src.to_owned();
    }
    let mut out = String::with_capacity(src.len() * 2);
    let mut pad = String::new();
    let mut newline = |out: &mut String, depth: usize| match (indent, depth) {
        (_, 0) => out.push('\n'),
        // JSON_PRETTY uses two spaces per level.
        ("  ", 1) => out.push_str("\n  "),
        ("  ", 2) => out.push_str("\n    "),
        _ => {
            let n = depth * indent.len();
            while pad.len() < n {
                pad.push_str(indent);
            }
            out.push('\n');
            out.push_str(&pad[..n]);
        }
    };

    // Copy spans between layout changes. In marshaled TiDB text a key,
    // its colon and a scalar value usually form one unmodified span.
    let bytes = src.as_bytes();
    let (mut start, mut i, mut depth) = (0, 0, 0usize);
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i = bytes.len() - string(&bytes[i + 1..]).map_or(0, <[u8]>::len);
            }
            b'[' | b'{' => {
                i += 1;
                out.push_str(&src[start..i]);
                i = bytes.len() - skip_space(&bytes[i..]).len();
                start = i;
                if matches!(bytes.get(i), Some(b']' | b'}')) {
                    i += 1;
                } else {
                    depth += 1;
                    newline(&mut out, depth);
                }
            }
            b'}' | b']' => {
                out.push_str(&src[start..i]);
                depth = depth.saturating_sub(1);
                newline(&mut out, depth);
                start = i;
                i += 1;
            }
            b',' => {
                i += 1;
                out.push_str(&src[start..i]);
                newline(&mut out, depth);
                i += usize::from(bytes.get(i) == Some(&b' '));
                start = i;
            }
            b':' => {
                i += 1;
                if bytes.get(i) == Some(&b' ') {
                    i += 1;
                } else {
                    out.push_str(&src[start..i]);
                    out.push(' ');
                    start = i;
                }
            }
            // In valid JSON these are true, null and false.
            b't' | b'n' | b'f' => i += 4 + usize::from(bytes[i] == b'f'),
            b'0'..=b'9' => {
                i += 1;
                if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i = bytes.len() - skip_digits(&bytes[i..]).len();
                }
            }
            b if is_space(b) => {
                let rest = skip_space(&bytes[i..]);
                if rest.is_empty() {
                    break; // Go preserves trailing whitespace.
                }
                out.push_str(&src[start..i]);
                i = bytes.len() - rest.len();
                start = i;
            }
            _ => i += 1,
        }
    }
    out.push_str(&src[start..]);
    out
}

#[cfg(test)]
mod tests {
    use super::{indent, valid};

    #[test]
    fn scanner_stops_at_special_bytes_across_block_boundaries() {
        for n in 0..32 {
            let pad = " \t\r\n".repeat(n);
            let digits = "9".repeat(n);
            let prefix = "x".repeat(n);
            let doc = format!(
                r#"{pad}{{"{prefix}": [1{digits}.1e-2{digits}, "{prefix}\"\\\ud800"]}}{pad}"#
            );
            assert!(valid(doc.as_bytes()));
            for s in [
                format!("{pad}\x0b0"),
                format!("1{digits}e+"),
                format!("1{digits}:0"),
                format!("\"{prefix}\x1f\""),
                format!(r#""{prefix}\u12xy""#),
            ] {
                assert!(!valid(s.as_bytes()), "{s:?}");
            }
        }
    }

    #[test]
    fn scanner_accepts_only_json_whitespace_in_each_lane() {
        for i in 0..16 {
            for b in u8::MIN..=u8::MAX {
                let mut text = *b"null                    ";
                text[8 + i] = b;
                assert_eq!(valid(&text), matches!(b, b' ' | b'\t' | b'\n' | b'\r'));
            }
        }
    }

    #[test]
    fn indent_preserves_trailing_whitespace_and_raw_strings() {
        assert_eq!(indent(" \n-0.5e+3\t ", "  "), "-0.5e+3\t ");
        let src = concat!(r#" [{"a\"\\":"日,\uD800"},[],true] "#, "\r\n");
        let expected = concat!(
            "[\n\t{\n\t\t",
            r#""a\"\\": "日,\uD800""#,
            "\n\t},\n\t[],\n\ttrue\n] \r\n"
        );
        assert_eq!(indent(src, "\t"), expected);
    }

    /// Every expected text was produced by Go's own `json.Indent(.., "", "  ")`.
    #[test]
    fn indent_matches_go() {
        assert_eq!(indent("[]", "  "), "[]");
        assert_eq!(indent("{}", "  "), "{}");
        assert_eq!(indent("1", "  "), "1");
        assert_eq!(indent("\"a, b: [c]\"", "  "), "\"a, b: [c]\"");
        assert_eq!(
            indent(r#"{"a": [1, {}], "b\"": []}"#, "  "),
            "{\n  \"a\": [\n    1,\n    {}\n  ],\n  \"b\\\"\": []\n}"
        );
    }

    /// Every case was answered by Go's own `json.Valid` (go1.27), including
    /// the depth cap and the string-content rules TiDB's `JSON_VALID`
    /// inherits.
    #[test]
    fn matches_go_json_valid() {
        for text in [
            "1",
            "-0",
            "0.5e+10",
            "1E-2",
            "\"x\"",
            "true",
            "false",
            "null",
            " [ ] ",
            "{}",
            "{\"a\": [1, {\"b\": null}]}",
            "\"\\u00e9\\n\"",
            "\"\\ud800\"",
            "[[]]",
        ] {
            assert!(valid(text.as_bytes()), "{text}");
        }
        for text in [
            "",
            " ",
            "01",
            "1.",
            ".5",
            "-",
            "1e",
            "+1",
            "tru",
            "nul",
            "[1,]",
            "{\"a\":1,}",
            "{1:2}",
            "[1 2]",
            "\"a",
            "\"\\x\"",
            "\"\\u12\"",
            "1 2",
            "{\"a\"}",
            "[}",
        ] {
            assert!(!valid(text.as_bytes()), "{text}");
        }
        // Raw bytes from 0x20 up, valid UTF-8 or not, may sit in a string.
        assert!(valid(b"\"\xff\xfe\""));
        assert!(!valid(b"\"\x01\""));
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(valid(deep(200).as_bytes()));
        assert!(valid(deep(10000).as_bytes()));
        assert!(!valid(deep(10001).as_bytes()));
    }
}
