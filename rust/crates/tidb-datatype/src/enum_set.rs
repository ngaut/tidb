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

use std::collections::HashSet;
use std::error::Error;
use std::fmt;

use smallvec::SmallVec;

use crate::{Collation, CollationCollator, Collator, GoString, GoStringSource};

/// MySQL ENUM's canonical name and one-based numeric index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MysqlEnum {
    name: GoString,
    value: u64,
}

impl MysqlEnum {
    /// Creates the exact source name/value pair.
    pub fn new(name: impl Into<GoString>, value: u64) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }

    /// Returns the canonical element spelling.
    pub fn name(&self) -> &GoString {
        &self.name
    }

    /// Returns the canonical name bytes without UTF-8 normalization.
    pub fn name_bytes(&self) -> &[u8] {
        self.name.as_bytes()
    }

    /// Returns the one-based element index, or zero for the Go error sentinel.
    pub const fn value(&self) -> u64 {
        self.value
    }

    /// Mirrors `Enum.ToNumber`.
    pub fn to_number(&self) -> f64 {
        self.value as f64
    }

    /// Mirrors the explicit deep-copy method at the Go ownership boundary.
    pub fn copy(&self) -> Self {
        Self {
            name: self.name.deep_copy(),
            value: self.value,
        }
    }
}

impl fmt::Display for MysqlEnum {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Rust formatting is necessarily UTF-8. Byte-sensitive source paths
        // use `name_bytes` instead of this diagnostic projection.
        self.name.fmt(formatter)
    }
}

/// Exact source context plus TiDB's typed truncation identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumParseError {
    context: GoString,
}

impl EnumParseError {
    /// TiDB dbterror class owning `ErrTruncated`.
    pub const fn class(&self) -> &'static str {
        "types"
    }

    /// MySQL `WarnDataTruncated`.
    pub const fn mysql_code(&self) -> u16 {
        1265
    }

    /// The exact context passed to `errors.Wrap` by `enum.go`.
    pub fn context(&self) -> &GoString {
        &self.context
    }

    /// Returns the exact context bytes, including invalid UTF-8.
    pub fn context_bytes(&self) -> &[u8] {
        self.context.as_bytes()
    }

    /// Returns the exact wrapped Go error bytes. Rust [`fmt::Display`] can
    /// represent only UTF-8 and is therefore a lossy convenience when the
    /// source context contains invalid bytes.
    pub fn message_bytes(&self) -> Vec<u8> {
        let mut message = self.context.as_bytes().to_vec();
        message.extend_from_slice(b": ");
        message.extend_from_slice((*crate::types_errors::ERR_TRUNCATED).to_string().as_bytes());
        message
    }

    /// Go returns `Enum{}` together with this error.
    pub fn returned_value(&self) -> MysqlEnum {
        MysqlEnum::default()
    }
}

impl fmt::Display for EnumParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.context, *crate::types_errors::ERR_TRUNCATED)
    }
}

impl Error for EnumParseError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&*crate::types_errors::ERR_TRUNCATED)
    }
}

/// Parses an ENUM as a collation-aware name first, then as Go's base-0 u64.
pub fn parse_enum<E, N, C>(
    elements: &[E],
    name: &N,
    collation: C,
) -> Result<MysqlEnum, EnumParseError>
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
    C: Into<Collator> + Copy,
{
    if let Some(value) = find_enum_name(elements, name.as_go_bytes(), collation.into()) {
        return Ok(value);
    }
    if let Some(number) = parse_go_uint64_base_zero(name.as_go_bytes()) {
        return parse_enum_value(elements, number);
    }
    Err(enum_item_error(elements, name))
}

/// Parses an ENUM name and returns the first collation-equal declaration.
pub fn parse_enum_name<E, N, C>(
    elements: &[E],
    name: &N,
    collation: C,
) -> Result<MysqlEnum, EnumParseError>
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
    C: Into<Collator>,
{
    find_enum_name(elements, name.as_go_bytes(), collation.into())
        .ok_or_else(|| enum_item_error(elements, name))
}

#[inline]
fn equal_name(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    // Overlapping prefix and suffix chunks cover the entire short name.
    // For longer names, reject differing ends before comparing the rest.
    fn ends<const N: usize>(left: &[u8], right: &[u8]) -> bool {
        left.first_chunk::<N>() == right.first_chunk::<N>()
            && left.last_chunk::<N>() == right.last_chunk::<N>()
    }
    match left.len() {
        0..=1 => left.first() == right.first(),
        2..=3 => ends::<2>(left, right),
        4..=7 => ends::<4>(left, right),
        8..=16 => ends::<8>(left, right),
        17..=32 => ends::<16>(left, right),
        _ => ends::<8>(left, right) && left == right,
    }
}

#[inline]
fn find_enum_name<E: GoStringSource>(
    elements: &[E],
    name: &[u8],
    collator: Collator,
) -> Option<MysqlEnum> {
    let mut items = elements.iter().enumerate();
    let (index, element) = match collator {
        Collator::DerivedBinary | Collator::New(Collation::Binary | Collation::Utf8Mb40900Bin) => {
            items.find(|(_, e)| equal_name(e.as_go_bytes(), name))
        }
        Collator::New(
            Collation::AsciiBin | Collation::Latin1Bin | Collation::Utf8Bin | Collation::Utf8Mb4Bin,
        ) => {
            let name = crate::collation::trim_trailing_spaces(name);
            items.find(|(_, e)| {
                equal_name(
                    crate::collation::trim_trailing_spaces(e.as_go_bytes()),
                    name,
                )
            })
        }
        Collator::New(co) => items.find(|(_, e)| co.compare(e.as_go_bytes(), name).is_eq()),
    }?;
    Some(MysqlEnum {
        name: element.to_go_string(),
        value: index as u64 + 1,
    })
}

/// Parses an ENUM's one-based numeric index.
pub fn parse_enum_value<E>(elements: &[E], number: u64) -> Result<MysqlEnum, EnumParseError>
where
    E: GoStringSource,
{
    if number == 0 || number > elements.len() as u64 {
        return Err(EnumParseError {
            context: GoString::from(format!(
                "convert to MySQL enum failed: number {number} overflow enum boundary [1, {}]",
                elements.len()
            )),
        });
    }
    Ok(MysqlEnum {
        name: elements[number as usize - 1].to_go_string(),
        value: number,
    })
}

fn enum_item_error<E, N>(elements: &[E], name: &N) -> EnumParseError
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
{
    let mut context = b"convert to MySQL enum failed: item ".to_vec();
    context.extend_from_slice(name.as_go_bytes());
    context.extend_from_slice(b" is not in enum ");
    context.extend_from_slice(&format_elements(elements));
    EnumParseError {
        context: GoString::from(context),
    }
}

/// MySQL SET's canonical declaration-ordered name and bit mask.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MysqlSet {
    name: GoString,
    value: u64,
}

impl MysqlSet {
    /// Creates the exact source name/value pair.
    pub fn new(name: impl Into<GoString>, value: u64) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }

    /// Returns the canonical comma-separated name.
    pub fn name(&self) -> &GoString {
        &self.name
    }

    /// Returns the canonical comma-separated name bytes.
    pub fn name_bytes(&self) -> &[u8] {
        self.name.as_bytes()
    }

    /// Returns the source bit mask.
    pub const fn value(&self) -> u64 {
        self.value
    }

    /// Mirrors `Set.ToNumber`.
    pub fn to_number(&self) -> f64 {
        self.value as f64
    }

    /// Mirrors the explicit deep-copy method at the Go ownership boundary.
    pub fn copy(&self) -> Self {
        Self {
            name: self.name.deep_copy(),
            value: self.value,
        }
    }
}

impl fmt::Display for MysqlSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Rust formatting is necessarily UTF-8. Byte-sensitive source paths
        // use `name_bytes` instead of this diagnostic projection.
        self.name.fmt(formatter)
    }
}

/// Exact SET parse failures returned before Go's native out-of-bounds panic
/// when `ParseSetValue` traverses more than 64 elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetParseError {
    /// One or more comma-separated names did not match an element.
    UnknownItem(GoString),
    /// Bits remained after consuming every declared element.
    InvalidNumber(GoString),
}

impl SetParseError {
    /// Returns the exact Go error bytes, including invalid UTF-8.
    pub fn message_bytes(&self) -> &[u8] {
        match self {
            Self::UnknownItem(message) | Self::InvalidNumber(message) => message.as_bytes(),
        }
    }
}

impl fmt::Display for SetParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownItem(message) | Self::InvalidNumber(message) => message.fmt(formatter),
        }
    }
}

impl Error for SetParseError {}

/// Parses a SET as names first, then as Go's base-0 u64.
pub fn parse_set<E, N, C>(elements: &[E], name: &N, collation: C) -> Result<MysqlSet, SetParseError>
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
    C: Into<Collator> + Copy,
{
    if let Ok(value) = parse_set_name(elements, name, collation) {
        return Ok(value);
    }
    if let Some(number) = parse_go_uint64_base_zero(name.as_go_bytes()) {
        return parse_set_value(elements, number);
    }
    Err(set_item_error(elements, name))
}

/// Parses, deduplicates, and canonicalizes SET names by collation key.
pub fn parse_set_name<E, N, C>(
    elements: &[E],
    name: &N,
    collation: C,
) -> Result<MysqlSet, SetParseError>
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
    C: Into<Collator>,
{
    let bytes = name.as_go_bytes();
    if bytes.is_empty() {
        return Ok(MysqlSet::default());
    }

    let collator = collation.into();
    if memchr::memchr(b',', bytes).is_none() {
        // SET uses key equality, which can differ from Compare for invalid text.
        let key = collator.immutable_key(bytes);
        for (index, element) in elements.iter().enumerate() {
            if collator.immutable_key(element.as_go_bytes()) == key {
                return Ok(MysqlSet {
                    name: element.to_go_string(),
                    value: if index < 64 { 1 << index } else { 0 },
                });
            }
        }
        return Err(set_item_error(elements, name));
    }
    let parts = bytes.split(|byte| *byte == b',');
    let mut keys = parts.map(|part| collator.immutable_key(part));
    // A short list can be deduplicated in place. Bound the linear search
    // and promote longer lists to a hash set.
    let mut small = SmallVec::<[_; 4]>::new();
    for key in keys.by_ref().take(4) {
        if !small.contains(&key) {
            small.push(key);
        }
    }
    let mut marked = None;
    if let Some(next) = keys.next() {
        let mut all = HashSet::with_capacity(elements.len().min(64));
        all.extend(small.drain(..));
        all.insert(next);
        all.extend(keys);
        marked = Some(all);
    }
    let count = marked.as_ref().map_or(small.len(), HashSet::len);
    let mut items = SmallVec::<[&E; 4]>::with_capacity(count);
    let mut value = 0_u64;
    for (index, element) in elements.iter().enumerate() {
        let key = collator.immutable_key(element.as_go_bytes());
        if let Some(marked) = &mut marked {
            if !marked.remove(key.as_ref()) {
                continue;
            }
        } else if let Some(slot) = small.iter().position(|wanted| *wanted == key) {
            small.swap_remove(slot);
        } else {
            continue;
        }
        if index < 64 {
            value |= 1 << index;
        }
        items.push(element);
        if items.len() == count {
            break;
        }
    }
    if items.len() != count {
        return Err(set_item_error(elements, name));
    }
    Ok(MysqlSet {
        name: join_strings(&items, b','),
        value,
    })
}

/// Parses a SET bit mask and returns names in declaration order.
#[inline]
pub fn parse_set_value<E>(elements: &[E], number: u64) -> Result<MysqlSet, SetParseError>
where
    E: GoStringSource,
{
    if number == 0 {
        return Ok(MysqlSet::default());
    }
    // Go indexes a fixed table even for unset bits of a nonzero mask.
    assert!(elements.len() <= 64, "ParseSetValue index out of range");
    let remaining = number & u64::MAX.checked_shl(elements.len() as u32).unwrap_or(0);
    if remaining != 0 {
        let mut message = format!("invalid number {remaining} for Set ").into_bytes();
        message.extend_from_slice(&format_elements(elements));
        return Err(SetParseError::InvalidNumber(GoString::from(message)));
    }
    if number.is_power_of_two() {
        return Ok(MysqlSet {
            name: elements[number.trailing_zeros() as usize].to_go_string(),
            value: number,
        });
    }
    if number.count_ones() == 2 {
        let first = &elements[number.trailing_zeros() as usize];
        let second = &elements[63 - number.leading_zeros() as usize];
        return Ok(MysqlSet {
            name: join_strings(&[first, second], b','),
            value: number,
        });
    }
    let mut bits = number;
    let mut items = SmallVec::<[&E; 8]>::with_capacity(bits.count_ones() as usize);
    while bits != 0 {
        items.push(&elements[bits.trailing_zeros() as usize]);
        bits &= bits - 1;
    }
    Ok(MysqlSet {
        name: join_strings(&items, b','),
        value: number,
    })
}

fn set_item_error<E, N>(elements: &[E], name: &N) -> SetParseError
where
    E: GoStringSource,
    N: GoStringSource + ?Sized,
{
    let mut message = b"item ".to_vec();
    message.extend_from_slice(name.as_go_bytes());
    message.extend_from_slice(b" is not in Set ");
    message.extend_from_slice(&format_elements(elements));
    SetParseError::UnknownItem(GoString::from(message))
}

fn format_elements<E: GoStringSource>(elements: &[E]) -> Vec<u8> {
    let mut output = Vec::new();
    output.push(b'[');
    for (index, element) in elements.iter().enumerate() {
        if index != 0 {
            output.push(b' ');
        }
        output.extend_from_slice(element.as_go_bytes());
    }
    output.push(b']');
    output
}

#[inline]
fn join_strings<E: GoStringSource>(items: &[&E], separator: u8) -> GoString {
    match items {
        [] => return GoString::default(),
        [item] => return item.to_go_string(),
        _ => {}
    }
    let capacity = items
        .iter()
        .map(|item| item.as_go_bytes().len())
        .sum::<usize>()
        .saturating_add(items.len().saturating_sub(1));
    if capacity <= 32 {
        let mut bytes = [0; 32];
        let mut offset = 0;
        for (index, item) in items.iter().enumerate() {
            if index != 0 {
                bytes[offset] = separator;
                offset += 1;
            }
            let text = item.as_go_bytes();
            bytes[offset..offset + text.len()].copy_from_slice(text);
            offset += text.len();
        }
        return bytes[..capacity].to_go_string();
    }
    let mut output = Vec::with_capacity(capacity);
    for (index, item) in items.iter().enumerate() {
        if index != 0 {
            output.push(separator);
        }
        output.extend_from_slice(item.as_go_bytes());
    }
    GoString::from(output)
}

/// Exact unsigned subset of Go 1.25 `strconv.ParseUint(s, 0, 64)`.
fn parse_go_uint64_base_zero(source: &[u8]) -> Option<u64> {
    if source.is_empty() || matches!(source[0], b'+' | b'-') {
        return None;
    }
    let (base, digits) = if source[0] == b'0' {
        if source.len() >= 3 {
            match source[1].to_ascii_lowercase() {
                b'b' => (2_u64, &source[2..]),
                b'o' => (8, &source[2..]),
                b'x' => (16, &source[2..]),
                _ => (8, &source[1..]),
            }
        } else {
            (8, &source[1..])
        }
    } else {
        (10, source)
    };

    let mut number = 0_u64;
    let mut saw_underscore = false;
    for byte in digits.iter().copied() {
        if byte == b'_' {
            saw_underscore = true;
            continue;
        }
        let digit = match byte {
            b'0'..=b'9' => u64::from(byte - b'0'),
            b'a'..=b'z' => u64::from(byte - b'a' + 10),
            b'A'..=b'Z' => u64::from(byte - b'A' + 10),
            _ => return None,
        };
        if digit >= base {
            return None;
        }
        number = number.checked_mul(base)?.checked_add(digit)?;
    }
    if saw_underscore && !go_underscore_ok(source) {
        return None;
    }
    Some(number)
}

fn go_underscore_ok(source: &[u8]) -> bool {
    let bytes = source;
    let mut index = 0;
    let mut previous = b'^';
    let mut hexadecimal = false;
    if bytes.len() >= 2
        && bytes[0] == b'0'
        && matches!(bytes[1].to_ascii_lowercase(), b'b' | b'o' | b'x')
    {
        index = 2;
        previous = b'0';
        hexadecimal = bytes[1].eq_ignore_ascii_case(&b'x');
    }
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_digit()
            || (hexadecimal && matches!(byte.to_ascii_lowercase(), b'a'..=b'f'))
        {
            previous = b'0';
        } else if byte == b'_' {
            if previous != b'0' {
                return false;
            }
            previous = b'_';
        } else {
            if previous == b'_' {
                return false;
            }
            previous = b'!';
        }
        index += 1;
    }
    previous != b'_'
}

#[cfg(test)]
mod tests {
    use super::parse_go_uint64_base_zero;

    #[test]
    fn go_base_zero_unsigned_fallback_is_source_exact() {
        let valid = [
            ("0", 0),
            ("1", 1),
            ("077", 63),
            ("0o77", 63),
            ("0b11", 3),
            ("0xFF", 255),
            ("0x_FF", 255),
            ("1_000", 1000),
            ("18446744073709551615", u64::MAX),
        ];
        for (source, expected) in valid {
            assert_eq!(
                parse_go_uint64_base_zero(source.as_bytes()),
                Some(expected),
                "{source}"
            );
        }
        for source in [
            "",
            "+1",
            "-1",
            "09",
            "0x",
            "_1",
            "1_",
            "1__0",
            "18446744073709551616",
        ] {
            assert_eq!(
                parse_go_uint64_base_zero(source.as_bytes()),
                None,
                "{source}"
            );
        }
    }
}
