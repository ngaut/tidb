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

use crate::{bytes::append_short, CodecError};

const SIGN_MASK: u64 = 1 << 63;
const NEGATIVE_TAG_END: u8 = 8;
const POSITIVE_TAG_START: u8 = u8::MAX - 8;

/// Converts a signed integer to the unsigned value used by TiDB's comparable codec.
pub const fn encode_int_to_cmp_uint(value: i64) -> u64 {
    (value as u64) ^ SIGN_MASK
}

/// Reverses [`encode_int_to_cmp_uint`].
pub const fn decode_cmp_uint_to_int(value: u64) -> i64 {
    (value ^ SIGN_MASK) as i64
}

/// Appends an ascending mem-comparable signed integer.
pub fn encode_int(buffer: &mut Vec<u8>, value: i64) {
    buffer.extend_from_slice(&encode_int_to_cmp_uint(value).to_be_bytes());
}

/// Appends a descending mem-comparable signed integer.
pub fn encode_int_desc(buffer: &mut Vec<u8>, value: i64) {
    buffer.extend_from_slice(&(!encode_int_to_cmp_uint(value)).to_be_bytes());
}

/// Decodes one ascending mem-comparable signed integer.
pub fn decode_int(input: &[u8]) -> Result<(&[u8], i64), CodecError> {
    let (word, remain) = take_u64(input)?;
    Ok((remain, decode_cmp_uint_to_int(word)))
}

/// Decodes one descending mem-comparable signed integer.
pub fn decode_int_desc(input: &[u8]) -> Result<(&[u8], i64), CodecError> {
    let (word, remain) = take_u64(input)?;
    Ok((remain, decode_cmp_uint_to_int(!word)))
}

/// Appends an ascending mem-comparable unsigned integer.
pub fn encode_uint(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_be_bytes());
}

/// Appends a descending mem-comparable unsigned integer.
pub fn encode_uint_desc(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&(!value).to_be_bytes());
}

/// Decodes one ascending mem-comparable unsigned integer.
pub fn decode_uint(input: &[u8]) -> Result<(&[u8], u64), CodecError> {
    let (word, remain) = take_u64(input)?;
    Ok((remain, word))
}

/// Decodes one descending mem-comparable unsigned integer.
pub fn decode_uint_desc(input: &[u8]) -> Result<(&[u8], u64), CodecError> {
    let (word, remain) = take_u64(input)?;
    Ok((remain, !word))
}

/// Appends Go `encoding/binary.PutVarint`'s zig-zag LEB128 representation.
#[inline]
pub fn encode_varint(buffer: &mut Vec<u8>, value: i64) {
    encode_uvarint(buffer, zigzag(value));
}

pub(crate) fn zigzag(value: i64) -> u64 {
    ((value as u64) << 1) ^ ((value >> 63) as u64)
}

/// Decodes Go `encoding/binary.Varint`'s representation.
#[inline]
pub fn decode_varint(input: &[u8]) -> Result<(&[u8], i64), CodecError> {
    let (remain, unsigned) = decode_uvarint(input)?;
    let mut value = (unsigned >> 1) as i64;
    if unsigned & 1 != 0 {
        value = !value;
    }
    Ok((remain, value))
}

/// Appends Go `encoding/binary.PutUvarint`'s LEB128 representation.
#[inline]
pub fn encode_uvarint(buffer: &mut Vec<u8>, value: u64) {
    append_varint::<false>(buffer, value, 0);
}

/// Appends a value-codec datum flag together with the integer payload.
#[inline]
pub(crate) fn append_integer_value(buffer: &mut Vec<u8>, flag: u8, value: u64) {
    append_varint::<true>(buffer, value, flag);
}

#[inline]
fn append_varint<const TAGGED: bool>(buffer: &mut Vec<u8>, value: u64, flag: u8) {
    if value < 1 << 7 {
        return append_leb128::<1, TAGGED>(buffer, value, flag);
    }
    if value < 1 << 14 {
        return append_leb128::<2, TAGGED>(buffer, value, flag);
    }
    append_long_uvarint::<TAGGED>(buffer, value, flag);
}

#[inline(never)]
fn append_long_uvarint<const TAGGED: bool>(buffer: &mut Vec<u8>, value: u64, flag: u8) {
    match (64 - value.leading_zeros()).div_ceil(7) {
        3 => append_leb128::<3, TAGGED>(buffer, value, flag),
        4 => append_leb128::<4, TAGGED>(buffer, value, flag),
        5 => append_leb128::<5, TAGGED>(buffer, value, flag),
        6 => append_leb128::<6, TAGGED>(buffer, value, flag),
        7 => append_leb128::<7, TAGGED>(buffer, value, flag),
        8 => append_leb128::<8, TAGGED>(buffer, value, flag),
        9 => append_leb128::<9, TAGGED>(buffer, value, flag),
        _ => append_leb128::<10, TAGGED>(buffer, value, flag),
    }
}

#[inline]
fn append_leb128<const N: usize, const TAGGED: bool>(
    buffer: &mut Vec<u8>,
    mut value: u64,
    flag: u8,
) {
    // A datum flag and a full-width LEB128 payload fit in eleven bytes.
    let mut frame = [0; 11];
    let offset = usize::from(TAGGED);
    let bytes = &mut frame[..offset + N];
    bytes[0] = flag;
    for byte in &mut bytes[offset..] {
        *byte = value as u8 | 0x80;
        value >>= 7;
    }
    bytes[offset + N - 1] &= 0x7f;
    if TAGGED {
        buffer.extend_from_slice(bytes);
    } else {
        append_short(buffer, bytes);
    }
}

/// Decodes Go `encoding/binary.Uvarint`'s representation.
#[inline]
pub fn decode_uvarint(input: &[u8]) -> Result<(&[u8], u64), CodecError> {
    let (remain, value) = match input {
        [a @ 0..=0x7f, rest @ ..] => (rest, u64::from(*a)),
        [a, b @ 0..=0x7f, rest @ ..] => {
            (rest, u64::from(a & 0x7f) | (u64::from(*b) << 7))
        }
        [a, b, c @ 0..=0x7f, rest @ ..] => (
            rest,
            u64::from(a & 0x7f) | (u64::from(b & 0x7f) << 7) | (u64::from(*c) << 14),
        ),
        _ => return decode_long_uvarint(input),
    };
    Ok((remain, value))
}

#[inline(never)]
fn decode_long_uvarint(input: &[u8]) -> Result<(&[u8], u64), CodecError> {
    let mut value = 0_u64;
    for (index, byte) in input.iter().copied().take(9).enumerate() {
        if byte < 0x80 {
            value |= u64::from(byte) << (7 * index);
            return Ok((&input[index + 1..], value));
        }
        value |= u64::from(byte & 0x7f) << (7 * index);
    }
    // Only one payload bit fits in the tenth byte. A continuation there
    // is incomplete until an eleventh byte arrives, as in Go binary.Uvarint.
    match input.get(9).copied() {
        Some(byte @ 0..=1) => Ok((&input[10..], value | (u64::from(byte) << 63))),
        Some(2..=0x7f) => Err(CodecError::InvalidEncoding("varint larger than 64 bits")),
        Some(_) if input.len() > 10 => {
            Err(CodecError::InvalidEncoding("varint larger than 64 bits"))
        }
        _ => Err(CodecError::InsufficientBytes),
    }
}

/// Appends TiDB's variable-length mem-comparable signed integer.
#[inline(always)]
pub fn encode_comparable_varint(buffer: &mut Vec<u8>, value: i64) {
    if value >= 0 {
        encode_comparable_uvarint(buffer, value as u64);
        return;
    }
    if value >= -255 {
        return append_tagged::<1>(buffer, value as u64, true);
    }
    append_comparable_word(buffer, value as u64, value.unsigned_abs(), true);
}

/// Appends TiDB's variable-length mem-comparable unsigned integer.
#[inline]
pub fn encode_comparable_uvarint(buffer: &mut Vec<u8>, value: u64) {
    if value <= u64::from(POSITIVE_TAG_START - NEGATIVE_TAG_END) {
        append_short(buffer, &[value as u8 + NEGATIVE_TAG_END]);
        return;
    }
    append_comparable_word(buffer, value, value, false);
}

#[inline(always)]
fn append_comparable_word(buffer: &mut Vec<u8>, value: u64, magnitude: u64, negative: bool) {
    // Both integer entry points reach this helper with a nonzero magnitude.
    let leading_bytes = magnitude.leading_zeros() / 8;
    let width = 8 - leading_bytes as u8;
    if buffer.capacity() == 0 {
        let mut frame = [0; 9];
        frame[0] = if negative {
            NEGATIVE_TAG_END - width
        } else {
            POSITIVE_TAG_START + width
        };
        frame[1..].copy_from_slice(&(value << (8 * leading_bytes)).to_be_bytes());
        // Copy a fixed-size block on the first allocation. Only a full-width
        // integer needs a ninth byte. Expose just the tag and payload.
        if width == 8 {
            *buffer = frame.to_vec();
        } else {
            *buffer = frame[..8].to_vec();
            buffer.truncate(1 + usize::from(width));
        }
        return;
    }
    match width {
        1 => append_tagged::<1>(buffer, value, negative),
        2 => append_tagged::<2>(buffer, value, negative),
        3 => append_tagged::<3>(buffer, value, negative),
        4 => append_tagged::<4>(buffer, value, negative),
        5 => append_tagged::<5>(buffer, value, negative),
        6 => append_tagged::<6>(buffer, value, negative),
        7 => append_tagged::<7>(buffer, value, negative),
        _ => append_tagged::<8>(buffer, value, negative),
    }
}

#[inline]
fn append_tagged<const WIDTH: usize>(buffer: &mut Vec<u8>, value: u64, negative: bool) {
    let mut frame = [0; 9];
    frame[1..].copy_from_slice(&value.to_be_bytes());
    let start = 8 - WIDTH;
    frame[start] = if negative {
        NEGATIVE_TAG_END - WIDTH as u8
    } else {
        POSITIVE_TAG_START + WIDTH as u8
    };
    append_short(buffer, &frame[start..]);
}

/// Decodes TiDB's variable-length mem-comparable unsigned integer.
pub fn decode_comparable_uvarint(input: &[u8]) -> Result<(&[u8], u64), CodecError> {
    let (&tag, remain) = input.split_first().ok_or(CodecError::InsufficientBytes)?;
    if tag < NEGATIVE_TAG_END {
        return Err(CodecError::InvalidEncoding(
            "negative tag for unsigned integer",
        ));
    }
    if tag <= POSITIVE_TAG_START {
        return Ok((remain, u64::from(tag - NEGATIVE_TAG_END)));
    }
    let length = usize::from(tag - POSITIVE_TAG_START);
    let bytes = remain.get(..length).ok_or(CodecError::InsufficientBytes)?;
    let value = bytes
        .iter()
        .fold(0_u64, |value, byte| (value << 8) | u64::from(*byte));
    Ok((&remain[length..], value))
}

/// Decodes TiDB's variable-length mem-comparable signed integer.
pub fn decode_comparable_varint(input: &[u8]) -> Result<(&[u8], i64), CodecError> {
    let (&tag, mut remain) = input.split_first().ok_or(CodecError::InsufficientBytes)?;
    if (NEGATIVE_TAG_END..=POSITIVE_TAG_START).contains(&tag) {
        return Ok((input, i64::from(tag) - i64::from(NEGATIVE_TAG_END)));
    }
    let (length, mut value) = if tag < NEGATIVE_TAG_END {
        (usize::from(NEGATIVE_TAG_END - tag), u64::MAX)
    } else {
        (usize::from(tag - POSITIVE_TAG_START), 0)
    };
    let bytes = remain.get(..length).ok_or(CodecError::InsufficientBytes)?;
    for byte in bytes {
        value = (value << 8) | u64::from(*byte);
    }
    remain = &remain[length..];
    if tag > POSITIVE_TAG_START && value > i64::MAX as u64 {
        return Err(CodecError::InvalidEncoding(
            "positive comparable varint overflow",
        ));
    }
    if tag < NEGATIVE_TAG_END && value <= i64::MAX as u64 {
        return Err(CodecError::InvalidEncoding(
            "invalid negative comparable varint",
        ));
    }
    Ok((remain, value as i64))
}

fn take_u64(input: &[u8]) -> Result<(u64, &[u8]), CodecError> {
    let bytes: [u8; 8] = input
        .get(..8)
        .ok_or(CodecError::InsufficientBytes)?
        .try_into()
        .expect("slice length was checked");
    Ok((u64::from_be_bytes(bytes), &input[8..]))
}
