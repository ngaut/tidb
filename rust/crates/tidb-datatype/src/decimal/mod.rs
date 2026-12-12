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

use std::cmp::Ordering;
use std::ops::Deref;
use std::sync::Arc;

use crate::MyDecimal;
use crate::mydecimal::{RoundMode, COEFFICIENT_CAPACITY};
use num_bigint::BigUint;
use num_integer::Integer;
use smallvec::SmallVec;

// Five complete base-1e9 words fit in the value without growing Decimal.
pub(crate) const INLINE_DECIMAL_DIGITS: usize = 45;

// DecimalMul caps digitsFrac at notFixedDec but keeps the whole last word.
const PRODUCT_SCALE: usize = CODEC_MAX_DECIMAL_SCALE as usize + 1;

const PRODUCT_WORD_SCALE: usize = PRODUCT_SCALE.div_ceil(DIGITS_PER_WORD) * DIGITS_PER_WORD;

/// Recover active low digits beyond Go's digitsFrac when unpacking a product.
pub(crate) fn product_tail(integer: usize, fraction: usize, words: &[i32]) -> u8 {
    if !(PRODUCT_SCALE..PRODUCT_WORD_SCALE).contains(&fraction) {
        return 0;
    }
    let last = digits_to_words(integer) + digits_to_words(fraction) - 1;
    let mut tail = PRODUCT_WORD_SCALE - fraction;
    let mut word = words[last];
    while tail > 0 && word % 10 == 0 {
        tail -= 1;
        word /= 10;
    }
    tail as u8
}

/// A fixed-width inline buffer makes cloning a short decimal a fixed-size
/// copy. Align the digits at the units end for word-at-a-time arithmetic.
#[derive(Clone, Debug)]
enum DecimalDigits {
    Inline {
        data: [u8; INLINE_DECIMAL_DIGITS],
        len: u8,
    },
    // Value operations can copy a wide coefficient without allocating again.
    Wide(Arc<[u8]>),
}

/// Number of digits through the last nonzero digit, including leading zeroes.
#[inline]
fn significant_digits(mut digits: &[u8]) -> usize {
    if digits.last().is_some_and(|&digit| digit != b'0') {
        return digits.len();
    }
    while let Some((prefix, word)) = digits.split_last_chunk::<8>() {
        let nonzero = u64::from_le_bytes(*word) ^ u64::from_le_bytes(*b"00000000");
        if nonzero != 0 {
            // The last ASCII digit occupies the most significant byte.
            return digits.len() - nonzero.leading_zeros() as usize / 8;
        }
        digits = prefix;
    }
    digits.iter().rposition(|&digit| digit != b'0').map_or(0, |i| i + 1)
}

// A carry propagates through each trailing nine.
#[inline]
fn last_non_nine(mut digits: &[u8]) -> Option<usize> {
    if digits.last().is_some_and(|&d| d != b'9') {
        return Some(digits.len() - 1);
    }
    while let Some((prefix, group)) = digits.split_last_chunk::<8>() {
        let diff = u64::from_le_bytes(*group) ^ u64::from_le_bytes(*b"99999999");
        if diff != 0 {
            return Some(digits.len() - 1 - diff.leading_zeros() as usize / 8);
        }
        digits = prefix;
    }
    digits.iter().rposition(|&d| d != b'9')
}

impl DecimalDigits {
    #[inline]
    fn zero(len: usize) -> Self {
        if len <= INLINE_DECIMAL_DIGITS {
            Self::Inline {
                data: [b'0'; INLINE_DECIMAL_DIGITS],
                len: len as u8,
            }
        } else {
            Self::Wide(std::iter::repeat_n(b'0', len).collect())
        }
    }

    #[inline]
    fn from_slice(bytes: &[u8]) -> Self {
        if bytes.len() > INLINE_DECIMAL_DIGITS {
            return Self::Wide(bytes.into());
        }
        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        data[INLINE_DECIMAL_DIGITS - bytes.len()..].copy_from_slice(bytes);
        Self::Inline {
            data,
            len: bytes.len() as u8,
        }
    }

    #[inline]
    fn from_padded_buffer(buffer: &[u8; COEFFICIENT_CAPACITY], mut len: usize, scale: u32) -> Self {
        // MyDecimal includes a leading zero for a purely fractional value.
        if scale > 0 && len == scale as usize + 1 && buffer[COEFFICIENT_CAPACITY - len] == b'0' {
            len -= 1;
        }
        if len <= INLINE_DECIMAL_DIGITS {
            Self::Inline {
                data: *buffer.last_chunk().unwrap(),
                len: len as u8,
            }
        } else {
            Self::Wide(buffer[COEFFICIENT_CAPACITY - len..].into())
        }
    }

    /// Copy an unchanged prefix into its final position, optionally followed
    /// by the digit that received a carry. All other positions are zeros.
    #[inline]
    fn padded_prefix(prefix: &[u8], left: usize, carry: Option<u8>, len: usize) -> Self {
        let mut digits = Self::zero(len);
        let out = match &mut digits {
            Self::Inline { data, .. } => &mut data[INLINE_DECIMAL_DIGITS - len..],
            Self::Wide(data) => Arc::make_mut(data),
        };
        out[left..left + prefix.len()].copy_from_slice(prefix);
        if let Some(digit) = carry {
            out[left + prefix.len()] = digit;
        }
        digits
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(self.as_bytes()).expect("decimal coefficients are ASCII digits")
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { data, len } => &data[INLINE_DECIMAL_DIGITS - usize::from(*len)..],
            Self::Wide(data) => data,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Wide(data) => data.len(),
        }
    }

    #[inline]
    fn padded<const N: usize>(&self, width: usize) -> [u8; N] {
        let mut data = [b'0'; N];
        if let Self::Inline { data: src, len } = self {
            let right = N - (width - usize::from(*len));
            if right >= INLINE_DECIMAL_DIGITS {
                data[right - INLINE_DECIMAL_DIGITS..right].copy_from_slice(src);
                return data;
            }
        }
        data[N - width..N - width + self.len()].copy_from_slice(self.as_bytes());
        data
    }

    fn normalize(&mut self, scale: usize) {
        let digits = self.as_bytes();
        let min_len = scale.max(1);
        let mut start = 0;
        while digits.len() > start + min_len && digits[start] == b'0' {
            start += 1;
        }
        let n = min_len.max(digits.len() - start);
        if n == digits.len() {
            return;
        }
        match self {
            Self::Inline { len, .. } if n <= INLINE_DECIMAL_DIGITS => *len = n as u8,
            Self::Wide(data) if start != 0 => {
                *self = Self::from_slice(&data[start..]);
            }
            _ => {
                *self = Self::padded_prefix(self.as_bytes(), n - self.len(), None, n);
            }
        }
    }

    #[inline]
    fn unsigned_coefficient(&self) -> Option<u128> {
        if let Self::Inline { data, len } = self {
            let n = usize::from(*len);
            let end = INLINE_DECIMAL_DIGITS;
            if n <= DIGITS_PER_WORD {
                return Some(
                    crate::mydecimal::parse_decimal_group(&data[end - DIGITS_PER_WORD..]) as u128,
                );
            }
            let low = parse_digit_pair(&data[end - 2 * DIGITS_PER_WORD..]);
            if n <= 2 * DIGITS_PER_WORD {
                return Some(low);
            }
            if n > 38 {
                return self.as_str().parse().ok();
            }
            let high =
                parse_digit_pair(&data[end - 4 * DIGITS_PER_WORD..end - 2 * DIGITS_PER_WORD]);
            let value = high * 1_000_000_000_000_000_000 + low;
            if n > 4 * DIGITS_PER_WORD {
                // Every 38-digit coefficient fits in u128.
                let extra =
                    crate::mydecimal::parse_decimal_group(&data[end - 38..end - 36]) as u128;
                return Some(extra * 10u128.pow(36) + value);
            }
            return Some(value);
        }
        self.as_str().parse().ok()
    }

    /// Pad a coefficient of at most two words to the retained scale.
    #[inline(always)]
    fn padded_pair(q: u64, keep: u32) -> Self {
        const MAX: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        if keep as usize <= INLINE_DECIMAL_DIGITS {
            if keep >= DIGITS_PER_WORD as u32 && q < 1_000_000_000 {
                let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
                codec::write_word_digits(q as u32, data.last_chunk_mut().unwrap());
                DecimalDigits::Inline {
                    data,
                    len: keep as u8,
                }
            } else {
                DecimalDigits::compact(q, keep as u8)
            }
        } else {
            const BASE: u64 = 1_000_000_000;
            let mut buf = [b'0'; MAX];
            codec::write_word_digits((q % BASE) as u32, buf.last_chunk_mut().unwrap());
            if q >= BASE {
                codec::write_word_digits(
                    (q / BASE) as u32,
                    buf[..MAX - DIGITS_PER_WORD].last_chunk_mut().unwrap(),
                );
            }
            DecimalDigits::Wide(buf[MAX - keep as usize..].into())
        }
    }

    #[inline]
    fn compact(value: u64, scale: u8) -> Self {
        const BASE: u64 = 1_000_000_000;
        #[inline]
        fn width(word: u32) -> u8 {
            // For a nonzero base-1e9 word, the bit length times this
            // approximation of log10(2) identifies the only possible
            // decimal boundary. One comparison gives the exact length.
            let k = (((u32::BITS - word.leading_zeros()) * 1233) >> 12) as usize;
            k as u8 + u8::from(word >= CODEC_POWERS10[k] as u32)
        }

        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        let len = if value < 1_000 {
            codec::write_word_digits(value as u32, data.last_chunk_mut().unwrap());
            1 + u8::from(value >= 10) + u8::from(value >= 100)
        } else if value < 10 * BASE {
            // A quotient with one integer digit and one full fractional
            // word is common. Avoid converting a second whole word.
            let first = (value / BASE) as u8;
            let word = (value % BASE) as u32;
            data[INLINE_DECIMAL_DIGITS - DIGITS_PER_WORD - 1] += first;
            codec::write_word_digits(word, data.last_chunk_mut().unwrap());
            if first == 0 { width(word) } else { 10 }
        } else {
            codec::write_word_digits((value % BASE) as u32, data.last_chunk_mut().unwrap());
            let high = value / BASE;
            let end = INLINE_DECIMAL_DIGITS - DIGITS_PER_WORD;
            codec::write_word_digits((high % BASE) as u32, data[..end].last_chunk_mut().unwrap());
            if high < BASE {
                9 + width(high as u32)
            } else {
                // u64::MAX leaves at most 18 above the two full words.
                let hi = (high / BASE) as u8;
                let tens = u8::from(hi >= 10);
                data[end - DIGITS_PER_WORD - 2] += tens;
                data[end - DIGITS_PER_WORD - 1] += hi - 10 * tens;
                19 + tens
            }
        };
        Self::Inline {
            data,
            len: len.max(scale),
        }
    }

    #[inline]
    fn from_unsigned(value: u128) -> Self {
        if let Ok(value) = u64::try_from(value) {
            return Self::compact(value, 0);
        }
        let mut buffer = itoa::Buffer::new();
        Self::from_slice(buffer.format(value).as_bytes())
    }
}

impl From<String> for DecimalDigits {
    fn from(digits: String) -> Self {
        debug_assert!(digits.bytes().all(|digit| digit.is_ascii_digit()));
        if digits.len() > INLINE_DECIMAL_DIGITS {
            Self::Wide(digits.as_bytes().into())
        } else {
            Self::from_slice(digits.as_bytes())
        }
    }
}

impl Deref for DecimalDigits {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl std::fmt::Display for DecimalDigits {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A fixed-point decimal value: `(-1)^negative * digits * 10^-storage_scale`, where
/// `digits` is an unsigned decimal digit string (no separators) at least
/// `storage_scale` characters long (left-padded with `0` so slicing off the
/// fractional part is always valid). Mirrors MySQL `DECIMAL`: the literal's
/// own scale is preserved as written (`3.14` and `3.140` compare equal but
/// render differently — `3.14`/`3.140`), and a numerically zero value always
/// renders and compares without a sign (`-0.00` normalizes to `0.00`).
///
/// Arithmetic is done digit-by-digit on these strings (schoolbook add/
/// subtract/multiply/long-division) rather than via a numeric type, so it is
/// exact for any precision `DECIMAL` supports — no float-style rounding
/// error, and no dependency on how Rust or Go format a binary float. `/`
/// (MySQL's `DECIMAL` division: dividend scale plus a fixed precision
/// increment, then MyDecimal's rounding) is [`Decimal::true_div`] — a
/// different, harder problem than the truncating division `DIV`/`MOD` need
/// (see [`Decimal::div_rem`]).
#[derive(Debug, Clone)]
pub struct Decimal {
    negative: bool,
    /// Width reserved for the integer part, in digits. Go doAdd counts
    /// leading zero words even after coefficient normalization removes them.
    integer_digits: u8,
    digits: DecimalDigits,
    /// Fractional digits visible through `Display`/SQL result formatting.
    /// This is MyDecimal's `resultFrac` equivalent.
    scale: u32,
    /// Fractional digits retained for later decimal arithmetic. Division in
    /// TiDB stores whole base-1e9 words here even when `scale` exposes fewer
    /// digits, so an aggregate can consume precision a scalar result does
    /// not print. A truncated product can store fewer digits than it
    /// displays. Normal literals keep this equal to `scale`.
    storage_scale: u32,
    /// The DECLARED `DECIMAL(M, D)` shape this value was converted into for a
    /// column, or `None` when no column is involved (a literal, an expression
    /// result, an intermediate).
    ///
    /// This is Go's `Datum.length`/`Datum.decimal` pair, which lives beside
    /// the value on the datum rather than inside `MyDecimal`: Go's
    /// `convertToMysqlDecimal` stamps it from the target `FieldType`
    /// (`pkg/types/datum.go`), the row-v2 encoder passes it straight into
    /// `codec.EncodeDecimal` (`pkg/util/rowcodec/encoder.go`), and
    /// `MyDecimal.PrecisionAndFrac` keeps reporting the value's own natural
    /// shape regardless. Our `Datum::Decimal` is a newtype over this value, so
    /// the pair rides here. Value-producing operations reset it to `None`,
    /// exactly as a fresh Go `Datum` starts at length 0.
    ///
    /// Storage bytes must use this shape, not the natural one: `11.99` written
    /// to a `DECIMAL(10, 4)` column is 7 payload bytes under `(10, 4)` and 3
    /// under its natural `(4, 2)`, and TiDB/TiCDC row checksums are computed
    /// over those bytes.
    declared_shape: (i64, i64),
    // Keep the optional shape's flag with the other small fields.
    // This frees one word of padding for digits without growing Decimal.
    has_declared_shape: bool,
    /// Low digits in the last active word beyond Go's digitsFrac. They
    /// participate in arithmetic but are omitted by MyDecimal.ToString.
    word_tail: u8,
}

/// Source `MyDecimal.ToInt`/`ToUint` non-fatal disposition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecimalIntegerWarning {
    /// A non-zero fractional part was discarded.
    Truncated,
    /// The integer magnitude was outside the destination range.
    Overflow,
}

/// Source `MyDecimal.FromString`'s single non-fatal/fatal disposition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecimalParseError {
    /// A valid numeric prefix was accepted and trailing or excess digits lost.
    Truncated,
    /// The fixed MyDecimal integer buffer could not hold the result.
    Overflow,
    /// Integer exponent parsing exceeded its representable range.
    BadNumber,
    /// No decimal digits were present.
    TruncatedWrongValue,
}

impl Decimal {
    /// The single normalization point for ordinary values, whose stored and
    /// displayed scale are identical.
    fn new(negative: bool, digits: impl Into<DecimalDigits>, scale: u32) -> Self {
        Self::new_with_storage(negative, digits, scale, scale)
    }

    /// Normalizes a value whose internal decimal payload may retain more
    /// or fewer fractional digits than its SQL-visible result scale.
    fn new_with_storage(
        negative: bool,
        digits: impl Into<DecimalDigits>,
        scale: u32,
        storage_scale: u32,
    ) -> Self {
        Self::new_with_storage_sign(negative, digits, scale, storage_scale, false)
    }

    fn new_with_storage_preserving_zero_sign(
        negative: bool,
        digits: impl Into<DecimalDigits>,
        scale: u32,
        storage_scale: u32,
    ) -> Self {
        Self::new_with_storage_sign(negative, digits, scale, storage_scale, true)
    }

    fn new_with_storage_sign(
        negative: bool,
        digits: impl Into<DecimalDigits>,
        scale: u32,
        storage_scale: u32,
        preserve_zero_sign: bool,
    ) -> Self {
        let mut digits = digits.into();
        digits.normalize(storage_scale as usize);
        let negative =
            negative && (preserve_zero_sign || digits.as_bytes().iter().any(|&digit| digit != b'0'));
        Self::from_scaled_digits(negative, digits, scale, storage_scale)
    }

    /// The caller has normalized the sign and padded the fractional digits.
    #[inline]
    fn from_scaled_digits(
        negative: bool,
        digits: DecimalDigits,
        scale: u32,
        storage_scale: u32,
    ) -> Self {
        Decimal {
            negative,
            integer_digits: (digits.len() - storage_scale as usize)
                .min(CODEC_WORD_BUF_LEN * DIGITS_PER_WORD) as u8,
            digits,
            scale,
            storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: 0,
        }
    }

    /// Parses a decimal literal's canonical text — an optional `-`/`+` sign
    /// then digits with at most one `.`, which is exactly what this type's own
    /// [`Display`](std::fmt::Display) produces.
    ///
    /// The sign is part of the accepted syntax rather than the caller's job:
    /// this is the parser every canonical round trip goes through (a chunk
    /// cell read back as `MyDecimal` text, a spilled aggregate state, a
    /// binary-protocol cell), and a leading `-` left in the caller's hands
    /// silently produced a value whose unsigned digit string still carried
    /// the `-`. Such a value PRINTED correctly while comparing as positive
    /// and panicking in digit arithmetic. Accepting the sign here is what
    /// removes that possibility from every caller at once.
    pub fn from_literal(text: &str) -> Self {
        let (negative, magnitude) = match text.strip_prefix('-') {
            Some(magnitude) => (true, magnitude),
            None => (false, text.strip_prefix('+').unwrap_or(text)),
        };
        let (int_part, frac_part) = magnitude.split_once('.').unwrap_or((magnitude, ""));
        Self::from_digit_parts(negative, int_part, frac_part)
    }

    #[inline]
    fn from_digit_parts(negative: bool, integer: &str, fraction: &str) -> Self {
        let integer_digits = integer.len().min(CODEC_WORD_BUF_LEN * DIGITS_PER_WORD);
        let integer = integer.trim_start_matches('0');
        let len = integer.len() + fraction.len();
        let scale = fraction.len() as u32;
        let digits = if len <= INLINE_DECIMAL_DIGITS {
            let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
            let (a, b) = data[INLINE_DECIMAL_DIGITS - len..].split_at_mut(integer.len());
            a.copy_from_slice(integer.as_bytes());
            b.copy_from_slice(fraction.as_bytes());
            DecimalDigits::Inline {
                data,
                len: len.max(1) as u8,
            }
        } else if integer.is_empty() {
            DecimalDigits::Wide(fraction.as_bytes().into())
        } else if fraction.is_empty() {
            DecimalDigits::Wide(integer.as_bytes().into())
        } else if len <= COEFFICIENT_CAPACITY {
            let mut buffer = [b'0'; COEFFICIENT_CAPACITY];
            let (whole, frac) = buffer[COEFFICIENT_CAPACITY - len..].split_at_mut(integer.len());
            whole.copy_from_slice(integer.as_bytes());
            frac.copy_from_slice(fraction.as_bytes());
            DecimalDigits::from_padded_buffer(&buffer, len.max(1), scale)
        } else {
            DecimalDigits::Wide(integer.bytes().chain(fraction.bytes()).collect())
        };
        let mut value = Self::from_scaled_digits(negative, digits, scale, scale);
        if negative && integer.is_empty() && value.is_zero() {
            value.negative = false;
        }
        value.integer_digits = integer_digits as u8;
        value
    }

    /// Builds an exact decimal from a signed base-10 coefficient and scale.
    /// This is used when a fixed-scale aggregate is finalized.
    #[inline]
    pub fn from_scaled_i128(value: i128, scale: u32) -> Self {
        if value == 0 && scale != 0 {
            return Self::zero_with_storage(scale, scale);
        }
        let magnitude = value.unsigned_abs();
        if magnitude <= u128::from(u64::MAX) {
            let len = scale as usize;
            let mut digits =
                DecimalDigits::compact(magnitude as u64, len.min(INLINE_DECIMAL_DIGITS) as u8);
            if len > INLINE_DECIMAL_DIGITS {
                digits = DecimalDigits::padded_prefix(
                    digits.as_bytes(),
                    len - INLINE_DECIMAL_DIGITS,
                    None,
                    len,
                );
            }
            return Self::from_scaled_digits(value < 0, digits, scale, scale);
        }
        Decimal::new(
            value < 0,
            DecimalDigits::from_unsigned(value.unsigned_abs()),
            scale,
        )
    }

    /// Go parses a zero-padded temporal literal. Keep its integer width for
    /// subsequent decimal arithmetic, even when the leading digits are zero.
    pub(crate) fn from_temporal(
        whole: u64,
        width: u8,
        micros: u32,
        fsp: u32,
        negative: bool,
    ) -> Self {
        let powers = &CODEC_POWERS10[..=6];
        let scale = powers[fsp as usize];
        // Synthetic CoreTime can hold seven digits. TiDB takes the first
        // fsp digits of the formatted field, including in that case.
        let micros = if micros >= 1_000_000 {
            micros / 10
        } else {
            micros
        };
        let fraction = micros / powers[6 - fsp as usize] as u32;
        let coefficient = i128::from(whole) * i128::from(scale) + i128::from(fraction);
        let mut value =
            Self::from_scaled_i128(if negative { -coefficient } else { coefficient }, fsp);
        value.integer_digits = value.integer_digits.max(width);
        value
    }

    /// Converts the exact chunk-layout [`MyDecimal`] into the value-layer
    /// decimal without losing either its visible `resultFrac` or the hidden
    /// base-1e9 fraction digits retained for later arithmetic.
    #[must_use]
    pub fn from_my_decimal(value: &MyDecimal) -> Self {
        let tail = value.product_tail();
        let mut buffer = [b'0'; COEFFICIENT_CAPACITY];
        let (negative, len, storage_scale, result_scale) = value
            .with_fraction_tail(tail as i8)
            .to_decimal_parts(&mut buffer);
        let digits = DecimalDigits::from_padded_buffer(&buffer, len, storage_scale);
        let mut result = Self::new_with_storage_preserving_zero_sign(
            negative,
            digits,
            result_scale,
            storage_scale,
        );
        result.integer_digits = value.integer_digits();
        result.word_tail = tail;
        result
    }

    /// Converts this value to Go's exact `MyDecimal` storage shape without
    /// discarding fraction digits retained beyond the displayed scale.
    pub fn to_my_decimal(&self) -> Result<MyDecimal, crate::mydecimal::DecimalError> {
        MyDecimal::from_decimal_parts(
            self.negative,
            self.digits.as_bytes(),
            self.storage_scale,
            self.scale,
            0,
        )
        .map(|v| v.with_fraction_tail(-(self.word_tail as i8)))
    }

    /// Compares this datum to a decimal chunk cell after applying the target's
    /// visible scale and MyDecimal storage limit.
    #[inline]
    pub fn compare_chunk_decimal(
        &self,
        cell: &[u8; crate::mydecimal::MYDECIMAL_STRUCT_SIZE],
    ) -> Result<Ordering, &'static str> {
        use crate::mydecimal::{MAX_WORD_BUF_LEN, parse_decimal_group};

        if self.storage_scale == self.scale {
            let digits = self.digits.as_bytes();
            let scale = self.scale as usize;
            let integer_len = digits.len() - scale;
            if integer_len > 0
                && integer_len == usize::from(cell[0])
                && digits[0] != b'0'
                && integer_len.div_ceil(9) + scale.div_ceil(9) <= MAX_WORD_BUF_LEN
                && digits.iter().fold(true, |valid, digit| valid & digit.is_ascii_digit())
            {
                let leading = (integer_len - 1) % 9 + 1;
                let word = parse_decimal_group(&digits[..leading]);
                let order = word.cmp(&MyDecimal::packed_first_word(cell));
                let negative = cell[3] == 1;
                if self.negative != negative || order != Ordering::Equal {
                    MyDecimal::validate_packed(cell)?;
                    return Ok(if self.negative != negative {
                        negative.cmp(&self.negative)
                    } else if negative {
                        order.reverse()
                    } else {
                        order
                    });
                }
            }
            if let Ok(target) = self.to_my_decimal() {
                return Ok(target.compare(&MyDecimal::from_raw_bytes(*cell)?));
            }
        }
        let target = MyDecimal::from_string(self.to_string().as_bytes()).0;
        Ok(target.compare(&MyDecimal::from_raw_bytes(*cell)?))
    }

    /// Converts this value to the `MyDecimal` shape used by Go chunk datums.
    /// Go's datum-to-chunk path always has at least one integer digit, even
    /// for values below one, while hidden fraction words remain intact.
    pub fn to_chunk_my_decimal(&self) -> Result<MyDecimal, crate::mydecimal::DecimalError> {
        MyDecimal::from_decimal_parts(
            self.negative,
            self.digits.as_bytes(),
            self.storage_scale,
            self.scale,
            1,
        )
        .map(|v| v.with_fraction_tail(-(self.word_tail as i8)))
    }

    /// Converts this value to the fixed `MyDecimal` cell used by Go's chunk
    /// datums, retaining Go's prefix/truncation result when the value exceeds
    /// the nine-word storage buffer.
    ///
    /// Go's `Datum` already owns a `MyDecimal`; `chunk.AppendDatum` and
    /// `MutRow.SetDatum` copy that value and do not introduce a new overflow
    /// panic. Rust's value-layer [`Decimal`] can temporarily carry more digits
    /// than that fixed buffer, so an exact conversion error must be resolved
    /// at this boundary by applying `MyDecimal.FromString`'s ordinary
    /// truncation rules rather than aborting the statement.
    #[must_use]
    pub fn to_chunk_my_decimal_lossy(&self) -> MyDecimal {
        if let Ok(value) = self.to_chunk_my_decimal() {
            return value;
        }

        let mut text = self.digits.as_str().to_owned();
        let storage_scale = self.storage_scale as usize;
        debug_assert!(storage_scale <= text.len());
        if storage_scale > 0 {
            // `from_decimal_parts(..., minimum_integer_digits = 1)` gives
            // values below one a leading zero in Go's chunk cell. Preserve
            // that source shape before asking `MyDecimal.FromString` to
            // apply its fixed-word truncation.
            if storage_scale == text.len() {
                text.insert(0, '0');
            }
            let split = text.len() - storage_scale;
            text.insert(split, '.');
        }
        if self.negative {
            text.insert(0, '-');
        }
        let mut value = MyDecimal::from_string(text.as_bytes()).0;
        // Go's `ToString` renders the clamped cell's `digitsFrac`, while a
        // Rust chunk read-back (`Decimal::from_my_decimal`) renders
        // `resultFrac`. Pin `resultFrac` to the kept fraction — never above
        // this value's own visible scale — so the datum text a client sees
        // matches Go's `ToString` of the same clamped cell. The exact path
        // above already carries this convention (`resultFrac = scale`).
        let kept = value.digits_frac().max(0) as u32;
        value.set_result_frac(self.scale.min(kept) as i8);
        value
    }

    /// Parses the signed decimal strings accepted by datatype conversion.
    pub fn from_signed_literal(text: &str) -> Self {
        Self::parse_mysql(text).0
    }

    /// Source `MyDecimal.FromString`, including the fixed word buffer,
    /// exponent parsing, prefix acceptance, and exact error disposition.
    #[inline]
    pub fn parse_mysql(text: &str) -> (Self, Option<DecimalParseError>) {
        let bytes = crate::numeric_helper::trim_numeric_start::<true>(text.as_bytes());
        if bytes.len() <= Self::SHORT_NUMBER_BYTES {
            // Keep exponents and malformed mantissas on the full parser.
            if bytes
                .last()
                .is_some_and(|b| b.is_ascii_digit() || *b == b'.')
            {
                if let Some(value) = Self::short_number(bytes) {
                    return (value, None);
                }
            } else if let Some(end) = bytes
                .iter()
                .position(|b| !matches!(b, b'0'..=b'9' | b'.' | b'+' | b'-' | b'e' | b'E'))
            {
                if let Some(value) = Self::short_number(&bytes[..end]) {
                    let err = (!crate::numeric_helper::trim_numeric_start::<false>(&bytes[end..])
                        .is_empty())
                    .then_some(DecimalParseError::Truncated);
                    return (value, err);
                }
            }
        }
        Self::parse_mysql_with_word_limit(&text[text.len() - bytes.len()..], CODEC_WORD_BUF_LEN)
    }

    // Keep both partial words well inside the MyDecimal word limit.
    const SHORT_NUMBER_BYTES: usize = 24;

    /// Build a short mantissa directly in its right-aligned buffer. Only
    /// integer zeros can be elided. All fractional places affect precision.
    #[inline]
    fn short_number(bytes: &[u8]) -> Option<Self> {
        let (negative, bytes) = match bytes {
            [b'-', rest @ ..] => (true, rest),
            [b'+', rest @ ..] => (false, rest),
            _ => (false, bytes),
        };
        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        let mut scale = None;
        let mut len = 0;
        let mut significant = 0;
        for &b in bytes.iter().rev() {
            if b.is_ascii_digit() {
                len += 1;
                data[INLINE_DECIMAL_DIGITS - len] = b;
                if b != b'0' {
                    significant = len;
                }
            } else if b == b'.' && scale.is_none() {
                scale = Some(len);
            } else {
                return None;
            }
        }
        if len == 0 {
            return None;
        }
        let scale = scale.unwrap_or(0);
        let digits = DecimalDigits::Inline {
            data,
            len: significant.max(scale).max(1) as u8,
        };
        let mut v = Self::from_scaled_digits(
            negative && significant != 0,
            digits,
            scale as u32,
            scale as u32,
        );
        v.integer_digits = (len - scale) as u8;
        Some(v)
    }

    pub(crate) fn parse_mysql_with_word_limit(
        text: &str,
        word_limit: usize,
    ) -> (Self, Option<DecimalParseError>) {
        let bytes = crate::numeric_helper::trim_numeric_start::<true>(text.as_bytes());
        let input = &text[text.len() - bytes.len()..];
        if input.is_empty() {
            return (
                Self::from_int(0),
                Some(DecimalParseError::TruncatedWrongValue),
            );
        }
        let bytes = input.as_bytes();
        let (negative, start) = match bytes[0] {
            b'-' => (true, 1),
            b'+' => (false, 1),
            _ => (false, 0),
        };
        let cursor = start + crate::mydecimal::digit_prefix(&bytes[start..]);
        let integer_end = cursor;
        let mut end = cursor;
        if cursor < bytes.len() && bytes[cursor] == b'.' {
            end += 1;
            end += crate::mydecimal::digit_prefix(&bytes[end..]);
        }
        let integer_digits = integer_end - start;
        let fraction_start = if integer_end < end {
            integer_end + 1
        } else {
            end
        };
        let fraction_digits = end - fraction_start;
        if integer_digits + fraction_digits == 0 {
            return (
                Self::from_int(0),
                Some(DecimalParseError::TruncatedWrongValue),
            );
        }

        let words_int = digits_to_words(integer_digits);
        let words_frac = digits_to_words(fraction_digits);
        let mut disposition = None;
        let (kept_integer_digits, kept_fraction_digits) = if words_int + words_frac <= word_limit {
            (integer_digits, fraction_digits)
        } else if words_int > word_limit {
            disposition = Some(DecimalParseError::Overflow);
            (word_limit * DIGITS_PER_WORD, 0)
        } else {
            disposition = Some(DecimalParseError::Truncated);
            (integer_digits, (word_limit - words_int) * DIGITS_PER_WORD)
        };

        let int_begin = integer_end.saturating_sub(kept_integer_digits);
        let integer = &input[int_begin..integer_end];
        let fraction_end = (fraction_start + kept_fraction_digits).min(end);
        let fraction = &input[fraction_start..fraction_end];
        let mut value = if end <= Self::SHORT_NUMBER_BYTES && disposition.is_none() {
            // The prefix scan already validated the optional sign and point.
            Self::short_number(&bytes[..end]).unwrap()
        } else {
            Self::from_digit_parts(negative, integer, fraction)
        };

        if end < input.len() && matches!(bytes[end], b'e' | b'E') {
            let (exponent, exponent_error) = crate::mydecimal::str_to_int(&bytes[end + 1..]);
            let mut negative = negative;
            match exponent_error {
                Some(crate::DecimalError::BadNumber) => {
                    // Go clears the coefficient and sign before checking the
                    // clamped exponent against the shift limits.
                    value = Self::from_int(0);
                    negative = false;
                    disposition = Some(DecimalParseError::BadNumber);
                }
                Some(crate::DecimalError::Truncated) => {
                    disposition = Some(DecimalParseError::Truncated);
                }
                _ => {}
            }
            if exponent > i64::from(i32::MAX) / 2 {
                let max = Self::max_or_min(negative, (word_limit * DIGITS_PER_WORD) as u32, 0);
                return (max, Some(DecimalParseError::Overflow));
            }
            if disposition == Some(DecimalParseError::Overflow) {
                return (value, disposition);
            }
            if exponent < i64::from(i32::MIN) / 2 {
                return (Self::from_int(0), Some(DecimalParseError::Truncated));
            }
            if exponent == 0 {
                return (value, disposition);
            }
            // When the coefficient needs no trimming or padding, shifting
            // the point only changes the scale. An inline coefficient fits
            // the full word buffer even with two partial words.
            if word_limit == CODEC_WORD_BUF_LEN {
                if let DecimalDigits::Inline { data, len } = &value.digits {
                    let scale = i64::from(value.storage_scale) - exponent;
                    if (0..=i64::from(*len)).contains(&scale)
                        && data[INLINE_DECIMAL_DIGITS - usize::from(*len)] != b'0'
                        && data[INLINE_DECIMAL_DIGITS - 1] != b'0'
                    {
                        value.integer_digits = *len - scale as u8;
                        value.scale = scale as u32;
                        value.storage_scale = value.scale;
                        return (value, disposition);
                    }
                }
            }
            let (shifted, shift_warning) =
                value.shift_mysql_with_word_limit(exponent as i32, word_limit, true);
            value = shifted;
            if let Some(warning) = shift_warning {
                disposition = Some(match warning {
                    DecimalCodecWarning::Truncated => DecimalParseError::Truncated,
                    DecimalCodecWarning::Overflow => DecimalParseError::Overflow,
                });
            }
        } else if !crate::numeric_helper::trim_numeric_start::<false>(&bytes[end..]).is_empty() {
            disposition = Some(DecimalParseError::Truncated);
        }
        (value, disposition)
    }

    /// Promotes an integer to a decimal of scale 0, for mixed `int op decimal`
    /// arithmetic/comparison (MySQL's implicit promotion rule).
    #[inline]
    pub fn from_int(i: i64) -> Self {
        // Every i64 magnitude fits in 19 digits and compact already normalizes it.
        Self::from_scaled_digits(i < 0, DecimalDigits::compact(i.unsigned_abs(), 0), 0, 0)
    }

    /// Promotes an unsigned integer to a decimal of scale 0. This must not
    /// pass through `i64`: values above `i64::MAX` are ordinary MySQL
    /// `UNSIGNED` values and retain their full magnitude in decimal
    /// arithmetic and comparison.
    #[inline]
    pub fn from_uint(i: u64) -> Self {
        Self::from_scaled_digits(false, DecimalDigits::compact(i, 0), 0, 0)
    }

    /// Source `MyDecimal.FromFloat64`.
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let rendered = crate::go_strconv::format_float(value, b'g', -1, 64);
        Some(Self::from_signed_literal(&rendered))
    }

    /// Source `MyDecimal.FromParquetArray`: decode a signed big-endian
    /// two's-complement Parquet DECIMAL payload and apply its logical scale.
    /// As in Go, negative input is converted to magnitude in place.
    pub fn from_parquet_array(bytes: &mut [u8], scale: i32) -> (Self, Option<DecimalCodecWarning>) {
        if bytes.is_empty() {
            return (Self::from_int(0), None);
        }
        let negative = bytes[0] & 0x80 != 0;
        if negative {
            for byte in bytes.iter_mut() {
                *byte = !*byte;
            }
            for byte in bytes.iter_mut().rev() {
                *byte = byte.wrapping_add(1);
                if *byte != 0 {
                    break;
                }
            }
        }

        // Fixed-width Parquet arrays can have many leading zero bytes.
        let mut bytes = &*bytes;
        while let Some((head, rest)) = bytes.split_first_chunk::<8>() {
            if *head != [0; 8] {
                break;
            }
            bytes = rest;
        }

        // Read short coefficients directly. Even at the largest inline
        // scale their integer and fractional parts fit the nine-word limit.
        if bytes.len() <= 16 && scale <= INLINE_DECIMAL_DIGITS as i32 {
            let frac = scale.max(0) as u8;
            let digits = if bytes.len() <= 8 {
                let value = bytes.iter().fold(0u64, |v, &b| (v << 8) | u64::from(b));
                if value == 0 {
                    return if frac == 0 {
                        (Self::from_int(0), None)
                    } else {
                        (Self::zero_with_storage(frac.into(), frac.into()), None)
                    };
                }
                DecimalDigits::compact(value, frac)
            } else {
                let mut buf = [0; 16];
                buf[16 - bytes.len()..].copy_from_slice(bytes);
                let mut digits = DecimalDigits::from_unsigned(u128::from_be_bytes(buf));
                if let DecimalDigits::Inline { len, .. } = &mut digits {
                    *len = (*len).max(frac);
                }
                digits
            };
            if scale < 0 {
                let integer = Self::from_scaled_digits(negative, digits, 0, 0);
                return integer.shift_mysql(scale.saturating_neg());
            }
            let scale = scale as u32;
            return (Self::from_scaled_digits(negative, digits, scale, scale), None);
        }

        // Accumulate the big-endian magnitude in base 10^9. Three bytes
        // per step keep the carry below one decimal word.
        const BASE: u64 = 1_000_000_000;
        let mut words = [0u32; CODEC_WORD_BUF_LEN];
        let mut used = 1;
        for chunk in bytes.chunks(3) {
            let mut carry = chunk.iter().fold(0u64, |v, &b| (v << 8) | u64::from(b));
            for word in &mut words[..used] {
                let v = (u64::from(*word) << (chunk.len() * 8)) + carry;
                *word = (v % BASE) as u32;
                carry = v / BASE;
            }
            if carry != 0 {
                if used == words.len() {
                    return (Self::from_int(0), Some(DecimalCodecWarning::Overflow));
                }
                words[used] = carry as u32;
                used += 1;
            }
        }

        const CAPACITY: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        let mut data = [b'0'; CAPACITY];
        for (out, &word) in data.rchunks_exact_mut(DIGITS_PER_WORD).zip(&words[..used]) {
            codec::write_word_digits(word, out.try_into().unwrap());
        }
        let len = (used - 1) * DIGITS_PER_WORD + words[used - 1].max(1).ilog10() as usize + 1;
        // Shifting a scaled integer and restoring its trailing zeroes
        // leaves its coefficient unchanged when both parts fit.
        let frac = scale.max(0) as usize;
        let available = CAPACITY - digits_to_words(len.saturating_sub(frac)) * DIGITS_PER_WORD;
        if scale >= 0 && frac <= available {
            let digits = DecimalDigits::from_slice(&data[CAPACITY - len.max(frac)..]);
            let scale = scale as u32;
            return (Self::from_scaled_digits(negative, digits, scale, scale), None);
        }
        let digits = DecimalDigits::from_slice(&data[CAPACITY - len..]);
        let integer = Self::from_scaled_digits(negative, digits, 0, 0);
        let (shifted, warning) = integer.shift_mysql(scale.saturating_neg());
        if warning.is_some() || scale < 0 {
            return (shifted, warning);
        }
        // Shift can discard trailing zeros without a warning. Restoring
        // them still requires a fractional word in Go's bounded Round.
        (
            shifted.truncate_to_scale(available as i32),
            Some(DecimalCodecWarning::Truncated),
        )
    }

    /// Source `NewMaxOrMinDec`/`maxDecimal`.
    pub fn max_or_min(negative: bool, precision: u32, frac: u32) -> Self {
        if precision == 0 {
            return Self::from_int(0);
        }
        let len = precision.max(frac) as usize;
        if precision as usize == len && len <= CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
            let digits =
                DecimalDigits::from_slice(&[b'9'; CODEC_WORD_BUF_LEN * DIGITS_PER_WORD][..len]);
            return Self::from_scaled_digits(negative, digits, frac, frac);
        }
        let mut digits = DecimalDigits::zero(len);
        match &mut digits {
            DecimalDigits::Inline { data, .. } => {
                data[INLINE_DECIMAL_DIGITS - precision as usize..].fill(b'9')
            }
            DecimalDigits::Wide(data) => Arc::make_mut(data)[len - precision as usize..].fill(b'9'),
        }
        Self::from_scaled_digits(negative, digits, frac, frac)
    }

    /// Returns the number of fractional decimal digits preserved by this
    /// value's representation.
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// Returns whether the stored numeric value is negative.
    ///
    /// This is a semantic storage/protocol accessor, not a leak of Go's
    /// base-1e9 `MyDecimal` word layout. Zero is normalized to non-negative.
    pub const fn is_negative(&self) -> bool {
        self.negative
    }

    /// Returns the lossless unsigned coefficient digits retained for exact
    /// arithmetic and storage codecs.
    ///
    /// The decimal value is `coefficient * 10^-storage_scale`; callers must
    /// use [`Decimal::storage_scale`] rather than the SQL-visible [`Self::scale`]
    /// because division can retain hidden precision for a later aggregate.
    pub fn coefficient_digits(&self) -> &str {
        &self.digits
    }

    /// Returns the signed coefficient and retained fractional scale when the
    /// coefficient fits in an i128.
    /// The coefficient of a value whose visible scale IS its storage scale,
    /// for seeding a fixed-scale accumulator.
    ///
    /// [`Self::coefficient_i128`] reports `storage_scale`, which a division
    /// result can carry more of than `scale` prints. Rebuilding from the
    /// coefficient alone (`from_scaled_i128`) would then publish those hidden
    /// digits, so a value whose two scales differ keeps the exact path.
    #[must_use]
    pub fn fold_coefficient_i128(&self) -> Option<(i128, u32)> {
        if self.scale != self.storage_scale {
            return None;
        }
        self.coefficient_i128()
    }

    pub fn coefficient_i128(&self) -> Option<(i128, u32)> {
        let magnitude = i128::try_from(self.digits.unsigned_coefficient()?).ok()?;
        let value = if self.negative {
            magnitude.checked_neg()?
        } else {
            magnitude
        };
        Some((value, self.storage_scale))
    }

    #[cfg(test)]
    pub(crate) fn coefficient_is_inline(&self) -> bool {
        matches!(self.digits, DecimalDigits::Inline { .. })
    }

    /// Builds a value straight from coefficient parts for differential tests
    /// of [`Ord::cmp`]: the tests need shapes the parser cannot produce
    /// directly (hidden division precision, excess leading zeros).
    #[cfg(test)]
    pub(crate) fn from_test_parts(
        negative: bool,
        digits: &str,
        scale: u32,
        storage_scale: u32,
    ) -> Self {
        Self::new_with_storage(negative, digits.to_string(), scale, storage_scale)
    }

    /// Go's in-place `MyDecimal.FromUint(0)` keeps sign and resultFrac.
    /// Decimal result production uses it to clamp an unsigned negative value.
    pub(crate) fn unsigned_production_zero(&self) -> Self {
        Self::new_with_storage_preserving_zero_sign(true, "0".to_owned(), self.scale, self.scale)
    }

    /// Returns the scale of the lossless stored coefficient.
    ///
    /// This can exceed [`Self::scale`], which is the rounded SQL presentation
    /// scale. Storage and protocol codecs need this value to avoid discarding
    /// arithmetic precision.
    pub const fn storage_scale(&self) -> u32 {
        self.storage_scale
    }

    /// Stamps the declared `DECIMAL(M, D)` column shape onto this value.
    ///
    /// Source: Go `Datum.convertToMysqlDecimal`'s
    /// `ret.SetLength(target.GetFlen()); ret.SetFrac(target.GetDecimal())`.
    #[must_use]
    pub fn with_declared_shape(mut self, flen: i64, decimal: i64) -> Self {
        self.declared_shape = (flen, decimal);
        self.has_declared_shape = true;
        self
    }

    /// The declared column shape, or `None` for a value no column produced.
    pub const fn declared_shape(&self) -> Option<(i64, i64)> {
        if self.has_declared_shape {
            Some(self.declared_shape)
        } else {
            None
        }
    }

    /// The `(precision, frac)` pair storage codecs must encode under.
    ///
    /// `(0, 0)` means "no declared shape", which is precisely what Go's
    /// `EncodeDecimal` reads as `precision == 0` and answers with
    /// `PrecisionAndFrac`; an unstamped Go `Datum` reports `Length() == 0` the
    /// same way. Callers pass this pair through unchanged so the fallback stays
    /// in the one place Go put it.
    pub const fn storage_shape(&self) -> (i64, i64) {
        self.declared_shape
    }

    /// Source `MyDecimal.PrecisionAndFrac`.
    ///
    /// This is the value's OWN shape and never the column's; a payload written
    /// at `DECIMAL(10, 4)` still reports `(4, 2)` for `11.99`, matching Go.
    /// Storage codecs want [`Decimal::storage_shape`] instead.
    pub fn precision_and_frac(&self) -> (i32, i32) {
        // Normalization removes excess leading integer zeroes, retaining one
        // digit for scale-zero zero and all stored fractional places.
        let tail = i32::from(self.word_tail);
        (
            (self.digits.len() as i32 - tail).max(1),
            self.storage_scale as i32 - tail,
        )
    }

    /// Source `MyDecimal.ToHashKey`: numerically equal decimals with different
    /// written scales produce the same key.
    pub fn to_hash_key(&self) -> Result<(Vec<u8>, Option<DecimalCodecWarning>), DecimalCodecError> {
        let (precision, significant_fraction) = self.hash_shape();
        let size = codec::checked_bin_size(precision, significant_fraction)?;
        let mut key = Vec::with_capacity(size + 1);
        let warning = self.append_bin(precision, significant_fraction, size, &mut key)?;
        key.push(significant_fraction as u8);
        Ok((
            key,
            if warning == Some(DecimalCodecWarning::Truncated) {
                None
            } else {
                warning
            },
        ))
    }

    /// Source `MyDecimal.HashKeySize`.
    pub fn hash_key_size(&self) -> Result<usize, DecimalCodecError> {
        let (precision, significant_fraction) = self.hash_shape();
        decimal_bin_size(precision, significant_fraction).map(|size| size + 1)
    }

    fn hash_shape(&self) -> (i32, i32) {
        let (precision, scale) = self.precision_and_frac();
        let digits = self.digits.as_bytes();
        if scale == 0 {
            return (precision, scale);
        }
        let fraction = &digits[digits.len() - self.storage_scale as usize..];
        let significant_fraction = significant_digits(fraction) as i32;
        ((precision - scale + significant_fraction).max(1), significant_fraction)
    }

    /// Returns whether this value is numerically zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        let digits = self.digits.as_bytes();
        let Some((&first, rest)) = digits.split_first() else {
            return true;
        };
        if first != b'0' || rest.last().is_some_and(|&digit| digit != b'0') {
            return false;
        }
        if rest.len() < 8 {
            return rest.iter().all(|&digit| digit == b'0');
        }
        const ZEROES: [u8; 32] = [b'0'; 32];
        let (blocks, tail) = rest.as_chunks::<32>();
        blocks.iter().all(|block| block == &ZEROES) && tail == &ZEROES[..tail.len()]
    }

    /// Go `DecimalNeg` copies the operand and preserves the sign of zero.
    #[inline]
    pub fn negate(&self) -> Self {
        self.copy_with_sign(self.negative ^ !self.is_zero())
    }

    /// Applies `DecimalNeg` to an owned operand without copying its coefficient.
    #[inline]
    pub fn negate_in_place(&mut self) {
        if !self.is_zero() {
            self.negative = !self.negative;
        }
        self.declared_shape = (0, 0);
        self.has_declared_shape = false;
    }

    /// Returns the non-negative magnitude of this value.
    #[inline]
    pub fn abs(&self) -> Self {
        self.copy_with_sign(false)
    }

    #[inline]
    fn copy_with_sign(&self, negative: bool) -> Self {
        Self {
            negative,
            integer_digits: self.integer_digits,
            digits: self.digits.clone(),
            scale: self.scale,
            storage_scale: self.storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: self.word_tail,
        }
    }

    /// SQL ABS uses `DecimalSub(0, x)` for a negative operand. Go reserves
    /// an extra integer word when the leading word is 999999999.
    #[inline]
    pub fn checked_abs(&self) -> Result<Self, crate::DecimalError> {
        let digits = self.digits.as_bytes();
        if self.negative && digits.len() > (CODEC_WORD_BUF_LEN - 1) * DIGITS_PER_WORD {
            if digits.len() > CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
                // Unbounded arithmetic may leave more digits than MyDecimal can hold.
                let words = MyDecimalWords::from_decimal(self);
                MyDecimal::abs_integer_words(
                    words.digits_int,
                    words.digits_frac,
                    words.word_buf[0],
                )?;
            } else {
                // Only a full leading word of nines can use the extra carry
                // slot. With a partial leading word no carry is possible.
                let integer = digits.len() - self.storage_scale as usize;
                if integer.is_multiple_of(DIGITS_PER_WORD) && digits.starts_with(b"999999999") {
                    MyDecimal::abs_integer_words(
                        integer as i32,
                        self.storage_scale as i32,
                        codec::CODEC_WORD_MAX,
                    )?;
                }
            }
        }
        Ok(self.abs())
    }

    /// `-1` / `0` / `1`, for `SIGN`.
    pub fn signum(&self) -> i64 {
        if self.is_zero() {
            0
        } else if self.negative {
            -1
        } else {
            1
        }
    }

    /// Exact addition, including unbounded intermediate values.
    pub fn add(&self, other: &Decimal) -> Decimal {
        self.combine(other, false, false).0
    }

    /// Source `DecimalAdd`, including MyDecimal's nine-word result bound.
    #[inline]
    pub fn add_mysql(&self, other: &Decimal) -> (Decimal, Option<DecimalCodecWarning>) {
        if let Some(value) = self.combine_inline(other, false) {
            return (value, None);
        }
        self.combine(other, false, true)
    }

    /// Source `DecimalSub`, including MyDecimal's nine-word result bound.
    #[inline]
    pub fn sub_mysql(&self, other: &Decimal) -> (Decimal, Option<DecimalCodecWarning>) {
        if let Some(value) = self.combine_inline(other, true) {
            return (value, None);
        }
        self.combine(other, true, true)
    }

    #[inline]
    fn zero_with_storage(scale: u32, storage_scale: u32) -> Self {
        Self {
            digits: DecimalDigits::zero(storage_scale.max(1) as usize),
            negative: false,
            integer_digits: 0,
            scale,
            storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: 0,
        }
    }

    /// Combine coefficients that fit in the inline buffer at the common scale.
    #[inline(always)]
    fn combine_inline(&self, other: &Decimal, subtract: bool) -> Option<Decimal> {
        let difference = subtract != (self.negative != other.negative);
        let (
            DecimalDigits::Inline { data: a, len: alen },
            DecimalDigits::Inline { data: b, len: blen },
        ) = (&self.digits, &other.digits)
        else {
            if difference
                && self.storage_scale == other.storage_scale
                && self.digits.as_bytes().first() == other.digits.as_bytes().first()
                && self.digits.as_bytes() == other.digits.as_bytes()
            {
                let scale = self.scale.max(other.scale);
                return Some(Self::zero_with_storage(scale, scale));
            }
            return None;
        };
        let storage_scale = self.storage_scale.max(other.storage_scale);
        let integer =
            (u32::from(*alen) - self.storage_scale).max(u32::from(*blen) - other.storage_scale);
        let mut integer_digits = self.integer_digits.max(other.integer_digits);
        if integer + storage_scale > 16 || usize::from(integer_digits) > 2 * DIGITS_PER_WORD {
            // Leave room for a partial word at the point and an extra carry
            // word. Wider reservations need the general truncation check.
            if u32::from(integer_digits) + storage_scale
                > ((CODEC_WORD_BUF_LEN - 2) * DIGITS_PER_WORD) as u32
            {
                return None;
            }
            let len = integer + storage_scale;
            let mut padded;
            let (a, b) = if self.storage_scale == other.storage_scale {
                (a, b)
            } else {
                // Leave integer zeros and hidden fractional digits to the
                // general precision calculation. Otherwise append zeros to
                // the shorter fraction by reading a shifted fixed-size window.
                if len > INLINE_DECIMAL_DIGITS as u32
                    || (integer == 1
                        && (self.storage_scale == 0 && a[INLINE_DECIMAL_DIGITS - 1] == b'0'
                            || other.storage_scale == 0 && b[INLINE_DECIMAL_DIGITS - 1] == b'0'))
                    || self.word_tail | other.word_tail != 0
                {
                    return None;
                }
                let shift = self.storage_scale.abs_diff(other.storage_scale) as usize;
                let left = self.storage_scale < other.storage_scale;
                padded = [b'0'; INLINE_DECIMAL_DIGITS * 2];
                padded[..INLINE_DECIMAL_DIGITS].copy_from_slice(if left { a } else { b });
                let shifted = padded[shift..].first_chunk().unwrap();
                if left {
                    (shifted, b)
                } else {
                    (a, shifted)
                }
            };
            return Some(if len <= 32 {
                self.combine_aligned::<4>(other, a, b, integer, difference)
            } else {
                self.combine_aligned::<6>(other, a, b, integer, difference)
            });
        }
        let scale = self.scale.max(other.scale);
        let mut negative = self.negative;
        let mut a = u128::from_be_bytes(*a.last_chunk::<16>().unwrap());
        let mut b = u128::from_be_bytes(*b.last_chunk::<16>().unwrap());
        const ZERO: u128 = u128::from_be_bytes([b'0'; 16]);
        if self.storage_scale != other.storage_scale {
            let shift = 8 * self.storage_scale.abs_diff(other.storage_scale);
            let shorter = if self.storage_scale < other.storage_scale {
                &mut a
            } else {
                &mut b
            };
            *shorter = ((*shorter ^ ZERO) << shift) ^ ZERO;
        }
        if difference {
            integer_digits = if a > b {
                *alen - self.storage_scale as u8
            } else {
                *blen - other.storage_scale as u8
            };
            if a == b {
                return Some(Self::zero_with_storage(scale, scale));
            }
            if a < b {
                std::mem::swap(&mut a, &mut b);
                negative = !negative;
            }
        } else if integer_digits == 0 || integer == DIGITS_PER_WORD as u32 {
            // Only a full leading word or two purely fractional operands
            // can reserve an extra integer word at these widths.
            integer_digits = (addition_integer_words(self, other) * DIGITS_PER_WORD) as u8;
        }
        let mut carry = difference;
        let low = combine_block(a as u64, b as u64, difference, &mut carry);
        let high = combine_block((a >> 64) as u64, (b >> 64) as u64, difference, &mut carry);
        let value = (u128::from(high) << 64) | u128::from(low);
        let skip = (value ^ ZERO).leading_zeros() / 8;
        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        data[INLINE_DECIMAL_DIGITS - 16..].copy_from_slice(&value.to_be_bytes());
        let len = if !difference && carry {
            data[INLINE_DECIMAL_DIGITS - 17] = b'1';
            17
        } else {
            (16 - skip).max(storage_scale).max(1) as u8
        };
        Some(Decimal {
            negative,
            integer_digits,
            scale,
            storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: 0,
            digits: DecimalDigits::Inline { data, len },
        })
    }

    /// Both buffers are zero-padded and right-aligned at the common scale.
    #[inline(always)]
    fn combine_aligned<'a, const N: usize>(
        &self,
        other: &Decimal,
        mut a: &'a [u8; INLINE_DECIMAL_DIGITS],
        mut b: &'a [u8; INLINE_DECIMAL_DIGITS],
        integer: u32,
        difference: bool,
    ) -> Self {
        let scale = self.scale.max(other.scale);
        let storage_scale = self.storage_scale.max(other.storage_scale);
        let mut negative = self.negative;
        let words = if difference {
            match a.cmp(b) {
                Ordering::Equal => return Self::zero_with_storage(scale, scale),
                Ordering::Less => {
                    (a, b) = (b, a);
                    negative = !negative;
                }
                Ordering::Greater => {}
            }
            digits_to_words(integer as usize)
        } else if integer.is_multiple_of(DIGITS_PER_WORD as u32) {
            addition_integer_words(self, other)
        } else {
            // Two partial leading words cannot sum to 999999999.
            digits_to_words(
                usize::from(self.integer_digits.max(other.integer_digits)).max(integer as usize),
            )
        };
        // A whole number and a pure fraction have no overlapping
        // digits. ASCII zero OR any ASCII digit is the digit itself.
        if !difference
            && self.storage_scale != other.storage_scale
            && (self.storage_scale == 0 && other.digits.len() == storage_scale as usize
                || other.storage_scale == 0 && self.digits.len() == storage_scale as usize)
        {
            let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
            const { assert!(INLINE_DECIMAL_DIGITS >= 32 && INLINE_DECIMAL_DIGITS <= 48) };
            // OR is idempotent, so the last window can overlap the previous one.
            for offset in [0, 16, INLINE_DECIMAL_DIGITS - 16] {
                let r = offset..offset + 16;
                let x = u128::from_ne_bytes(a[r.clone()].try_into().unwrap());
                let y = u128::from_ne_bytes(b[r.clone()].try_into().unwrap());
                data[r].copy_from_slice(&(x | y).to_ne_bytes());
            }
            let digits = DecimalDigits::Inline {
                data,
                len: (integer + storage_scale) as u8,
            };
            let mut result =
                Self::from_scaled_digits(negative, digits, scale.min(storage_scale), storage_scale);
            result.integer_digits = (words * DIGITS_PER_WORD) as u8;
            return result;
        }
        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        // Find the most significant nonzero block before counting its
        // leading zeros. An all-zero integer must keep one digit.
        let mut end_pos = 8u8;
        let mut high = 1;
        let mut carry = difference;
        for i in 0..N {
            let end = INLINE_DECIMAL_DIGITS - 8 * i;
            let x = decimal_block(a, end as isize);
            let y = decimal_block(b, end as isize);
            let z = combine_block(x, y, difference, &mut carry);
            let n = end.min(8);
            data[end - n..end].copy_from_slice(&z.to_be_bytes()[8 - n..]);
            let digits = z ^ u64::from_be_bytes(*b"00000000");
            if digits != 0 {
                end_pos = ((i + 1) * 8) as u8;
                high = digits;
            }
        }
        let mut len = (end_pos - (high.leading_zeros() / 8) as u8).max(storage_scale as u8);
        if N * 8 < INLINE_DECIMAL_DIGITS && !difference && carry {
            data[INLINE_DECIMAL_DIGITS - N * 8 - 1] = b'1';
            len = (N * 8 + 1) as u8;
        }
        // At full inline width a carry into the padded high block is
        // necessarily a single leading one.
        let digits = if N * 8 > INLINE_DECIMAL_DIGITS && len as usize > INLINE_DECIMAL_DIGITS {
            let mut wide = [b'1'; INLINE_DECIMAL_DIGITS + 1];
            wide[1..].copy_from_slice(&data);
            DecimalDigits::from_slice(&wide)
        } else {
            DecimalDigits::Inline { data, len }
        };
        let mut result =
            Self::from_scaled_digits(negative, digits, scale.min(storage_scale), storage_scale);
        result.integer_digits = (words * DIGITS_PER_WORD) as u8;
        result.word_tail = self.word_tail.min(other.word_tail);
        result
    }

    fn combine(
        &self,
        other: &Decimal,
        subtract: bool,
        bounded: bool,
    ) -> (Decimal, Option<DecimalCodecWarning>) {
        let difference = subtract != (self.negative != other.negative);
        let scale = self.scale.max(other.scale);
        let mut storage_scale = self.storage_scale.max(other.storage_scale);
        let mut negative = self.negative;
        let (mut left, mut right) = (self, other);
        if difference {
            match cmp_magnitude(
                self.digits.as_bytes(),
                self.storage_scale,
                other.digits.as_bytes(),
                other.storage_scale,
            ) {
                Ordering::Equal => {
                    // Go doSub resets the storage precision to resultFrac on cancellation.
                    if bounded {
                        storage_scale = scale;
                    }
                    return (Self::zero_with_storage(scale, storage_scale), None);
                }
                Ordering::Less => {
                    (left, right) = (other, self);
                    negative = !negative;
                }
                Ordering::Greater => {}
            }
        }
        let integer = |v: &Decimal| v.digits.len() - v.storage_scale as usize;
        let width = integer(left).max(integer(right));
        let mut warning = None;
        let mut words = 0;
        // Rust's exact intermediates can already exceed the Go buffer. For
        // those, apply the bound to the result so large terms can cancel.
        let oversized = width > CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        if bounded && !oversized {
            words = if difference {
                digits_to_words(integer(left))
            } else {
                addition_integer_words(left, right)
            };
            if words > CODEC_WORD_BUF_LEN {
                return (
                    Decimal::max_or_min(false, (CODEC_WORD_BUF_LEN * DIGITS_PER_WORD) as u32, 0),
                    Some(DecimalCodecWarning::Overflow),
                );
            }
            let limit = ((CODEC_WORD_BUF_LEN - words) * DIGITS_PER_WORD) as u32;
            if storage_scale > limit {
                // doAdd/doSub discard low input words before carrying or borrowing.
                storage_scale = limit;
                warning = Some(DecimalCodecWarning::Truncated);
            }
            if left.storage_scale == 0 || right.storage_scale == 0 {
                let (whole, frac) = if left.storage_scale == 0 {
                    (left, right)
                } else {
                    (right, left)
                };
                if frac.digits.len() == frac.storage_scale as usize
                    && whole.digits.as_bytes()[0] != b'0'
                {
                    let digits = if storage_scale == 0 {
                        whole.digits.clone()
                    } else {
                        split_sum(
                            whole.digits.as_bytes(),
                            &frac.digits.as_bytes()[..storage_scale as usize],
                            difference,
                        )
                    };
                    let mut result = Self::from_scaled_digits(
                        negative,
                        digits,
                        scale.min(storage_scale),
                        storage_scale,
                    );
                    result.integer_digits = (words * DIGITS_PER_WORD) as u8;
                    result.word_tail = storage_scale
                        .saturating_sub(frac.storage_scale - u32::from(frac.word_tail))
                        as u8;
                    return (result, warning);
                }
            }
        }
        let len = width + storage_scale as usize + 1;
        const BUFFER_LEN: usize = (CODEC_WORD_BUF_LEN * DIGITS_PER_WORD + 1).next_multiple_of(8);
        let mut buffer = [b'0'; BUFFER_LEN];
        let mut extended;
        let out = if len <= buffer.len() {
            &mut buffer[..len.next_multiple_of(8)]
        } else {
            extended = vec![b'0'; len.next_multiple_of(8)];
            &mut extended[..]
        };
        let mut carry = difference;
        let left_end = integer(left) as isize;
        let right_end = integer(right) as isize;
        let mut end = storage_scale as isize;
        let mut blocks = out.rchunks_exact_mut(8);
        let padded;
        let aligned = if left.storage_scale == storage_scale && right.storage_scale == storage_scale
        {
            Some((left.digits.as_bytes(), right.digits.as_bytes()))
        } else if let (
            None,
            DecimalDigits::Inline { data: a, .. },
            DecimalDigits::Inline { data: b, .. },
        ) = (warning, &left.digits, &right.digits)
        {
            // Both coefficients fit after appending at most one inline
            // buffer's worth of fractional zeros.
            let pad = |v: &[u8; INLINE_DECIMAL_DIGITS], scale: u32| {
                let mut data = [b'0'; 2 * INLINE_DECIMAL_DIGITS];
                let offset = INLINE_DECIMAL_DIGITS - (storage_scale - scale) as usize;
                data[offset..offset + INLINE_DECIMAL_DIGITS].copy_from_slice(v);
                data
            };
            padded = (pad(a, left.storage_scale), pad(b, right.storage_scale));
            Some((&padded.0[..], &padded.1[..]))
        } else {
            None
        };
        if let Some((a, b)) = aligned {
            let (_, a) = a.as_rchunks::<8>();
            let (_, b) = b.as_rchunks::<8>();
            // Read complete aligned blocks directly, leaving the leading
            // partial word and any carry to the padded loop below.
            for ((x, y), block) in a.iter().rev().zip(b.iter().rev()).zip(&mut blocks) {
                let digits = combine_block(
                    u64::from_be_bytes(*x),
                    u64::from_be_bytes(*y),
                    difference,
                    &mut carry,
                );
                block.copy_from_slice(&digits.to_be_bytes());
                end -= 8;
            }
        }
        for block in blocks {
            let a = decimal_block(left.digits.as_bytes(), left_end + end);
            let b = decimal_block(right.digits.as_bytes(), right_end + end);
            let digits = combine_block(a, b, difference, &mut carry);
            block.copy_from_slice(&digits.to_be_bytes());
            end -= 8;
        }
        let mut digits = &out[out.len() - len..];
        let min_len = storage_scale.max(1) as usize;
        if difference {
            while digits.len() >= min_len + 8 && digits.starts_with(b"00000000") {
                digits = &digits[8..];
            }
        }
        while digits.len() > min_len && digits[0] == b'0' {
            digits = &digits[1..];
        }
        let mut result = Decimal {
            negative,
            integer_digits: if bounded && !oversized {
                (words * DIGITS_PER_WORD) as u8
            } else {
                (digits.len() - storage_scale as usize).min(CODEC_WORD_BUF_LEN * DIGITS_PER_WORD)
                    as u8
            },
            digits: DecimalDigits::from_slice(digits),
            scale: scale.min(storage_scale),
            storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: if self.word_tail | other.word_tail == 0 {
                0
            } else {
                let fraction = (self.storage_scale - u32::from(self.word_tail))
                    .max(other.storage_scale - u32::from(other.word_tail));
                storage_scale.saturating_sub(fraction) as u8
            },
        };
        if !bounded && result.negative && result.is_zero() {
            result.negative = false;
        }
        if bounded && oversized {
            let (mut result, warning) = bound_decimal_codec_result(result);
            if warning == Some(DecimalCodecWarning::Overflow) {
                result.negative = false;
            }
            return (result, warning);
        }
        (result, warning)
    }

    /// Exact decimal multiplication: result scale is `scale1 + scale2`
    /// (multiplying two exact fixed-point values never loses precision, so
    /// this needs no rounding — unlike division).
    #[inline]
    pub fn mul(&self, other: &Decimal) -> Decimal {
        let scale = self.scale + other.scale;
        let storage = self.storage_scale + other.storage_scale;
        let len = self.digits.len() + other.digits.len();
        // These bounds retain the entire coefficient, even when the
        // public exact scale exceeds the SQL display limit.
        if storage as usize <= PRODUCT_WORD_SCALE && len <= CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
            if let (
                DecimalDigits::Inline {
                    data: a,
                    len: 1..=9,
                },
                DecimalDigits::Inline {
                    data: b,
                    len: 1..=9,
                },
            ) = (&self.digits, &other.digits)
            {
                let value = single_product(a, b);
                return Self::from_scaled_digits(
                    self.negative != other.negative && value != 0,
                    DecimalDigits::compact(value, storage as u8),
                    scale,
                    storage,
                );
            }

            if len <= INLINE_DECIMAL_DIGITS && self.digits.len().min(other.digits.len()) == 1 {
                if let Some((digits, nonzero)) = self.inline_multiple(other, storage as usize) {
                    return Self::from_scaled_digits(
                        self.negative != other.negative && nonzero,
                        digits,
                        scale,
                        storage,
                    );
                }
            }
            let (digits, nonzero) = self.coefficient_product(other, len, storage as usize);
            return Self::from_scaled_digits(
                self.negative != other.negative && nonzero,
                digits,
                scale,
                storage,
            );
        }
        Decimal::new_with_storage(
            self.negative != other.negative,
            digit_mul(&self.digits, &other.digits),
            scale,
            storage,
        )
    }

    /// Ports `DecimalMul`'s bounded nine-word arithmetic and disposition.
    ///
    /// The returned warning is the source `ErrTruncated`/`ErrOverflow`
    /// outcome. [`Self::mul`] remains the exact digit-string primitive used
    /// below the MySQL storage boundary; SQL behavior must use this method.
    #[inline]
    pub fn mul_mysql(&self, other: &Decimal) -> (Decimal, Option<DecimalCodecWarning>) {
        // For integral inputs the source rejects an oversized
        // result before multiplying. Preserve the sign even on zero.
        let integer_digits = usize::from(self.integer_digits) + usize::from(other.integer_digits);
        if integer_digits > CODEC_WORD_BUF_LEN * DIGITS_PER_WORD
            && self.storage_scale == 0
            && other.storage_scale == 0
        {
            let mut zero = Self::zero_with_storage(0, 0);
            zero.negative = self.negative != other.negative;
            return (zero, Some(DecimalCodecWarning::Overflow));
        }
        // Two short coefficients need at most four fractional words.
        // Allow for leading integer words reserved by the inputs.
        if let (
            DecimalDigits::Inline { data: a, len: alen },
            DecimalDigits::Inline { data: b, len: blen },
        ) = (&self.digits, &other.digits)
        {
            let width = usize::from((*alen).max(*blen));
            let scale = (self.scale + other.scale).min(CODEC_MAX_DECIMAL_SCALE as u32);
            let storage_scale = self.storage_scale + other.storage_scale;
            let narrow_pair = width <= 2 * DIGITS_PER_WORD && integer_digits <= 5 * DIGITS_PER_WORD;
            // Long fractions can still have a one-word coefficient. Check
            // this only when the other operand already fits in one word.
            let small = if width <= DIGITS_PER_WORD {
                narrow_pair
            } else if (*alen).min(*blen) as usize <= DIGITS_PER_WORD
                && storage_scale as usize <= PRODUCT_WORD_SCALE
                && integer_digits <= 4 * DIGITS_PER_WORD
            {
                let larger = if alen > blen { a } else { b };
                const HIGH: usize = INLINE_DECIMAL_DIGITS - DIGITS_PER_WORD;
                larger[..HIGH] == [b'0'; HIGH]
            } else {
                false
            };
            if small {
                let coefficient = single_product(a, b);
                let digits = DecimalDigits::compact(coefficient, storage_scale as u8);
                return (
                    self.product(
                        other,
                        digits,
                        coefficient != 0,
                        scale,
                        storage_scale as usize,
                    ),
                    None,
                );
            }

            // No word is lost even if both fractions end in partial words.
            if integer_digits + storage_scale as usize <= (CODEC_WORD_BUF_LEN - 2) * DIGITS_PER_WORD
                && storage_scale as usize <= PRODUCT_WORD_SCALE
            {
                if let Some((digits, nonzero)) = self.inline_multiple(other, storage_scale as usize)
                {
                    return (
                        self.product(other, digits, nonzero, scale, storage_scale as usize),
                        None,
                    );
                }
            }
            if narrow_pair {
                let len = usize::from(alen + blen);
                let storage = storage_scale as usize;
                let (digits, nonzero) = if (*alen).min(*blen) as usize <= DIGITS_PER_WORD {
                    let (long, short) = if alen > blen { (a, b) } else { (b, a) };
                    multiply_groups::<2, 1>(long, short, len, storage)
                } else {
                    multiply_groups::<2, 2>(a, b, len, storage)
                };
                return (self.product(other, digits, nonzero, scale, storage), None);
            }
        }
        self.mul_words(other, integer_digits)
    }

    /// Handle zero, powers of ten and single digits in the inline buffer.
    #[inline(always)]
    fn inline_multiple(&self, other: &Self, storage: usize) -> Option<(DecimalDigits, bool)> {
        let (DecimalDigits::Inline { data: a, len: n }, DecimalDigits::Inline { data: b, len: m }) =
            (&self.digits, &other.digits)
        else {
            return None;
        };
        let (long, width, short) = if *m as usize <= DIGITS_PER_WORD {
            (a, *n as usize, b)
        } else if *n as usize <= DIGITS_PER_WORD {
            (b, *m as usize, a)
        } else {
            return None;
        };
        const WINDOW: usize = INLINE_DECIMAL_DIGITS - DIGITS_PER_WORD;
        if short[WINDOW] != b'0' {
            return None;
        }
        let bits =
            u64::from_be_bytes(*short.last_chunk().unwrap()) ^ u64::from_be_bytes(*b"00000000");

        if bits == 0 {
            return Some((DecimalDigits::zero(storage.max(1)), false));
        }
        if long[INLINE_DECIMAL_DIGITS - width] == b'0' {
            return None;
        }
        if bits <= 9 && width < INLINE_DECIMAL_DIGITS {
            if bits == 1 {
                return Some((
                    DecimalDigits::Inline {
                        data: *long,
                        len: width.max(storage) as u8,
                    },
                    true,
                ));
            }
            return Some((small_multiple(long, width, storage, bits as u8), true));
        }
        // Exactly one nonzero byte containing 1 encodes a decimal shift.
        if width <= WINDOW && bits.is_power_of_two() && bits & !0x0101_0101_0101_0101 == 0 {
            let shift = bits.trailing_zeros() as usize / 8;
            let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
            let end = INLINE_DECIMAL_DIGITS - shift;
            data[end - WINDOW..end].copy_from_slice(&long[INLINE_DECIMAL_DIGITS - WINDOW..]);
            let digits = DecimalDigits::Inline {
                data,
                len: (width + shift).max(storage) as u8,
            };
            return Some((digits, true));
        }
        None
    }

    fn mul_wide(
        &self,
        other: &Decimal,
        left: usize,
        right: usize,
    ) -> (Decimal, Option<DecimalCodecWarning>) {
        let result_scale = (self.scale + other.scale).min(CODEC_MAX_DECIMAL_SCALE as u32);
        let integer = usize::from(self.integer_digits) + usize::from(other.integer_digits);
        let (_, kept, warning) = fix_word_cnt_error(digits_to_words(integer), left + right);
        let negative = self.negative != other.negative;
        if warning == Some(DecimalCodecWarning::Overflow) {
            let mut zero = Self::zero_with_storage(result_scale, result_scale);
            zero.negative = negative;
            return (zero, warning);
        }

        // DecimalMul discards half the excess words from each operand,
        // taking the odd word from the longer fraction (right on a tie).
        // This can discard low integer words of the shorter operand too.
        let lost = left + right - kept;
        let lost_left = if left > right {
            lost.div_ceil(2)
        } else {
            lost / 2
        };
        fn retained(d: &Decimal, words: usize, lost: usize) -> (&[u8], isize) {
            let raw = d.digits.as_bytes();
            let source = d.storage_scale as isize;
            let scale = source.min((words as isize - lost as isize) * DIGITS_PER_WORD as isize);
            let end = raw.len().saturating_sub((source - scale) as usize);
            (&raw[..end], scale)
        }
        let (a, a_scale) = retained(self, left, lost_left);
        let (b, b_scale) = retained(other, right, lost - lost_left);
        let storage = (self.storage_scale as usize + other.storage_scale as usize)
            .min(kept * DIGITS_PER_WORD);
        let is_zero = |raw: &[u8]| {
            raw.first()
                .is_none_or(|&b| b == b'0' && significant_digits(raw) == 0)
        };
        if is_zero(a) || is_zero(b) {
            let stored = if negative {
                result_scale
            } else {
                storage.min(PRODUCT_SCALE) as u32
            };
            let mut zero = Self::zero_with_storage(result_scale, stored);
            if !negative && integer != 0 {
                zero.integer_digits = DIGITS_PER_WORD as u8;
            }
            return (zero, warning);
        }
        // A surviving partial word includes zero padding to its right.
        let padding = (storage as isize - a_scale - b_scale) as usize;
        if a.len() + b.len() + padding > CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
            // Exact Rust intermediates may exceed the MyDecimal buffer.
            let mut zero = Self::zero_with_storage(result_scale, result_scale);
            zero.negative = negative;
            return (zero, Some(DecimalCodecWarning::Overflow));
        }
        let (long, short, original) = if a.len() >= b.len() {
            (a, b, &self.digits)
        } else {
            (b, a, &other.digits)
        };
        let kept = storage.min(PRODUCT_WORD_SCALE);
        // If all significant digits are below the retained words, keep the sign.
        if storage > kept && long[0] == b'0' {
            let zeros = a.len() + b.len() + padding - storage + kept;
            if long
                .get(..zeros)
                .is_some_and(|prefix| significant_digits(prefix) == 0)
            {
                return (
                    self.product(other, DecimalDigits::zero(kept), true, result_scale, kept),
                    warning,
                );
            }
        }
        // Truncation can turn a fractional multiplier into a power of ten.
        // Both retained operands are nonzero, even if no product digit survives.
        if let Some(shift) = power_shift(trimmed_coefficient(short)) {
            // For a fraction aligned to the decimal point take the four
            // leading words directly, including Go's hidden guard digits.
            if long.len() + padding + shift == storage
                && storage >= PRODUCT_WORD_SCALE
                && long.len() >= PRODUCT_WORD_SCALE
            {
                let digits = DecimalDigits::from_slice(&long[..PRODUCT_WORD_SCALE]);
                return (
                    self.product(other, digits, true, result_scale, kept),
                    warning,
                );
            }
            let digits = trimmed_coefficient(long);
            let size = (digits.len() + padding + shift).saturating_sub(storage - kept);
            let len = size.max(kept).max(1);
            let digits = if padding + shift == storage - kept
                && long.len() == original.len()
                && len == long.len()
            {
                original.clone()
            } else {
                shifted_coefficient(digits, size, len, kept)
            };
            return (
                self.product(other, digits, true, result_scale, kept),
                warning,
            );
        }
        let (digits, _) = multiply_padded(a, b, padding, storage);
        (
            self.product(other, digits, true, result_scale, kept),
            warning,
        )
    }

    /// Use complete coefficients when the integer and fractional words fit.
    #[inline]
    fn mul_words(
        &self,
        other: &Decimal,
        integer_digits: usize,
    ) -> (Decimal, Option<DecimalCodecWarning>) {
        let scale = (self.scale + other.scale).min(CODEC_MAX_DECIMAL_SCALE as u32);
        let storage = (self.storage_scale + other.storage_scale) as usize;
        let len = self.digits.len() + other.digits.len();
        // Integer and fractional words are rounded up independently in Go.
        // With a total of at most 63 digits, even two partial words fit.
        let integer = integer_digits.max(len - storage);
        if integer + storage > (CODEC_WORD_BUF_LEN - 2) * DIGITS_PER_WORD {
            let left = digits_to_words(self.storage_scale as usize);
            let right = digits_to_words(other.storage_scale as usize);
            if digits_to_words(integer) + left + right > CODEC_WORD_BUF_LEN {
                return self.mul_wide(other, left, right);
            }
        }
        if storage > PRODUCT_WORD_SCALE {
            // If one coefficient alone supplies enough leading zeros,
            // the product lies entirely below the last stored digit.
            let zeros = len - storage + PRODUCT_WORD_SCALE;
            let below = |v: &Self| {
                v.digits
                    .as_bytes()
                    .get(..zeros)
                    .is_some_and(|prefix| significant_digits(prefix) == 0)
            };
            if below(self) || below(other) {
                // Go clears the sign only when its full word product is
                // zero, including digits beyond the printed coefficient.
                let negative = self.negative != other.negative;
                if negative && (self.is_zero() || other.is_zero()) {
                    return (Self::zero_with_storage(scale, scale), None);
                }
                let mut value = Self::zero_with_storage(scale, PRODUCT_SCALE as u32);
                value.negative = negative;
                if integer != 0 {
                    value.integer_digits = DIGITS_PER_WORD as u8;
                }
                return (value, None);
            }
        }
        let (digits, nonzero) = self.coefficient_product(other, len, storage);
        (
            self.product(
                other,
                digits,
                nonzero,
                scale,
                storage.min(PRODUCT_WORD_SCALE),
            ),
            None,
        )
    }

    /// Both coefficients fit in the product buffer. Keep all fractional
    /// groups through the last word containing a guard digit.
    #[inline]
    fn coefficient_product(
        &self,
        other: &Self,
        len: usize,
        storage: usize,
    ) -> (DecimalDigits, bool) {
        let (long, short) = if self.digits.len() >= other.digits.len() {
            (&self.digits, &other.digits)
        } else {
            (&other.digits, &self.digits)
        };
        let width = long.len();
        let kept = storage.min(PRODUCT_WORD_SCALE);
        if let Some(product) = power_product(long, short, kept, storage - kept) {
            return product;
        }

        if width >= INLINE_DECIMAL_DIGITS && short.len() == 1 && storage <= PRODUCT_WORD_SCALE {
            let input = long.as_bytes();
            let factor = short.as_bytes()[0] - b'0';
            if factor >= 2 && input[0] != b'0' {
                let data = wide_product_input(input);
                return (small_multiple(&data, width, storage, factor), true);
            }
        }
        // A single-word multiplier needs just one row of partial products.
        if let DecimalDigits::Inline { data: b, len: n } = short {
            if *n as usize <= DIGITS_PER_WORD {
                let wide;
                let a = match long {
                    DecimalDigits::Inline { data, .. } => &data[..],
                    DecimalDigits::Wide(_) => {
                        wide = wide_product_input(long.as_bytes());
                        &wide[..]
                    }
                };
                return match width {
                    1..=18 => multiply_groups::<2, 1>(a, b, len, storage),
                    19..=27 => multiply_groups::<3, 1>(a, b, len, storage),
                    28..=36 => multiply_groups::<4, 1>(a, b, len, storage),
                    37..=45 => multiply_groups::<5, 1>(a, b, len, storage),
                    46..=54 => multiply_groups::<6, 1>(a, b, len, storage),
                    55..=63 => multiply_groups::<7, 1>(a, b, len, storage),
                    64..=72 => multiply_groups::<8, 1>(a, b, len, storage),
                    _ => multiply_groups::<9, 1>(a, b, len, storage),
                };
            }
        }
        if let (DecimalDigits::Inline { data: a, .. }, DecimalDigits::Inline { data: b, len: n }) =
            (long, short)
        {
            match width {
                1..=18 => multiply_groups::<2, 2>(a, b, len, storage),
                19..=27 if *n <= 18 => multiply_groups::<3, 2>(a, b, len, storage),
                19..=27 => multiply_groups::<3, 3>(a, b, len, storage),
                28..=36 if *n <= 18 => multiply_groups::<4, 2>(a, b, len, storage),
                28..=36 if *n <= 27 => multiply_groups::<4, 3>(a, b, len, storage),
                28..=36 => multiply_groups::<4, 4>(a, b, len, storage),
                _ if *n <= 18 => multiply_groups::<5, 2>(a, b, len, storage),
                _ if *n <= 27 => multiply_groups::<5, 3>(a, b, len, storage),
                _ if *n <= 36 => multiply_groups::<5, 4>(a, b, len, storage),
                _ => multiply_groups::<5, 5>(a, b, len, storage),
            }
        } else {
            multiply_padded(self.digits.as_bytes(), other.digits.as_bytes(), 0, storage)
        }
    }

    #[inline]
    fn product(
        &self,
        other: &Decimal,
        digits: DecimalDigits,
        nonzero: bool,
        scale: u32,
        storage: usize,
    ) -> Decimal {
        if !nonzero && self.negative != other.negative {
            return Self::zero_with_storage(scale, scale);
        }
        // Go drops leading zero words but keeps one if either input
        // reserved integer space. Later operations use this rounded width.
        let integer = (digits.len() - storage) as u8;
        let reserved = u8::from(self.integer_digits | other.integer_digits != 0);
        Decimal {
            negative: self.negative != other.negative && nonzero,
            integer_digits: integer
                .max(reserved)
                .next_multiple_of(DIGITS_PER_WORD as u8),
            digits,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: storage.saturating_sub(PRODUCT_SCALE) as u8,
            scale,
            storage_scale: storage as u32,
        }
    }

    /// Source `MyDecimal.Shift`: multiply by `10^shift` inside MyDecimal's
    /// fixed nine-word buffer. Integer overflow leaves the value untouched;
    /// excess fractional words are rounded half-up and reported as truncated.
    pub fn shift_mysql(&self, shift: i32) -> (Decimal, Option<DecimalCodecWarning>) {
        self.shift_mysql_with_word_limit(shift, CODEC_WORD_BUF_LEN, false)
    }

    /// The source tests temporarily reduce Go's package-global `wordBufLen`.
    /// An explicit limit gives the same coverage without mutable global state.
    pub(crate) fn shift_mysql_with_word_limit(
        &self,
        shift: i32,
        word_limit: usize,
        parsing_exponent: bool,
    ) -> (Decimal, Option<DecimalCodecWarning>) {
        if shift == 0 {
            return (self.clone(), None);
        }
        let raw = self.digits.as_bytes();
        let Some(first) = raw.iter().position(|&digit| digit != b'0') else {
            return (Self::zero_with_storage(0, 0), None);
        };
        let significant = &raw[first..];
        // Compute bounds before allocating. Even the largest exponent can
        // only leave nine words of significant digits in a MyDecimal.
        let point = significant.len() as i64 - i64::from(self.storage_scale) + i64::from(shift);
        let capacity = (word_limit * DIGITS_PER_WORD) as i64;
        // FromString saturates on a direct Shift overflow. A carry from
        // Round inside Shift instead retains the partially rounded words.
        let overflow = || {
            let value = if parsing_exponent {
                Self::max_or_min(self.negative, capacity as u32, 0)
            } else {
                self.clone()
            };
            (value, Some(DecimalCodecWarning::Overflow))
        };
        if point > capacity {
            return overflow();
        }
        if point <= -capacity {
            return (
                Self::zero_with_storage(0, 0),
                Some(DecimalCodecWarning::Truncated),
            );
        }

        let integer = point.max(0) as usize;
        let left = (-point).max(0) as usize;
        let end = significant_digits(significant);
        let scale = (end + left).saturating_sub(integer);
        let available = (word_limit - digits_to_words(integer)) * DIGITS_PER_WORD;
        let kept = scale.min(available);
        let length = integer + kept;
        let copied = (length - left).min(significant.len());
        let retained = &significant[..copied];
        let truncated = kept < scale;
        let digits = if !truncated || significant[copied] < b'5' {
            DecimalDigits::padded_prefix(retained, left, None, length)
        } else if let Some(i) = last_non_nine(retained) {
            DecimalDigits::padded_prefix(&retained[..i], left, Some(retained[i] + 1), length)
        } else if self.integer_digits == 0
            && raw.len() == self.storage_scale as usize
            && first == 0
            && point < 0
            && copied >= DIGITS_PER_WORD
            && left >= DIGITS_PER_WORD
            && word_limit == CODEC_WORD_BUF_LEN
            && raw.len() <= capacity as usize
        {
            // Round inserted the integer word 1 before the fractional words.
            // Shift uses the original point (word zero), so it reads that
            // carry as the first fractional word, 000000001. Both the carry
            // word and the shifted fraction fit without another truncation.
            DecimalDigits::padded_prefix(b"1", left + DIGITS_PER_WORD - 1, None, length)
        } else {
            // Go rounds the original words before shifting. A leading carry
            // can cross a word boundary and change which digits survive.
            if word_limit == CODEC_WORD_BUF_LEN {
                if let Some(result) = self.shift_with_word_carry(shift, parsing_exponent) {
                    return result;
                }
            }
            if left == 0 && digits_to_words(integer + 1) > word_limit {
                return overflow();
            }
            DecimalDigits::padded_prefix(
                b"1",
                left.saturating_sub(1),
                None,
                length + usize::from(left == 0),
            )
        };
        let result = Self::from_scaled_digits(self.negative, digits, kept as u32, kept as u32);
        (result, truncated.then_some(DecimalCodecWarning::Truncated))
    }

    fn shift_with_word_carry(
        &self,
        shift: i32,
        parsing_exponent: bool,
    ) -> Option<(Decimal, Option<DecimalCodecWarning>)> {
        let mut words = MyDecimal::from_decimal_parts(
            self.negative,
            self.digits.as_bytes(),
            self.storage_scale,
            self.scale,
            self.integer_digits,
        )
        .ok()?;
        let warning = words.shift(shift).map(|warning| match warning {
            crate::DecimalError::Truncated => DecimalCodecWarning::Truncated,
            crate::DecimalError::Overflow => DecimalCodecWarning::Overflow,
            _ => unreachable!("Shift reports only truncation or overflow"),
        });
        if parsing_exponent {
            words.clear_sign_if_zero();
        }
        let mut buffer = [b'0'; COEFFICIENT_CAPACITY];
        let (negative, len, scale, _) = words.to_decimal_parts(&mut buffer);
        let mut result = Self::new_with_storage_preserving_zero_sign(
            negative,
            DecimalDigits::from_padded_buffer(&buffer, len, scale),
            scale,
            scale,
        );
        result.integer_digits = words.integer_digits();
        Some((result, warning))
    }

    /// Truncating division (`DIV`) and its remainder (`MOD`): pads both
    /// operands to a common scale first — their digit strings, read as plain
    /// integers, then have the exact same ratio as the decimal values (the
    /// scaling cancels) — then does unsigned long division on those
    /// integers. The quotient is `trunc(a/b)`; the remainder, reinterpreted
    /// at that same common scale, is exactly `a - trunc(a/b)*b` — precisely
    /// the scale MySQL's decimal `MOD` uses (`max(scale_a, scale_b)`, sign of
    /// the dividend). `None` for division by zero (MySQL: `NULL`) or a
    /// quotient too large for `i64`.
    pub fn div_rem(&self, other: &Decimal) -> Option<(i64, Decimal)> {
        if other.is_zero() {
            return None;
        }
        if let Some((q, r)) = self.small_div_rem(other) {
            let negative = self.negative != other.negative;
            if q > i64::MAX as u128 + u128::from(negative) {
                return None;
            }
            let q = q as i64;
            return Some((if negative { q.wrapping_neg() } else { q }, r));
        }
        let (quotient, remainder) = self.large_div_rem(other);
        let (quotient, warning) = quotient.to_i64_trunc();
        (warning != Some(DecimalIntegerWarning::Overflow)).then_some((quotient, remainder))
    }

    /// Truncating division (`DIV`) and remainder with the complete quotient.
    ///
    /// Go's decimal `DIV` evaluates `DecimalDiv` and only then converts the
    /// quotient through `ToInt` or `ToUint`. The latter accepts every value in
    /// `[0, 2^64)` when either input is unsigned, so routing the quotient
    /// through `i64` first loses valid results above `i64::MAX`. This value
    /// layer keeps the quotient as a scale-zero [`Decimal`]; the expression
    /// layer can then apply the source conversion and distinguish overflow
    /// from a valid upper-half unsigned result.
    pub fn div_rem_unbounded(&self, other: &Decimal) -> Option<(Decimal, Decimal)> {
        if other.is_zero() {
            return None;
        }
        if let Some((q, r)) = self.small_div_rem(other) {
            let quotient = Self::from_scaled_digits(
                q != 0 && self.negative != other.negative,
                DecimalDigits::from_unsigned(q),
                0,
                0,
            );
            return Some((quotient, r));
        }
        Some(self.large_div_rem(other))
    }

    /// Source `DecimalMod`, without routing the discarded quotient through
    /// `i64` (the source accepts quotients wider than BIGINT).
    pub fn rem_mysql(&self, other: &Decimal) -> Option<Decimal> {
        if other.is_zero() {
            return None;
        }
        let storage_scale = self.storage_scale.max(other.storage_scale);
        let scale = self.scale.max(other.scale);
        let left_shift = storage_scale - self.storage_scale;
        let right_shift = storage_scale - other.storage_scale;
        let a = self.digits.as_bytes();
        let b = other.digits.as_bytes();
        let aligned = left_shift == 0 && right_shift == 0;
        // Identical coefficients differ at most by a power of ten.
        // Either the divisor divides exactly, or the dividend is smaller.
        if a.len() > 2 * DIGITS_PER_WORD && a[0] == b[0] && a == b {
            return Some(if right_shift == 0 {
                Self::from_normalized(false, DecimalDigits::zero(1), scale, storage_scale)
            } else {
                Self::from_scaled_digits(self.negative, self.digits.clone(), scale, storage_scale)
            });
        }
        if left_shift == 0
            && a[0] != b'0'
            && b[0] != b'0'
            && (a.len() < b.len() + right_shift as usize
                || a.len() == b.len() + right_shift as usize && a[..b.len()] < *b)
        {
            return Some(Self::from_scaled_digits(
                self.negative,
                self.digits.clone(),
                scale,
                storage_scale,
            ));
        }
        if (!aligned || a[0] == b'0' || b[0] == b'0')
            && (a.len() + left_shift as usize).max(b.len() + right_shift as usize)
                > 2 * DIGITS_PER_WORD
        {
            if let Some(result) = scaled_remainder(self, other, scale, storage_scale) {
                return Some(result);
            }
        }
        let remainder = if let Some(r) = wide_remainder(&self.digits, &other.digits, aligned) {
            r
        } else if let (Some(left), Some(right)) = (
            scaled_u128(&self.digits, left_shift),
            scaled_u128(&other.digits, right_shift),
        ) {
            let value = if left <= u128::from(u64::MAX) && right <= u128::from(u64::MAX) {
                u128::from(left as u64 % right as u64)
            } else {
                left % right
            };
            DecimalDigits::from_unsigned(value)
        } else {
            let left = scaled_big_uint(&self.digits, left_shift);
            let right = scaled_big_uint(&other.digits, right_shift);
            (left % right).to_str_radix(10).into()
        };
        Some(Self::from_normalized(
            self.negative,
            remainder,
            scale,
            storage_scale,
        ))
    }

    /// Both callers have checked the divisor and require an exact remainder.
    fn small_div_rem(&self, other: &Decimal) -> Option<(u128, Decimal)> {
        let scale = self.scale.max(other.scale);
        let storage = self.storage_scale.max(other.storage_scale);
        let left_shift = storage - self.storage_scale;
        let right_shift = storage - other.storage_scale;
        let a = self.digits.as_bytes();
        let b = other.digits.as_bytes();
        let left_width = a.len() + left_shift as usize;
        let right_width = b.len() + right_shift as usize;
        const N: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        if left_width.max(right_width) > 2 * DIGITS_PER_WORD && right_width <= N {
            let a = trimmed_coefficient(a);
            let b = trimmed_coefficient(b);
            if a.is_empty() {
                return Some((
                    0,
                    Self::from_scaled_digits(
                        false,
                        DecimalDigits::zero(storage.max(1) as usize),
                        scale,
                        storage,
                    ),
                ));
            }
            let x = a.len() + left_shift as usize;
            let y = b.len() + right_shift as usize;
            if x < y || x == y && (a[0] < b[0] || (left_shift == right_shift && a < b)) {
                let d = if left_shift == 0 {
                    self.digits.clone()
                } else {
                    subtract_scaled(
                        &self.digits,
                        &other.digits,
                        left_width,
                        right_width,
                        0,
                        storage as usize,
                    )
                };
                return Some((
                    0,
                    Self::from_scaled_digits(self.negative, d, scale, storage),
                ));
            }
            let padded;
            let divisor = if right_shift == 0 {
                b
            } else {
                padded = other.digits.padded::<N>(right_width);
                &padded[N - y..]
            };
            // The prefix bounds must agree before subtracting a single multiple.
            if x - y <= DIGITS_PER_WORD {
                if let Some(q) = prefix_quotient(a, divisor, left_shift) {
                    let r = subtract_scaled(
                        &self.digits,
                        &other.digits,
                        left_width,
                        right_width,
                        q as u64,
                        storage as usize,
                    );
                    return Some((q, Self::new_with_storage(self.negative, r, scale, storage)));
                }
            }
            // The quotient has at most x - y + 1 digits. Up to 38 fit in u128.
            if x - y >= 38 {
                return None;
            }
            if left_width.max(right_width) > 38 {
                let mut q = 0u128;
                let r = divide_words::<true>(
                    a,
                    divisor,
                    left_shift as usize,
                    storage as usize,
                    |word| q = q * 1_000_000_000 + u128::from(word),
                )?;
                return Some((q, Self::new_with_storage(self.negative, r, scale, storage)));
            }
        }
        let left = scaled_u128(&self.digits, left_shift)?;
        let right = scaled_u128(&other.digits, right_shift)?;
        let (q, r) = if left <= u64::MAX as u128 && right <= u64::MAX as u128 {
            let (x, y) = (left as u64, right as u64);
            ((x / y) as u128, (x % y) as u128)
        } else {
            (left / right, left % right)
        };
        let mut digits = DecimalDigits::from_unsigned(r);
        digits.normalize(storage as usize);
        Some((
            q,
            Self::from_scaled_digits(self.negative && r != 0, digits, scale, storage),
        ))
    }

    fn large_div_rem(&self, other: &Decimal) -> (Decimal, Decimal) {
        let scale = self.scale.max(other.scale);
        let storage = self.storage_scale.max(other.storage_scale);
        let shift = (storage - self.storage_scale) as usize;
        const N: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        let a = self.digits.as_bytes();
        // The scaled dividend bounds the number of quotient words written.
        if storage == other.storage_scale && a.len() + shift <= N {
            let mut buf = [b'0'; N];
            let mut len = 0;
            if let Some(r) = divide_words::<true>(
                a,
                other.digits.as_bytes(),
                shift,
                storage as usize,
                |word| {
                    let end = len + DIGITS_PER_WORD;
                    codec::write_word_digits(word as u32, (&mut buf[len..end]).try_into().unwrap());
                    len = end;
                },
            ) {
                let q = DecimalDigits::from_slice(trimmed_coefficient(&buf[..len]));
                return (
                    Self::new_with_storage(self.negative != other.negative, q, 0, 0),
                    Self::new_with_storage(self.negative, r, scale, storage),
                );
            }
        }
        let left = scaled_big_uint(&self.digits, storage - self.storage_scale);
        let right = scaled_big_uint(&other.digits, storage - other.storage_scale);
        let (quotient, remainder) = left.div_rem(&right);
        (
            Self::new_with_storage(
                self.negative != other.negative,
                quotient.to_str_radix(10),
                0,
                0,
            ),
            Self::new_with_storage(self.negative, remainder.to_str_radix(10), scale, storage),
        )
    }

    /// Source `DecimalDiv`: retain the whole base-1e9 fraction words produced
    /// by the division while exposing `div_precision_increment` through
    /// `resultFrac`. Use [`Self::div_mysql_with_warning`] when the caller
    /// needs Go's fixed-word disposition as well.
    pub fn decimal_div(&self, other: &Decimal, frac_increment: u32) -> Option<Decimal> {
        self.div_mysql_with_warning(other, frac_increment)
            .map(|(value, _)| value)
    }

    /// Source `DecimalDiv`, retaining the fixed-word disposition beside the
    /// quotient. `None` means division by zero.
    #[inline]
    pub fn div_mysql_with_warning(
        &self,
        other: &Decimal,
        frac_increment: u32,
    ) -> Option<(Decimal, Option<DecimalCodecWarning>)> {
        if other.is_zero() {
            return None;
        }
        let result_scale = (self.scale + frac_increment).min(CODEC_MAX_DECIMAL_SCALE as u32);
        if self.is_zero() {
            return Some((Decimal::zero_with_storage(result_scale, result_scale), None));
        }
        if self.storage_scale == 0
            && other.storage_scale == 0
            && (1..=9).contains(&frac_increment)
            && self.digits.len() <= 18
            && other.digits.len() <= 18
        {
            // Keep one full fractional word, also when result_scale displays
            // fewer digits. The scaled numerator needs at most three words.
            let a = self.digits.unsigned_coefficient().unwrap() as u64;
            let b = other.digits.unsigned_coefficient().unwrap() as u64;
            let q = if let Some(n) = a.checked_mul(1_000_000_000) {
                u128::from(n / b)
            } else {
                u128::from(a) * 1_000_000_000 / u128::from(b)
            };
            let digits = match u64::try_from(q) {
                Ok(small) => DecimalDigits::compact(small, 9),
                Err(_) => DecimalDigits::from_unsigned(q),
            };
            let negative = q != 0 && self.negative != other.negative;
            return Some((
                Self::from_scaled_digits(negative, digits, result_scale, 9),
                None,
            ));
        }
        let frac1 = word_scale(self.storage_scale);
        let frac2 = word_scale(other.storage_scale);
        let padding = (frac1 - self.storage_scale) + (frac2 - other.storage_scale);
        let adjusted_increment = frac_increment.saturating_sub(padding);
        let storage_scale = word_scale(frac1 + frac2 + adjusted_increment);

        // Divide the unsigned integer coefficients. Cancel the common
        // denominator so only the dividend needs to scale up.
        let shift = storage_scale - self.storage_scale + other.storage_scale;
        // A result of at most eight words fits even with a partial word
        // on either side of the point. Wider quotients need Go's bound.
        if shift < ((CODEC_WORD_BUF_LEN - 1) * DIGITS_PER_WORD) as u32
            && storage_scale <= ((CODEC_WORD_BUF_LEN - 1) * DIGITS_PER_WORD) as u32
        {
            let result = |digits| {
                Some((
                    Self::from_scaled_digits(
                        self.negative != other.negative,
                        digits,
                        result_scale,
                        storage_scale,
                    ),
                    None,
                ))
            };
            if let Some(digits) = near_unit_quotient(
                self.digits.as_bytes(),
                other.digits.as_bytes(),
                shift as usize,
                storage_scale as usize,
            ) {
                return result(digits);
            }
            if self.digits.len() <= DIGITS_PER_WORD
                && other.digits.len() <= DIGITS_PER_WORD
                && (9..=27).contains(&shift)
            {
                if let Some(digits) =
                    short_quotient(&self.digits, &other.digits, shift, storage_scale)
                {
                    return result(digits);
                }
            }
            if shift == storage_scale && shift > 0 {
                if let Some(digits) = fraction_quotient(&self.digits, &other.digits, shift as usize)
                {
                    return result(digits);
                }
            }
        }
        // Reserve integer words before dividing, as in Go doDivMod.
        // Whole fractional words mean a quotient below this width
        // cannot displace one unless the divisor starts with zeros.
        const MAX: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
        let negative = self.negative != other.negative;
        let a = self.digits.as_bytes();
        let b = other.digits.as_bytes();
        if storage_scale as usize > MAX
            || a.len() + shift as usize >= MAX + b.len()
            || a[0] == b'0'
            || b[0] == b'0'
        {
            let a = trimmed_coefficient(a);
            let b = trimmed_coefficient(b);
            let mut keep = storage_scale;
            let mut delta = shift as usize;
            let mut warning = None;
            let mut drop_digits = 0;
            if storage_scale as usize > MAX || a.len() + delta >= MAX + b.len() {
                let reserved =
                    division_integer_words(a, self.storage_scale, b, other.storage_scale);
                let (_, fraction, status) =
                    fix_word_cnt_error(reserved, digits_to_words(storage_scale as usize));
                // Go retains the first nine words, including on overflow.
                keep = (fraction * DIGITS_PER_WORD) as u32;
                // Keep result_scale for display. After leading zeros
                // are removed, String may have room to append zeros.
                warning = status;
                let discard = (storage_scale - keep) as usize
                    + reserved.saturating_sub(CODEC_WORD_BUF_LEN) * DIGITS_PER_WORD;
                drop_digits = discard.saturating_sub(delta);
                delta = delta.saturating_sub(discard);
            }
            // If the decimal shift becomes negative, cutting the
            // numerator first is exact for unsigned integer division.
            let a = &a[..a.len().saturating_sub(drop_digits)];
            if a.len() + delta < b.len() || a.is_empty() {
                return Some((Self::zero_with_storage(result_scale, keep), warning));
            }
            let digits = if b.len() <= DIGITS_PER_WORD && a.len() + delta <= MAX + DIGITS_PER_WORD {
                let divisor = u128::from(crate::mydecimal::parse_decimal_group(b) as u32);
                // At most 18 digits after scaling. Divide in u64 and write
                // at most two words, even for a wide fractional result.
                if a.len() <= DIGITS_PER_WORD && a.len() + delta <= 2 * DIGITS_PER_WORD {
                    // Split the exponent so both powers fit the one-word table.
                    let factor =
                        CODEC_POWERS10[delta / 2] as u64 * CODEC_POWERS10[delta.div_ceil(2)] as u64;
                    let x = crate::mydecimal::parse_decimal_group(a) as u64 * factor;
                    let q = x / divisor as u64;
                    let digits = DecimalDigits::padded_pair(q, keep);
                    return Some((
                        Self::from_scaled_digits(negative && q != 0, digits, result_scale, keep),
                        warning,
                    ));
                }
                Some(divide_wide(a, divisor, delta, keep as usize))
            } else {
                word_division::<false>(a, b, delta, keep as usize)
            };
            if let Some(d) = digits {
                let result = if d.as_bytes() == b"0" {
                    Self::zero_with_storage(result_scale, keep)
                } else {
                    Self::from_scaled_digits(negative, d, result_scale, keep)
                };
                return Some((result, warning));
            }
            if warning.is_some() {
                let digits =
                    scaled_quotient(&DecimalDigits::from_slice(a), &other.digits, delta as u32);
                return Some((
                    Self::from_normalized(negative, digits, result_scale, keep),
                    warning,
                ));
            }
        }
        let digits = scaled_quotient(&self.digits, &other.digits, shift);
        Some((
            Self::from_normalized(negative, digits, result_scale, storage_scale),
            None,
        ))
    }

    #[inline]
    fn from_normalized(
        negative: bool,
        mut digits: DecimalDigits,
        result_scale: u32,
        storage_scale: u32,
    ) -> Self {
        // A normalized unsigned coefficient needs only fractional padding.
        let negative = negative && digits.as_bytes()[0] != b'0';
        let integer_digits = digits.len().saturating_sub(storage_scale as usize);
        if digits.len() < storage_scale as usize {
            digits.normalize(storage_scale as usize);
        }
        Decimal {
            digits,
            negative,
            integer_digits: integer_digits.min(CODEC_WORD_BUF_LEN * DIGITS_PER_WORD) as u8,
            scale: result_scale,
            storage_scale,
            declared_shape: (0, 0),
            has_declared_shape: false,
            word_tail: 0,
        }
    }

    /// MyDecimal `ToString`, which exposes stored fraction words without the
    /// `resultFrac` presentation rounding used by `String`.
    pub fn storage_string(&self) -> String {
        let mut output = String::new();
        self.write_digits(&mut output, self.word_tail)
            .expect("writing to a string cannot fail");
        output
    }

    fn write_digits(&self, f: &mut impl std::fmt::Write, tail: u8) -> std::fmt::Result {
        if self.storage_scale == 0 && !self.negative {
            return f.write_str(self.digits.as_str());
        }
        let raw = self.digits.as_bytes();
        let (integer, fraction) = raw.split_at(raw.len() - self.storage_scale as usize);
        let fraction = &fraction[..fraction.len() - usize::from(tail)];
        let integer = if integer.is_empty() { b"0" } else { integer };
        // Write the full number at once so String can allocate exactly once.
        // Extra bytes cover the sign, leading zero and decimal point.
        let mut buf = [0; CODEC_WORD_BUF_LEN * DIGITS_PER_WORD + 3];
        if raw.len() <= CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
            buf[0] = b'-';
            let mut end = 1 + integer.len();
            buf[1..end].copy_from_slice(integer);
            if !fraction.is_empty() {
                buf[end] = b'.';
                end += 1;
                buf[end..end + fraction.len()].copy_from_slice(fraction);
                end += fraction.len();
            }
            let start = usize::from(!self.negative);
            return f.write_str(
                std::str::from_utf8(&buf[start..end]).expect("decimal digits are ASCII"),
            );
        }
        // Exact arithmetic also supports coefficients larger than MyDecimal.
        if self.negative {
            f.write_str("-")?;
        }
        f.write_str(std::str::from_utf8(integer).expect("decimal digits are ASCII"))?;
        if !fraction.is_empty() {
            f.write_str(".")?;
            f.write_str(std::str::from_utf8(fraction).expect("decimal digits are ASCII"))?;
        }
        Ok(())
    }

    /// True (rounding) division by a positive integer divisor, to
    /// `target_scale` fractional digits — `AVG`'s `SUM / COUNT`, where MySQL
    /// grows the result scale by the caller's `div_precision_increment`
    /// rather than dividing
    /// exactly. Computes one extra digit of precision via the same unsigned
    /// long division `div_rem` uses, then rounds that spare digit away
    /// (ties away from zero, matching every other decimal-to-integer rounding
    /// rule this crate implements) — unlike `div_rem`, which truncates.
    /// `target_scale` must be `>= self.scale` (always true for `AVG`, which
    /// only grows scale).
    pub fn div_round(&self, divisor: i64, target_scale: u32) -> Decimal {
        let increment = target_scale - self.scale;
        let storage_scale = word_scale(self.storage_scale + increment);
        let quotient = scaled_quotient(
            &self.digits,
            &DecimalDigits::from_unsigned(u128::try_from(divisor).expect("positive divisor")),
            storage_scale - self.storage_scale,
        );
        Decimal::new_with_storage(self.negative, quotient, target_scale, storage_scale)
    }

    /// True (rounding) division by an arbitrary `Decimal` divisor — MySQL's
    /// `/` operator, which (confirmed via `goeval`, not assumed) grows the
    /// result scale by the SAME fixed increment `AVG`'s `div_round` uses
    /// (4), applied past the DIVIDEND's own scale only — the divisor's own
    /// scale never affects the result scale (`5 / 2.5` and `5 / 2` both
    /// land at the dividend's `0 + 4 = 4` fractional digits). `None` for
    /// division by zero (MySQL: `NULL`). Aligns both operands to a common
    /// scale first (the same trick [`Decimal::div_rem`] uses — their digit
    /// strings, read as plain integers, then have the exact same ratio as
    /// the decimal values, since the shared scale cancels), then applies
    /// the identical "one extra digit, then round it away" technique
    /// `div_round` uses, generalized to a `Decimal` (not just an `i64`)
    /// divisor. Sign follows the standard XOR rule, same as every other
    /// decimal operator.
    pub fn true_div(&self, other: &Decimal, target_scale: u32) -> Option<Decimal> {
        self.true_div_with_warning(other, target_scale)
            .map(|(value, _)| value)
    }

    /// MySQL `/` division with the fixed-word disposition retained beside the
    /// quotient. `None` means division by zero.
    pub fn true_div_with_warning(
        &self,
        other: &Decimal,
        target_scale: u32,
    ) -> Option<(Decimal, Option<DecimalCodecWarning>)> {
        self.div_mysql_with_warning(other, target_scale.saturating_sub(self.scale))
    }

    /// Rounds to the nearest integer, ties away from zero — MySQL's
    /// decimal-to-integer conversion rule for bitwise/shift operators (which
    /// operate on integers, not decimals). `None` on overflow past `i64`.
    pub fn round_to_i64(&self) -> Option<i64> {
        let split = self.digits.len() - self.storage_scale as usize;
        let int_part = if split == 0 {
            "0"
        } else {
            &self.digits[..split]
        };
        // The negative signed limit has magnitude i64::MAX + 1. Parse the
        // magnitude unsigned, then check the signed range after rounding.
        let mut magnitude: u64 = int_part.parse().ok()?;
        if self.storage_scale != 0 && self.digits.as_bytes()[split] >= b'5' {
            magnitude = magnitude.checked_add(1)?;
        }
        if self.negative && magnitude == i64::MIN.unsigned_abs() {
            return Some(i64::MIN);
        }
        let magnitude = i64::try_from(magnitude).ok()?;
        Some(if self.negative { -magnitude } else { magnitude })
    }

    /// Source `MyDecimal.ToInt`: truncates toward zero and reports a non-zero
    /// discarded fraction separately from overflow.
    #[inline]
    pub fn to_i64_trunc(&self) -> (i64, Option<DecimalIntegerWarning>) {
        let raw = self.digits.as_bytes();
        let (integer, fraction) = raw.split_at(raw.len() - self.storage_scale as usize);
        let magnitude = if integer.len() <= 18 {
            short_coefficient(integer)
        } else {
            let limit = if self.negative { i64::MIN } else { i64::MAX };
            if integer.len() > 19 {
                return (limit, Some(DecimalIntegerWarning::Overflow));
            }
            let v = u64::from(integer[0] - b'0') * 1_000_000_000_000_000_000
                + short_coefficient(&integer[1..]);
            if v > limit.unsigned_abs() {
                return (limit, Some(DecimalIntegerWarning::Overflow));
            }
            v
        };
        let value = if self.negative {
            magnitude.wrapping_neg()
        } else {
            magnitude
        };
        (
            value as i64,
            (significant_digits(fraction) != 0).then_some(DecimalIntegerWarning::Truncated),
        )
    }

    /// Source `MyDecimal.ToUint`: truncates toward zero, rejects negatives,
    /// and saturates positive overflow.
    #[inline]
    pub fn to_u64_trunc(&self) -> (u64, Option<DecimalIntegerWarning>) {
        if self.negative {
            return (0, Some(DecimalIntegerWarning::Overflow));
        }
        let raw = self.digits.as_bytes();
        let (integer, fraction) = raw.split_at(raw.len() - self.storage_scale as usize);
        let value = if integer.len() <= 18 {
            short_coefficient(integer)
        } else {
            // The integer has no leading zeros. Compare against the exact
            // boundary before accumulating its last two base-1e9 words.
            if integer.len() > 20
                || (integer.len() == 20 && integer > b"18446744073709551615".as_slice())
            {
                return (u64::MAX, Some(DecimalIntegerWarning::Overflow));
            }
            let (high, low) = integer.split_at(integer.len() - 18);
            crate::mydecimal::parse_decimal_group(high) as u64 * 1_000_000_000_000_000_000
                + short_coefficient(low)
        };
        (
            value,
            (significant_digits(fraction) != 0).then_some(DecimalIntegerWarning::Truncated),
        )
    }

    /// Like [`Decimal::round_to_i64`], but CLAMPS to `i64::MIN`/`MAX`
    /// instead of failing on overflow — `CAST(... AS SIGNED)`'s own rule
    /// (confirmed via `goeval`: `CAST(1e300 AS SIGNED)` is
    /// `9223372036854775807`, a genuine saturating clamp, not the hard
    /// `ErrOverflow` `~x`'s own bitwise conversion raises — MySQL's
    /// "truncate as warning" `SQL_MODE` downgrades the overflow to a
    /// clamp-and-warn for an explicit `CAST`, unlike an implicit bitwise
    /// coercion).
    pub fn round_to_i64_saturating(&self) -> i64 {
        self.round_to_i64()
            .unwrap_or(if self.negative { i64::MIN } else { i64::MAX })
    }

    /// `CAST(... AS UNSIGNED)`'s decimal rule: round half away from zero to an
    /// integer (Go `ModeHalfUp`, matching [`Decimal::round_to_i64`]), then Go
    /// `MyDecimal.ToUint`. A negative value is `ToUint`'s `ErrOverflow`, which
    /// the cast reports as `0`; a magnitude past `u64::MAX` saturates to
    /// `u64::MAX` (Go `ToUint` returns `MaxUint64` on positive overflow). Unlike
    /// routing through the `i64` path, this preserves values in
    /// `(i64::MAX, u64::MAX]` — the upper half of an `UNSIGNED BIGINT`.
    #[must_use]
    pub fn round_to_u64_saturating(&self) -> u64 {
        match self.rounded_magnitude_u64() {
            // A negative magnitude that does not round to zero is ToUint's
            // ErrOverflow, which the cast turns into 0; zero and positive
            // magnitudes pass through unchanged.
            Some(magnitude) => {
                if self.negative && magnitude != 0 {
                    0
                } else {
                    magnitude
                }
            }
            // Magnitude beyond u64::MAX: positive saturates to MaxUint64, a
            // negative overflow is still ErrOverflow -> 0.
            None => {
                if self.negative {
                    0
                } else {
                    u64::MAX
                }
            }
        }
    }

    /// The half-up rounded integer magnitude ignoring sign, `None` when it
    /// exceeds `u64::MAX`. The magnitude step of [`Decimal::round_to_i64`]
    /// parsed into `u64` so an `UNSIGNED` cast keeps the full range.
    fn rounded_magnitude_u64(&self) -> Option<u64> {
        if self.storage_scale == 0 {
            return self.digits.parse::<u64>().ok();
        }
        let split = self.digits.len() - self.storage_scale as usize;
        let int_part = if split == 0 {
            "0"
        } else {
            &self.digits[..split]
        };
        let round_up = self.digits.as_bytes()[split] >= b'5';
        let magnitude: u64 = int_part.parse().ok()?;
        if round_up {
            magnitude.checked_add(1)
        } else {
            Some(magnitude)
        }
    }

    /// `CAST`/`CONVERT`'s own `DECIMAL(flen, scale)` target: rounds to
    /// `scale` fractional digits (ties away from zero, same as
    /// [`Decimal::round_to_scale`]), then clamps the MAGNITUDE to the
    /// largest value representable in `flen` total digits — confirmed via
    /// `goeval`: `CAST(123456 AS DECIMAL(5,2))` is `999.99`, not an error
    /// or a silently-oversized result. `flen == 0` means unspecified (no
    /// magnitude clamp at all — see `tidb_ast::CastType::Decimal`'s own
    /// doc for why); `flen <= scale` (a malformed target nobody writes
    /// intentionally — real MySQL itself errors constructing it) is
    /// treated as "zero digits of integer part allowed", clamping any
    /// nonzero magnitude straight to the all-`9`s value rather than
    /// underflowing `flen - scale` — a deliberately narrow, not fully
    /// MySQL-faithful, fallback for a degenerate case, not a realistic
    /// query.
    pub fn cast_to_precision(&self, flen: u32, scale: u32) -> Decimal {
        let rounded = self.round_to_scale(scale as i32);
        if flen == 0 {
            return rounded;
        }
        let int_digits = rounded.digits.len() as u32 - rounded.scale;
        let max_int_digits = flen.saturating_sub(scale);
        if int_digits > max_int_digits {
            return Decimal::new(rounded.negative, "9".repeat(flen as usize), scale);
        }
        rounded
    }

    /// Converts to the nearest `f64` — MySQL's implicit `DECIMAL`-to-
    /// `FLOAT`/`DOUBLE` promotion rule when a `Decimal` operand meets a
    /// `Float` one. Lossy for precision beyond `f64`'s ~15-17 significant
    /// digits, same as MySQL's own conversion.
    pub fn to_f64(&self) -> f64 {
        use crate::mydecimal::{add_float_word, parse_decimal_group};

        const POWERS_OF_TEN: [f64; 19] = [
            1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18,
        ];

        if self.scale > self.storage_scale {
            if let Ok(packed) = self.to_my_decimal() {
                return packed.to_float64().0;
            }
            return self.round_to_scale(self.scale as i32).to_f64();
        }
        let scale = self.scale as usize;
        let hidden = self.scale != self.storage_scale;
        let signed = |magnitude: f64| if self.negative { -magnitude } else { magnitude };
        // For short decimals Go sums the stored base-1e9 words and then
        // rounds in binary64. Rounding the displayed decimal first changes
        // halfway cases and the sign of results that round to zero.
        if let DecimalDigits::Inline { data, len } = &self.digits {
            if *len <= 12 {
                let split = INLINE_DECIMAL_DIGITS - DIGITS_PER_WORD;
                let high = parse_decimal_group(&data[split - 3..split]);
                let word = parse_decimal_group(&data[split..]);
                let unit = POWERS_OF_TEN[scale];
                if !hidden {
                    let coefficient = i64::from(high) * 1_000_000_000 + i64::from(word);
                    return signed(coefficient as f64 / unit);
                }
                if self.storage_scale == DIGITS_PER_WORD as u32 && self.integer_digits <= 3 {
                    let value = add_float_word(f64::from(high), f64::from(word), 1e-9);
                    return signed((value * unit).round() / unit);
                }
            }
        }
        let digits = self.digits.as_bytes();
        let split = digits.len() - self.storage_scale as usize;
        if hidden
            && digits.len() <= 12
            && usize::from(self.integer_digits) + self.storage_scale as usize <= 12
        {
            let packed = self.to_my_decimal().expect("short decimal fits MyDecimal");
            return packed.to_float64().0;
        }

        let visible = &digits[..split + scale];
        let round_up = digits.get(visible.len()).is_some_and(|&d| d >= b'5');
        if visible.len() <= 18 {
            let coefficient = short_coefficient(visible) + u64::from(round_up);
            if hidden && coefficient == 0 {
                return 0.0;
            }
            // An integer cast rounds once. For a fraction, dividing two
            // exactly representable integers gives the correctly rounded f64.
            if scale == 0 {
                return signed(coefficient as f64);
            }
            if coefficient <= 1 << 53 {
                return signed(coefficient as f64 / POWERS_OF_TEN[scale]);
            }
        }
        if hidden && !round_up && visible.iter().all(|&d| d == b'0') {
            return 0.0;
        }
        signed(parse_visible_float(visible, scale, round_up))
    }

    /// The EXACT mathematical ceiling (`ceiling: true`) or floor
    /// (`false`), as a new `Decimal` at scale 0 — computed on the digit
    /// string directly (not via `f64`), so it's exact for arbitrary
    /// precision (unlike `round_to_i64`, this never loses precision to
    /// `i64`'s own range — `CEIL`/`FLOOR`'s own `i64`-fitting check, if
    /// any, is the CALLER's job, matching real MySQL: `CEIL`/`FLOOR`
    /// return `BIGINT` when the exact result fits, else `DECIMAL`,
    /// confirmed via `goeval`, not assumed). `CEIL` rounds toward
    /// positive infinity, `FLOOR` toward negative infinity (confirmed via
    /// `goeval`: `CEIL(-3.14)` is `-3`, `FLOOR(-3.14)` is `-4` — the
    /// magnitude rounds up in the OPPOSITE direction from the value's own
    /// sign, i.e. `CEIL` truncates a negative value's magnitude while
    /// `FLOOR` rounds it up, and vice versa for a positive value).
    #[inline]
    pub fn ceil_floor(&self, ceiling: bool) -> Decimal {
        let mode = if ceiling != self.negative {
            RoundMode::Ceiling
        } else {
            RoundMode::Truncate
        };
        self.round_with_mode(0, mode)
    }

    /// Rounds to `target_scale` fractional digits, ties away from zero
    /// (`ModeHalfUp` — MySQL's default rounding mode) — the general form of
    /// [`Decimal::round_to_i64`] (always scale 0) and [`Decimal::ceil_floor`]
    /// (always scale 0, never a caller-chosen target), used by
    /// `ROUND(decimal, frac)`. `target_scale` may be negative (rounding into
    /// the integer part, e.g. `ROUND(12345, -2)` is `12300`) or exceed
    /// `self.scale` (grows the fractional part with exact zero digits, no
    /// rounding). The caller clamps `target_scale` to MySQL's `DECIMAL` max
    /// scale (30) before calling, matching real MySQL (confirmed by reading
    /// `calculateDecimal4RoundAndTruncate` in `builtin_math.go`, not
    /// assumed): `ROUND(3.14159, 100)` does not grow to 100 fractional
    /// digits.
    #[inline]
    pub fn round_to_scale(&self, target_scale: i32) -> Decimal {
        self.round_with_mode(target_scale, RoundMode::HalfUp)
    }

    /// Ports `MyDecimal.Round(..., ModeCeiling)` exactly.
    ///
    /// Despite its name, the source mode is not mathematical ceiling: its
    /// current behavior rounds a non-zero discarded magnitude away from zero
    /// for both signs. This is distinct from [`Self::ceil_floor`], which owns
    /// SQL `CEIL`/`FLOOR` semantics.
    #[inline]
    pub fn round_ceiling_to_scale(&self, target_scale: i32) -> Decimal {
        self.round_with_mode(target_scale, RoundMode::Ceiling)
    }

    /// Truncates (never rounds) to `target_scale` fractional digits
    /// (`ModeTruncate`), used by `TRUNCATE(decimal, frac)`. Same shape as
    /// [`Decimal::round_to_scale`] but the digit immediately past the cut is
    /// always dropped rather than inspected.
    #[inline]
    pub fn truncate_to_scale(&self, target_scale: i32) -> Decimal {
        self.round_with_mode(target_scale, RoundMode::Truncate)
    }

    /// Fits this value into a `DECIMAL(precision, scale)` column: rounds to
    /// `scale` fractional digits, then checks the rounded value has at most
    /// `precision - scale` significant integer digits. Returns the rounded
    /// value if it fits, `None` if the integer part overflows. Real
    /// MySQL/TiDB rounds FIRST, so a value that only overflows AFTER
    /// rounding is rejected — `99.995` rounds to `100.00`, which overflows
    /// `DECIMAL(4,2)` (confirmed via `gorun`), while `99.994` rounds to
    /// `99.99` and fits. A value below 1 has zero significant integer
    /// digits (`0.50` fits `DECIMAL(4,2)` — the placeholder leading `0`
    /// doesn't count). Used by `tidb_exec`'s column-width validation on
    /// `INSERT`/`UPDATE`.
    pub fn fit_precision_scale(&self, precision: u32, scale: u32) -> Option<Decimal> {
        let int_budget = precision.checked_sub(scale)?;
        let rounded = self.round_to_scale(scale as i32);
        let int_len = rounded.digits.len() - rounded.scale as usize;
        let significant_int = rounded.digits[..int_len].trim_start_matches('0').len();
        (significant_int as u32 <= int_budget).then_some(rounded)
    }

    #[inline]
    fn round_with_mode(&self, target_scale: i32, mode: RoundMode) -> Decimal {
        let scale = target_scale.max(0) as u32;
        let raw = self.digits.as_bytes();
        let integer = raw.len() - self.storage_scale as usize;
        let len = integer + scale as usize;
        if target_scale >= 0 && scale >= self.storage_scale {
            let negative = self.negative && (raw[0] != b'0' || significant_digits(raw) != 0);
            let digits = match &self.digits {
                DecimalDigits::Inline { data, len: old } if len == usize::from(*old) => {
                    DecimalDigits::Inline {
                        data: *data,
                        len: *old,
                    }
                }
                _ if raw == b"0" => DecimalDigits::zero(scale.max(1) as usize),
                DecimalDigits::Inline { data, .. }
                    if raw.len() <= 8 && len - raw.len() <= INLINE_DECIMAL_DIGITS - 8 =>
                {
                    let end = INLINE_DECIMAL_DIGITS - (len - raw.len());
                    let mut out = [b'0'; INLINE_DECIMAL_DIGITS];
                    out[end - 8..end].copy_from_slice(&data[INLINE_DECIMAL_DIGITS - 8..]);
                    DecimalDigits::Inline {
                        data: out,
                        len: len as u8,
                    }
                }
                _ => DecimalDigits::padded_prefix(raw, 0, None, len),
            };
            return Self::from_scaled_digits(negative, digits, scale, scale);
        }
        let cut = integer as i64 + i64::from(target_scale);
        if cut < 0 {
            return Self::zero_with_storage(0, 0);
        }
        let cut = cut as usize;
        // Go checks every discarded word for ceiling only at nonnegative
        // word boundaries. Its other ceiling path checks just the next digit.
        let increment = match mode {
            RoundMode::Truncate => false,
            RoundMode::HalfUp => raw[cut] >= b'5',
            RoundMode::Ceiling
                if target_scale >= 0 && target_scale % DIGITS_PER_WORD as i32 == 0 =>
            {
                significant_digits(&raw[cut..]) != 0
            }
            RoundMode::Ceiling => raw[cut] != b'0',
        };
        // Inline digits are left padded with ASCII zeros. A short retained
        // coefficient can move in one word, including its padding.
        if let DecimalDigits::Inline { data, .. } = &self.digits {
            if cut == len && cut <= 8 && raw.len() - cut <= INLINE_DECIMAL_DIGITS - 8 {
                let end = INLINE_DECIMAL_DIGITS - (raw.len() - cut);
                let mut word = u64::from_be_bytes(data[end - 8..end].try_into().unwrap());
                if !increment || word as u8 != b'9' {
                    word += u64::from(increment);
                    let negative = self.negative && word != u64::from_be_bytes(*b"00000000");
                    let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
                    data[INLINE_DECIMAL_DIGITS - 8..].copy_from_slice(&word.to_be_bytes());
                    let digits = DecimalDigits::Inline {
                        data,
                        len: len.max(1) as u8,
                    };
                    return Self::from_scaled_digits(negative, digits, scale, scale);
                }
            }
        }
        let prefix = &raw[..cut];
        let (negative, digits) = if increment {
            let digits = if let Some(i) = last_non_nine(prefix) {
                DecimalDigits::padded_prefix(&prefix[..i], 0, Some(raw[i] + 1), len)
            } else {
                DecimalDigits::padded_prefix(b"1", 0, None, len + 1)
            };
            (self.negative, digits)
        } else if prefix.is_empty() {
            return Self::zero_with_storage(scale, scale);
        } else {
            let negative = self.negative && (prefix[0] != b'0' || significant_digits(prefix) != 0);
            (negative, DecimalDigits::padded_prefix(prefix, 0, None, len))
        };
        Self::from_scaled_digits(negative, digits, scale, scale)
    }
}

// Up to 18 digits fit in u64 and consist of at most two base-1e9 groups.
#[inline]
fn short_coefficient(digits: &[u8]) -> u64 {
    use crate::mydecimal::parse_decimal_group;

    if digits.len() <= DIGITS_PER_WORD {
        parse_decimal_group(digits) as u64
    } else {
        let (hi, lo) = digits.split_at(digits.len() - DIGITS_PER_WORD);
        parse_decimal_group(hi) as u64 * 1_000_000_000 + parse_decimal_group(lo) as u64
    }
}

// Convert once with the standard parser when the scaled coefficient cannot
// be converted by a single exact division.
fn parse_visible_float(visible: &[u8], scale: usize, round_up: bool) -> f64 {
    let float = if scale == 0 && !round_up {
        std::str::from_utf8(visible)
            .expect("decimal digits are ASCII")
            .parse()
    } else {
        // The standard parser handles midpoints and coefficients wider
        // than a binary64 mantissa. One inline buffer fits a Go decimal.
        let mut text = SmallVec::<[u8; 96]>::from_slice(visible);
        if round_up {
            if let Some(i) = last_non_nine(&text) {
                text[i] += 1;
                text[i + 1..].fill(b'0');
            } else {
                text.fill(b'0');
                text.insert(0, b'1');
            }
        }
        if scale != 0 {
            text.insert(text.len() - scale, b'.');
        }
        std::str::from_utf8(&text)
            .expect("decimal digits are ASCII")
            .parse()
    };
    float.expect("decimal coefficient is valid float syntax")
}

#[inline]
fn single_product(a: &[u8; INLINE_DECIMAL_DIGITS], b: &[u8; INLINE_DECIMAL_DIGITS]) -> u64 {
    let word = |v: &[u8; INLINE_DECIMAL_DIGITS]| {
        crate::mydecimal::parse_decimal_group(v.last_chunk::<DIGITS_PER_WORD>().unwrap()) as u64
    };
    word(a) * word(b)
}

/// Handle a zero coefficient or a power of ten without word multiplication.
/// Keep the full nonzero flag even for digits below the stored guard word.
#[inline]
fn power_product(
    long: &DecimalDigits,
    short: &DecimalDigits,
    kept: usize,
    discard: usize,
) -> Option<(DecimalDigits, bool)> {
    let v = short.as_bytes();
    if v[0] > b'1' || v[v.len() - 1] > b'1' {
        return None;
    }
    let factor = trimmed_coefficient(v);
    if factor.is_empty() {
        return Some((DecimalDigits::zero(kept.max(1)), false));
    }
    let shift = power_shift(factor)?;
    let digits = trimmed_coefficient(long.as_bytes());
    if digits.is_empty() {
        return Some((DecimalDigits::zero(kept.max(1)), false));
    }
    let size = (digits.len() + shift).saturating_sub(discard);
    let len = size.max(kept).max(1);
    if shift == discard && len == long.len() {
        return Some((long.clone(), true));
    }
    if let DecimalDigits::Inline { data, .. } = long {
        if len <= INLINE_DECIMAL_DIGITS && discard <= shift {
            // Move a fixed-width window across the coefficient and zero padding.
            let mut window = [b'0'; 2 * INLINE_DECIMAL_DIGITS];
            window[..INLINE_DECIMAL_DIGITS].copy_from_slice(data);
            let data = *window[shift - discard..].first_chunk().unwrap();
            return Some((
                DecimalDigits::Inline {
                    data,
                    len: len as u8,
                },
                true,
            ));
        }
    }
    Some((shifted_coefficient(digits, size, len, kept), true))
}

#[inline]
fn power_shift(factor: &[u8]) -> Option<usize> {
    (factor.first() == Some(&b'1') && significant_digits(factor) == 1).then(|| factor.len() - 1)
}

#[inline]
fn shifted_coefficient(digits: &[u8], size: usize, len: usize, kept: usize) -> DecimalDigits {
    let mut buf = [b'0'; COEFFICIENT_CAPACITY];
    let n = size.min(digits.len());
    if size > INLINE_DECIMAL_DIGITS && (COPY_HALF..=2 * COPY_HALF).contains(&n) {
        // The remaining bytes are the zeros introduced by the shift.
        copy_wide_coefficient(&mut buf[..n], &digits[..n]);
        return DecimalDigits::Wide(buf[..size].into());
    }
    buf[COEFFICIENT_CAPACITY - size..][..n].copy_from_slice(&digits[..n]);
    DecimalDigits::from_padded_buffer(&buf, len, kept as u32)
}

// At most 81 digits fit in the product. Rounding the two coefficients
// to full words separately needs at most ten groups.
fn multiply_padded<'a>(
    mut a: &'a [u8],
    mut b: &'a [u8],
    padding: usize,
    storage: usize,
) -> (DecimalDigits, bool) {
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let width = a.len() + padding;
    let len = width + b.len();
    let mut left = [b'0'; 81];
    let mut right = [b'0'; 45];
    left[81 - width..81 - padding].copy_from_slice(a);
    right[45 - b.len()..].copy_from_slice(b);
    match digits_to_words(width) {
        0..=5 => multiply_groups::<5, 5>(&left, &right, len, storage),
        6 => multiply_groups::<6, 4>(&left, &right, len, storage),
        7 => multiply_groups::<7, 3>(&left, &right, len, storage),
        8 => multiply_groups::<8, 2>(&left, &right, len, storage),
        _ => multiply_groups::<9, 1>(&left, &right, len, storage),
    }
}

/// Multiply groups of nine digits. Each column accumulates at most five
/// products less than 10^18, so a u64 holds the sum and its incoming carry.
#[inline]
fn multiply_groups<const L: usize, const R: usize>(
    left: &[u8],
    right: &[u8],
    len: usize,
    scale: usize,
) -> (DecimalDigits, bool) {
    const BASE: u64 = 1_000_000_000;
    #[inline]
    fn words<const N: usize>(digits: &[u8]) -> [u64; N] {
        std::array::from_fn(|i| {
            let end = digits.len() - i * DIGITS_PER_WORD;
            crate::mydecimal::parse_decimal_group(&digits[end - DIGITS_PER_WORD..end]) as u64
        })
    }
    let a = words::<L>(left);
    let b = words::<R>(right);
    // One more group than the result capacity handles partial words
    // on both operands. High unused positions are leading zeros.
    const GROUPS: usize = CODEC_WORD_BUF_LEN + 1;
    let mut sums = [0u64; GROUPS];
    for (i, x) in a.into_iter().enumerate() {
        for (j, y) in b.into_iter().enumerate() {
            sums[i + j] += x * y;
        }
    }
    #[inline]
    fn write_words(data: &mut [u8], sums: &[u64], mut carry: u64) {
        for (digits, sum) in data.rchunks_exact_mut(DIGITS_PER_WORD).zip(sums) {
            let word = sum + carry;
            carry = word / BASE;
            codec::write_word_digits((word % BASE) as u32, digits.try_into().unwrap());
        }
    }
    // A nine-word fraction keeps four complete high words and the sign.
    const DISCARDED: usize = CODEC_WORD_BUF_LEN - PRODUCT_WORD_SCALE / DIGITS_PER_WORD;
    if L + R >= CODEC_WORD_BUF_LEN && scale == CODEC_WORD_BUF_LEN * DIGITS_PER_WORD {
        debug_assert_eq!(len, scale);
        let mut carry = 0;
        for sum in &sums[..DISCARDED] {
            carry = (sum + carry) / BASE;
        }
        let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
        write_words(&mut data, &sums[DISCARDED..CODEC_WORD_BUF_LEN], carry);
        return (
            DecimalDigits::Inline {
                data,
                len: PRODUCT_WORD_SCALE as u8,
            },
            sums.iter().any(|&sum| sum != 0),
        );
    }
    // Leave enough leading padding for an inline copy after removing
    // fractional digits beyond Go's guard digit.
    const PAD: usize = INLINE_DECIMAL_DIGITS - PRODUCT_WORD_SCALE;
    let mut buffer = [b'0'; GROUPS * DIGITS_PER_WORD + PAD];
    let data = &mut buffer[..((L + R) * DIGITS_PER_WORD + PAD).max(INLINE_DECIMAL_DIGITS)];
    write_words(data, &sums[..L + R], 0);
    debug_assert!(len <= (L + R) * DIGITS_PER_WORD);
    // Only leading integer zeros affect the stored width. A tiny
    // fraction can have dozens of initial zeros which must be retained.
    let integer_end = data.len() - scale;
    let mut start = data.len() - len;
    while start < integer_end && data[start] == b'0' {
        start += 1;
    }
    let nonzero = start < integer_end || sums[..L + R - 1].iter().any(|&sum| sum != 0);
    let data = &data[..data.len() - scale.saturating_sub(PRODUCT_WORD_SCALE)];
    let len = (data.len() - start).max(1);
    let digits =
        if (L + R) * DIGITS_PER_WORD <= INLINE_DECIMAL_DIGITS || len <= INLINE_DECIMAL_DIGITS {
            DecimalDigits::Inline {
                data: *data.last_chunk().unwrap(),
                len: len as u8,
            }
        } else {
            DecimalDigits::Wide(data[data.len() - len..].into())
        };
    (digits, nonzero)
}

const COPY_HALF: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD / 2;

/// Two fixed-size copies, possibly overlapping, cover 40 through 80 digits.
#[inline]
fn copy_wide_coefficient(dest: &mut [u8], input: &[u8]) {
    let tail = input.len() - COPY_HALF;
    dest[..COPY_HALF].copy_from_slice(&input[..COPY_HALF]);
    dest[tail..].copy_from_slice(&input[tail..]);
}

#[inline]
fn wide_product_input(input: &[u8]) -> [u8; COEFFICIENT_CAPACITY.next_multiple_of(8)] {
    const N: usize = COEFFICIENT_CAPACITY.next_multiple_of(8);
    let mut data = [b'0'; N];
    copy_wide_coefficient(&mut data[N - input.len()..], input);
    data
}

/// Multiply a zero-padded, nonzero coefficient by a digit in 2..=9.
/// There is room for one leading digit. The width can grow by at most one.
#[inline(always)]
fn small_multiple<const N: usize>(
    input: &[u8; N],
    width: usize,
    scale: usize,
    factor: u8,
) -> DecimalDigits {
    // For each digit d in 0..=9, (d * m + b) >> 4 equals d * factor / 10.
    // The intermediate fits in a byte, so all eight tens can be computed
    // together without carrying between bytes.
    const TENS: [(u8, u8); 8] = [
        (3, 1),
        (5, 0),
        (6, 2),
        (8, 0),
        (9, 3),
        (11, 0),
        (13, 0),
        (15, 0),
    ];
    let (m, b) = TENS[usize::from(factor - 2)];
    let bias = u64::from(b) * 0x0101_0101_0101_0101;
    let mut digits = [b'0'; N];
    let mut carry = 0;
    for i in 0..N.div_ceil(8) {
        let end = N - i * 8;
        const MASK: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let d = decimal_block(input, end as isize) & MASK;
        let tens = ((d * u64::from(m) + bias) >> 4) & MASK;
        let units = d * u64::from(factor) - tens * 10;
        // Shift the tens one digit left. Biasing each byte by 256 - 10
        // lets native addition propagate decimal carries across the block.
        let (sum, overflow) = (units + 0xf6f6_f6f6_f6f6_f6f6).overflowing_add((tens << 8) | carry);
        carry = (tens >> 56) + u64::from(overflow);
        let count = end.min(8);
        digits[end - count..end].copy_from_slice(&ascii_sum(sum).to_be_bytes()[8 - count..]);
    }
    let len = (width + usize::from(digits[N - width - 1] != b'0')).max(scale);
    if N == INLINE_DECIMAL_DIGITS || len <= INLINE_DECIMAL_DIGITS {
        DecimalDigits::Inline {
            data: *digits.last_chunk().unwrap(),
            len: len as u8,
        }
    } else {
        DecimalDigits::Wide(digits[N - len..].into())
    }
}

#[inline]
fn combine_block(a: u64, b: u64, difference: bool, carry: &mut bool) -> u64 {
    // Each ASCII digit has a bias of 48. Add another 150 for a
    // combined bias of 246, so each byte carries at ten. Subtraction
    // starts with carry set and uses the ordinary two's complement.
    let b = if difference {
        !b
    } else {
        b + 0x9696_9696_9696_9696
    };
    let (sum, overflow) = a.carrying_add(b, *carry);
    *carry = overflow;
    ascii_sum(sum)
}

#[inline]
fn ascii_sum(sum: u64) -> u64 {
    // Bytes are either 0..9 or 246..255. The latter have both high
    // bits set and their low nibble exceeds the decimal digit by six.
    let excess = (sum >> 5) & 0x0606_0606_0606_0606;
    ((sum & 0x0f0f_0f0f_0f0f_0f0f) - excess) | 0x3030_3030_3030_3030
}

/// Read eight ASCII digits ending at `end`, padding either side with zeros.
#[inline]
fn decimal_block(digits: &[u8], end: isize) -> u64 {
    if end >= 8 && end as usize <= digits.len() {
        return u64::from_be_bytes(digits[end as usize - 8..end as usize].try_into().unwrap());
    }
    // A partial block of a long coefficient can be padded in a register.
    const ZERO: u64 = u64::from_be_bytes(*b"00000000");
    if end <= 0 || end - 8 >= digits.len() as isize {
        return ZERO;
    }
    if digits.len() >= 8 {
        if end < 8 {
            let head = u64::from_be_bytes(*digits.first_chunk().unwrap()) ^ ZERO;
            return ZERO ^ (head >> ((8 - end) * 8));
        }
        let tail = u64::from_be_bytes(*digits.last_chunk().unwrap()) ^ ZERO;
        return ZERO ^ (tail << ((end as usize - digits.len()) * 8));
    }
    let mut block = [b'0'; 8];
    let start = (end - 8).max(0) as usize;
    let stop = (end.max(0) as usize).min(digits.len());
    if stop > start {
        let offset = (8 - end).max(0) as usize;
        block[offset..offset + stop - start].copy_from_slice(&digits[start..stop]);
    }
    u64::from_be_bytes(block)
}

/// Integer allocation in Go doDivMod, after skipping leading zeroes.
fn division_integer_words(left: &[u8], ls: u32, right: &[u8], rs: u32) -> usize {
    let diff = left.len() as isize - ls as isize - (right.len() as isize - rs as isize);
    // One extra digit affects the word count only at a word boundary.
    if diff < 0 || diff % DIGITS_PER_WORD as isize != 0 {
        return digits_to_words(diff.max(0) as usize);
    }
    let leading = |digits: &[u8], scale: u32| {
        let integer = digits.len() as isize - scale as isize;
        let width = (integer - 1).rem_euclid(DIGITS_PER_WORD as isize) as usize + 1;
        let n = width.min(digits.len());
        crate::mydecimal::parse_decimal_group(&digits[..n]) * CODEC_POWERS10[width - n]
    };
    digits_to_words(diff as usize + usize::from(leading(left, ls) >= leading(right, rs)))
}

/// Combine a nonzero integer with a pure fraction after the word limit
/// has been applied. No two input digits occupy the same position.
fn split_sum(integer: &[u8], fraction: &[u8], difference: bool) -> DecimalDigits {
    const N: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
    let mut buf = [b'0'; N];
    let mut len = integer.len() + fraction.len();
    let (whole, part) = buf[N - len..].split_at_mut(integer.len());
    whole.copy_from_slice(integer);
    if !difference {
        part.copy_from_slice(fraction);
    } else {
        // A nonzero fraction borrows one unit. Take its ten's complement,
        // leaving trailing zeros unchanged.
        let end = significant_digits(fraction);
        if end != 0 {
            for (out, &digit) in part[..end].iter_mut().zip(fraction) {
                *out = b'9' + b'0' - digit;
            }
            part[end - 1] += 1;
            let last = significant_digits(integer) - 1;
            whole[last] -= 1;
            whole[last + 1..].fill(b'9');
            len -= usize::from(whole[0] == b'0');
        }
    }
    if len <= INLINE_DECIMAL_DIGITS {
        DecimalDigits::Inline {
            data: *buf.last_chunk().unwrap(),
            len: len as u8,
        }
    } else {
        DecimalDigits::Wide(buf[N - len..].into())
    }
}

/// Go doAdd reserves room for carry from the leading base-1e9 word.
fn addition_integer_words(left: &Decimal, right: &Decimal) -> usize {
    let a = left.digits.as_bytes();
    let b = right.digits.as_bytes();
    let left_width = a.len() - left.storage_scale as usize;
    let right_width = b.len() - right.storage_scale as usize;
    let width = left_width.max(right_width);
    // Without integer digits, Go tests the first fractional word instead.
    // A single integer digit can also be a placeholder for zero.
    if width != 1 {
        let reserved = usize::from(left.integer_digits.max(right.integer_digits));
        let words = digits_to_words(width.max(reserved));
        // A partial or reserved leading word cannot carry. With a full
        // leading word, the two first digits often decide the carry check.
        if !width.is_multiple_of(DIGITS_PER_WORD) || reserved > width {
            return words;
        }
        // The fraction contributes no integer word. Only a leading
        // 999999999 in the other operand can reserve a carry.
        if width != 0 && (right_width == 0 || left_width == 0) {
            let head = if left_width == 0 { b } else { a };
            return words + usize::from(head.starts_with(b"999999999"));
        }
        let first = a[0] + b[0] - 2 * b'0';
        if first < 9 {
            return words;
        }
        if first > 9 && left_width == right_width {
            return words + 1;
        }
    }
    let leading = |d: &Decimal| {
        let digits = d.digits.as_bytes();
        let integer = digits.len() - d.storage_scale as usize;
        let words = digits_to_words(usize::from(d.integer_digits));
        if words > digits_to_words(integer) || (words == 0 && d.storage_scale == 0) {
            (words, 0)
        } else if integer == 0 {
            let n = digits.len().min(DIGITS_PER_WORD);
            (
                0,
                crate::mydecimal::parse_decimal_group(&digits[..n])
                    * CODEC_POWERS10[DIGITS_PER_WORD - n],
            )
        } else {
            let n = (integer - 1) % DIGITS_PER_WORD + 1;
            (
                digits_to_words(integer),
                crate::mydecimal::parse_decimal_group(&digits[..n]),
            )
        }
    };
    let (a, x) = leading(left);
    let (b, y) = leading(right);
    let head = match a.cmp(&b) {
        Ordering::Greater => x,
        Ordering::Less => y,
        Ordering::Equal => x + y,
    };
    a.max(b) + usize::from(head >= CODEC_POWERS10[DIGITS_PER_WORD] - 1)
}

impl std::fmt::Display for Decimal {
    /// The canonical string form (MyDecimal's `String()`): the sign (omitted
    /// for zero), then the digits with the decimal point inserted `scale`
    /// places from the right — omitted entirely when `scale == 0`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // MyDecimal retains full base-1e9 storage words, then rounds to its
        // declared `resultFrac` when it becomes a SQL value. Keep that
        // presentation rounding out of the stored payload: an enclosing AVG
        // must still consume the hidden digits.
        if self.storage_scale != self.scale {
            let mut scale = self.scale;
            if self.storage_scale < scale {
                // MyDecimal.String grows the scale only as far as the
                // remaining fractional words allow.
                let words = digits_to_words(usize::from(self.integer_digits));
                scale = scale.min(((CODEC_WORD_BUF_LEN - words) * DIGITS_PER_WORD) as u32);
            }
            return self.round_to_scale(scale as i32).write_digits(f, 0);
        }
        self.write_digits(f, 0)
    }
}

impl PartialEq for Decimal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Decimal {}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Decimal {
    /// Value-based order, ignoring scale (`1.5` and `1.50` are equal): a
    /// sign mismatch decides it outright (zero is always non-negative, so a
    /// mismatch means one side is genuinely nonzero); otherwise the aligned
    /// magnitudes decide, reversed when both are negative.
    ///
    /// Allocation-free: sorts, hash-join probes and range filters compare
    /// decimals once per row, where the previous pad-both-sides-into-`String`
    /// form cost four heap allocations Go's word-wise `MyDecimal.Compare`
    /// does not have.
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        if self.negative != other.negative {
            return if self.negative {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let digits = self.digits.as_bytes();
        let other_digits = other.digits.as_bytes();
        let mag_cmp = if self.storage_scale == other.storage_scale {
            // Equal scales have the same padding floor. Normalization
            // removes redundant leading digits above that floor.
            digits
                .len()
                .cmp(&other_digits.len())
                .then_with(|| digits.cmp(other_digits))
        } else {
            cmp_magnitude(digits, self.storage_scale, other_digits, other.storage_scale)
        };
        if self.negative {
            mag_cmp.reverse()
        } else {
            mag_cmp
        }
    }
}

/// Compares two unsigned coefficients placed at the decimal point:
/// `digits * 10^-storage_scale` each, digit-by-digit with missing trailing
/// fraction digits read as `0`. Equivalent to right-padding both sides to
/// the common storage scale and comparing the digit strings.
fn cmp_magnitude(
    a_digits: &[u8],
    a_storage_scale: u32,
    b_digits: &[u8],
    b_storage_scale: u32,
) -> Ordering {
    let a_int_end = a_digits.len() - a_storage_scale as usize;
    let b_int_end = b_digits.len() - b_storage_scale as usize;
    // Only a scale-zero zero can have a redundant integer digit after
    // normalization. Other zero integer parts occupy no digits.
    let a_start = usize::from(a_int_end == 1 && a_digits[0] == b'0');
    let b_start = usize::from(b_int_end == 1 && b_digits[0] == b'0');
    match (a_int_end - a_start).cmp(&(b_int_end - b_start)) {
        Ordering::Equal => {}
        non_eq => return non_eq,
    }
    let a_digits = &a_digits[a_start..];
    let b_digits = &b_digits[b_start..];
    // Equal integer widths align the two coefficients at the decimal point.
    let common = a_digits.len().min(b_digits.len());
    match a_digits[..common].cmp(&b_digits[..common]) {
        Ordering::Equal => {}
        non_eq => return non_eq,
    }
    // A longer fraction only wins when its extra digits are not all zero.
    let (rest, sign) = if a_digits.len() > b_digits.len() {
        (&a_digits[common..], Ordering::Greater)
    } else {
        (&b_digits[common..], Ordering::Less)
    };
    if rest.iter().any(|&digit| digit != b'0') {
        sign
    } else {
        Ordering::Equal
    }
}

/// Right-pads an unsigned digit string with trailing zero digits to extend it
/// from `scale` to `target` fractional digits — exact, since a trailing
/// fractional zero never changes the value.

/// MyDecimal stores fractional digits in base-1e9 words. A division result's
/// hidden arithmetic precision therefore rounds up to a whole nine-digit word
/// even when its SQL-visible `resultFrac` is smaller.
fn word_scale(scale: u32) -> u32 {
    scale.div_ceil(9) * 9
}

/// Applies Go's nine-word addition bound after the digit-string
/// arithmetic has produced its exact value. The fraction words left in
/// the source's fixed buffer also limit its rendered scale.
#[inline]
fn bound_decimal_codec_result(value: Decimal) -> (Decimal, Option<DecimalCodecWarning>) {
    // Splitting 72 digits at any decimal point needs at most nine words.
    if value.digits.len() <= (CODEC_WORD_BUF_LEN - 1) * DIGITS_PER_WORD || value.is_zero() {
        return (value, None);
    }
    let split = value
        .digits
        .len()
        .saturating_sub(value.storage_scale as usize);
    let integer_digits = value.digits[..split].trim_start_matches('0').len();
    let words_int = digits_to_words(integer_digits);
    let words_frac = digits_to_words(value.storage_scale as usize);
    let (_, fixed_frac, warning) = fix_word_cnt_error(words_int, words_frac);
    match warning {
        None => (value, None),
        Some(DecimalCodecWarning::Overflow) => (
            Decimal::max_or_min(
                value.negative,
                (CODEC_WORD_BUF_LEN * DIGITS_PER_WORD) as u32,
                0,
            ),
            warning,
        ),
        Some(DecimalCodecWarning::Truncated) => {
            let target_storage = (fixed_frac * DIGITS_PER_WORD) as u32;
            let result_scale = value.scale.min(target_storage);
            let discarded = value.storage_scale.saturating_sub(target_storage) as usize;
            let digits = if discarded == 0 {
                value.digits.clone()
            } else {
                value.digits[..value.digits.len() - discarded]
                    .to_owned()
                    .into()
            };
            (
                Decimal::new_with_storage(value.negative, digits, result_scale, target_storage),
                warning,
            )
        }
    }
}

/// Multiplies two unsigned decimal digit strings (schoolbook long
/// multiplication).
fn digit_mul(a: &str, b: &str) -> String {
    if a.bytes().all(|c| c == b'0') || b.bytes().all(|c| c == b'0') {
        return "0".to_string();
    }
    let a_digits: Vec<u32> = a.bytes().rev().map(|c| (c - b'0') as u32).collect();
    let b_digits: Vec<u32> = b.bytes().rev().map(|c| (c - b'0') as u32).collect();
    let mut result = vec![0u32; a_digits.len() + b_digits.len()];
    for (i, &da) in a_digits.iter().enumerate() {
        let mut carry = 0u32;
        for (j, &db) in b_digits.iter().enumerate() {
            let pos = i + j;
            let val = result[pos] + da * db + carry;
            result[pos] = val % 10;
            carry = val / 10;
        }
        let mut k = i + b_digits.len();
        while carry > 0 {
            let val = result[k] + carry;
            result[k] = val % 10;
            carry = val / 10;
            k += 1;
        }
    }
    let s: String = result
        .iter()
        .rev()
        .map(|d| (b'0' + *d as u8) as char)
        .collect();
    let trimmed = s.trim_start_matches('0');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

#[inline]
fn scaled_u128(digits: &DecimalDigits, shift: u32) -> Option<u128> {
    scale_unsigned(digits.unsigned_coefficient()?, shift)
}

#[inline]
fn scale_unsigned(magnitude: u128, shift: u32) -> Option<u128> {
    let power = if shift <= DIGITS_PER_WORD as u32 {
        CODEC_POWERS10[shift as usize] as u128
    } else if shift == 18 {
        1_000_000_000_000_000_000
    } else {
        10_u128.checked_pow(shift)?
    };
    magnitude.checked_mul(power)
}

fn scaled_big_uint(digits: &DecimalDigits, shift: u32) -> BigUint {
    let value = BigUint::parse_bytes(digits.as_bytes(), 10).expect("unsigned decimal digits");
    if shift == 0 {
        value
    } else {
        value * BigUint::from(10_u8).pow(shift)
    }
}

/// Parse two complete base-1e9 groups of ASCII digits.
#[inline]
fn parse_digit_pair(digits: &[u8]) -> u128 {
    let high = crate::mydecimal::parse_decimal_group(&digits[..DIGITS_PER_WORD]) as u64;
    let low = crate::mydecimal::parse_decimal_group(&digits[DIGITS_PER_WORD..]) as u64;
    u128::from(high * 1_000_000_000 + low)
}

/// Equal coefficients cancel. If normalized coefficients of equal length
/// share more than `shift` leading digits, |a-b| * 10^shift < b. The
/// truncated quotient is then 10^shift or the preceding integer.
#[inline]
fn near_unit_quotient(a: &[u8], b: &[u8], shift: usize, scale: usize) -> Option<DecimalDigits> {
    if a.len() != b.len() || a[0] != b[0] {
        return None;
    }
    let smaller = if a == b {
        false
    } else if shift > 0 && shift < a.len() && b[0] != b'0' && a[..=shift] == b[..=shift] {
        a < b
    } else {
        return None;
    };
    let mut data = [b'0'; COEFFICIENT_CAPACITY];
    let pos = data.len() - shift;
    if smaller {
        data[pos..].fill(b'9');
    } else {
        data[pos - 1] = b'1';
    }
    let len = (shift + usize::from(!smaller)).max(scale);
    Some(DecimalDigits::from_padded_buffer(&data, len, scale as u32))
}

/// Write the fraction directly when the quotient has at most one
/// integer word and both coefficients fit below 2^127.
#[inline]
fn fraction_quotient(
    left: &DecimalDigits,
    right: &DecimalDigits,
    scale: usize,
) -> Option<DecimalDigits> {
    let a = left.as_bytes();
    let b = right.as_bytes();
    const ZEROS: [u8; COEFFICIENT_CAPACITY] = [b'0'; COEFFICIENT_CAPACITY];
    let (x, y) = if a.len() == b.len()
        && a.len() > 2 * DIGITS_PER_WORD
        && a.last() == Some(&b'0')
        && b.last() == Some(&b'0')
        && a.len() <= COEFFICIENT_CAPACITY
        && a[DIGITS_PER_WORD..] == ZEROS[DIGITS_PER_WORD..a.len()]
        && b[DIGITS_PER_WORD..] == ZEROS[DIGITS_PER_WORD..b.len()]
    {
        // The same trailing power of ten cancels from both operands.
        (
            crate::mydecimal::parse_decimal_group(&a[..DIGITS_PER_WORD]) as u128,
            crate::mydecimal::parse_decimal_group(&b[..DIGITS_PER_WORD]) as u128,
        )
    } else if scale >= 2 * DIGITS_PER_WORD
        && a.len().max(b.len()) <= 38
        && a.len().abs_diff(b.len()) < DIGITS_PER_WORD
        && a[0] != b'0'
        && b[0] != b'0'
    {
        // A shorter length difference guarantees x/y < 10^9 and a
        // nonzero result at this scale. Neither coefficient needs padding.
        (
            left.unsigned_coefficient().unwrap(),
            right.unsigned_coefficient().unwrap(),
        )
    } else {
        return None;
    };
    let mut data = [b'0'; COEFFICIENT_CAPACITY];
    let point = data.len() - scale;
    let integer = if (x | y) <= u64::MAX as u128 {
        (x as u64 / y as u64) as u32
    } else {
        (x / y) as u32
    };
    let mut rem = x - y * u128::from(integer);
    let mut len = scale;
    if integer > 0 {
        codec::write_word_digits(integer, data[..point].last_chunk_mut().unwrap());
        len += 1 + integer.ilog10() as usize;
    }
    for dst in data[point..].as_chunks_mut::<DIGITS_PER_WORD>().0 {
        if rem == 0 {
            break;
        }
        let next = divide_step(&mut rem, y, 1_000_000_000, 0);
        codec::write_word_digits(next as u32, dst);
    }
    Some(DecimalDigits::from_padded_buffer(&data, len, scale as u32))
}

/// Divide a scaled coefficient in base 10^9, keeping the dividend
/// and remainders in one buffer, as in Go doDivMod. Pad a nonzero
/// result to min_len digits. A single zero signals a zero result.
fn word_division<const REMAINDER: bool>(
    a: &[u8],
    b: &[u8],
    shift: usize,
    min_len: usize,
) -> Option<DecimalDigits> {
    divide_words::<REMAINDER>(a, b, shift, min_len, |_| {})
}

/// Visit each corrected quotient word, including interior zeros, most significant first.
fn divide_words<const REMAINDER: bool>(
    a: &[u8],
    b: &[u8],
    shift: usize,
    min_len: usize,
    mut quotient_word: impl FnMut(u64),
) -> Option<DecimalDigits> {
    const B: u64 = 1_000_000_000;
    const W: usize = DIGITS_PER_WORD;
    const N: usize = CODEC_WORD_BUF_LEN;
    let b = &b[b.iter().take_while(|&&d| d == b'0').count()..];
    if b.is_empty() || b.len() > N * W {
        return None;
    }
    let Some(places) = (a.len() + shift).checked_sub(b.len()) else {
        return if REMAINDER {
            None
        } else {
            Some(DecimalDigits::zero(1))
        };
    };
    // Keep one extra output word for quotient overflow. A remainder
    // needs no quotient storage, only room for the entire scaled
    // dividend and the divisor window in u.
    let count = places / W + 1;
    if count + b.len().div_ceil(W) > 2 * N + 1 || (!REMAINDER && count > N + 1) {
        return None;
    }
    fn read(words: &mut [u32], d: &[u8]) {
        for (slot, block) in words.iter_mut().zip(d.chunks(W)) {
            *slot = (crate::mydecimal::parse_decimal_group(block) * CODEC_POWERS10[W - block.len()])
                as u32;
        }
    }
    // Start the divisor with a full word. Offset the dividend by
    // places % W digits so each step yields one full quotient word.
    let mut v = [0; N];
    read(&mut v, b);
    let size = v.iter().rposition(|&w| w != 0).unwrap() + 1;
    let mut u = [0; 2 * N + 1];
    let lead = places % W;
    let n = lead.min(a.len());
    u[0] = (crate::mydecimal::parse_decimal_group(&a[..n]) * CODEC_POWERS10[lead - n]) as u32;
    read(&mut u[1..], &a[n..]);
    let divisor = 16 * u64::from(v[0]) + 16 * u64::from(v[1]) / B;
    let mut out = [b'0'; (N + 1) * W];
    let mut len = 0;
    for i in 0..count {
        let top = u64::from(u[i]);
        let rest = &mut u[i + 1..i + 1 + size];
        if top == 0 && rest[0] < v[0] {
            quotient_word(0);
            continue;
        }
        let head = top * B + u64::from(rest[0]);
        // The divisor starts with a full word. Round it down and the
        // numerator up in sixteenths. The trial overshoots by less than
        // (B + 16) / (16 * 10^8), so at most one correction is needed.
        let mut q = (16 * (head + 1) / divisor).min(B - 1);
        let mut carry = 0;
        // Subtract q*v. Form the complement of each output word
        // first so the division by B is independent of the borrow.
        for (dst, &d) in rest.iter_mut().zip(&v[..size]).rev() {
            let value = q * u64::from(d) + B - 1 - u64::from(*dst);
            let low = value % B + carry;
            let borrow = u64::from(low >= B);
            carry = value / B + borrow;
            *dst = ((borrow + 1) * B - 1 - low) as u32;
        }
        if carry > top {
            q -= 1;
            let mut carry = 0;
            for (dst, &d) in rest.iter_mut().zip(&v[..size]).rev() {
                let sum = *dst + d + carry;
                carry = u32::from(sum >= B as u32);
                *dst = sum - carry * B as u32;
            }
        }
        quotient_word(q);
        if !REMAINDER {
            if q != 0 && len == 0 {
                len = (count - i - 1) * W + (q as u32).ilog10() as usize + 1;
            }
            let offset = (N + 1 - count + i) * W;
            codec::write_word_digits(q as u32, (&mut out[offset..offset + W]).try_into().unwrap());
        }
    }
    if REMAINDER {
        // The divisor was padded on the right to a multiple of W.
        // Discard that same padding from the remainder, including any
        // low words left untouched by trailing zeros in the divisor.
        let m = b.len().div_ceil(W);
        let r = &u[count..count + m];
        let Some(first) = r.iter().position(|&word| word != 0) else {
            return Some(DecimalDigits::zero(1));
        };
        let offset = (N + 1 - m) * W;
        for (&v, digits) in r[first..]
            .iter()
            .zip(out[offset + first * W..].as_chunks_mut::<W>().0)
        {
            codec::write_word_digits(v, digits);
        }
        let start = (first + 1) * W - (r[first].ilog10() as usize + 1);
        let len = (b.len() - start).max(min_len);
        let end = offset + b.len();
        if len <= INLINE_DECIMAL_DIGITS {
            return Some(DecimalDigits::Inline {
                data: *out[..end].last_chunk().unwrap(),
                len: len as u8,
            });
        }
        return Some(DecimalDigits::from_slice(&out[end - len..end]));
    }
    let len = if len == 0 { 1 } else { len.max(min_len) };
    if len <= INLINE_DECIMAL_DIGITS {
        return Some(DecimalDigits::Inline {
            data: *out.last_chunk().unwrap(),
            len: len as u8,
        });
    }
    Some(DecimalDigits::from_slice(&out[out.len() - len..]))
}

/// A short quotient of wide coefficients often depends only on their
/// prefixes. Bound the omitted tails by one unit of the last retained
/// digit and use the shortcut only if both bounds prove the same quotient.
fn prefix_quotient(a: &[u8], b: &[u8], shift: u32) -> Option<u128> {
    const WIDTH: usize = 2 * DIGITS_PER_WORD;
    if b[0] == b'0' {
        return None;
    }
    let exponent = (a.len() + shift as usize).checked_sub(b.len());
    let Some(exponent) = exponent else {
        // A shorter numerator is smaller than a normalized denominator.
        return Some(0);
    };
    // Keep a few guard digits in the prefixes. The remainder proves
    // the quotient only when both omitted tails stay in the same interval.
    if (WIDTH - 2..2 * WIDTH - 2).contains(&exponent) {
        let n = if exponent >= 3 * DIGITS_PER_WORD - 3 {
            4 * DIGITS_PER_WORD
        } else {
            3 * DIGITS_PER_WORD
        };
        if a.len() < n || b.len() < n {
            return None;
        }
        let prefix = |d: &[u8]| {
            let high = parse_digit_pair(&d[..WIDTH]);
            if n == 4 * DIGITS_PER_WORD {
                high * 1_000_000_000_000_000_000 + parse_digit_pair(&d[WIDTH..2 * WIDTH])
            } else {
                high * 1_000_000_000
                    + crate::mydecimal::parse_decimal_group(&d[WIDTH..3 * DIGITS_PER_WORD]) as u128
            }
        };
        let x = prefix(a);
        let y = prefix(b);
        let (q, r) = extend_quotient(x, y, exponent as u32)?;
        let factor = 10u128.pow(exponent as u32);
        // x * factor = q*y + r. Increasing y by one must not lower
        // q, and increasing x by less than one must not raise q.
        return (r >= q && y - r >= factor).then_some(q);
    }
    if exponent >= WIDTH || a.len() < WIDTH || b.len() < WIDTH {
        return None;
    }
    let x = parse_digit_pair(&a[..WIDTH]);
    let y = parse_digit_pair(&b[..WIDTH]);
    let factor = if exponent <= DIGITS_PER_WORD {
        CODEC_POWERS10[exponent] as u128
    } else {
        1_000_000_000 * CODEC_POWERS10[exponent - DIGITS_PER_WORD] as u128
    };
    // x * factor / (y + 1) <= exact ratio < (x + 1) * factor / y.
    // Both cross-products have at most 36 digits and fit in u128.
    let numerator = x * factor;
    let quotient = numerator / (y + 1);
    ((quotient + 1) * y >= numerator + factor).then_some(quotient)
}

/// Scale two nonzero single-word coefficients by bringing down one
/// or two zero words. The initial shift is at least one word, so the
/// quotient cannot be zero. Any remainder times BASE fits in u64.
/// The retained scale is at most shift + 9, which fits inline.
#[inline]
fn short_quotient(
    a: &DecimalDigits,
    b: &DecimalDigits,
    shift: u32,
    scale: u32,
) -> Option<DecimalDigits> {
    const BASE: u64 = 1_000_000_000;
    let dividend = crate::mydecimal::parse_decimal_group(a.as_bytes()) as u64;
    let divisor = crate::mydecimal::parse_decimal_group(b.as_bytes()) as u64;
    let padding = if shift > 18 { shift - 18 } else { shift - 9 };
    let first = dividend * CODEC_POWERS10[padding as usize] as u64;
    let mut high = first / divisor;
    let mut next = first % divisor * BASE;
    if shift > 18 {
        if high >= BASE {
            return None;
        }
        high = high * BASE + next / divisor;
        next = next % divisor * BASE;
    }
    let mut data = [b'0'; INLINE_DECIMAL_DIGITS];
    let mut words = data.as_chunks_mut::<DIGITS_PER_WORD>().0.iter_mut().rev();
    codec::write_word_digits((next / divisor) as u32, words.next().unwrap());
    let mut len = scale;
    if high != 0 {
        codec::write_word_digits((high % BASE) as u32, words.next().unwrap());
        if high >= BASE {
            codec::write_word_digits((high / BASE) as u32, words.next().unwrap());
        }
        len = len.max(10 + high.ilog10());
    }
    Some(DecimalDigits::Inline {
        data,
        len: len as u8,
    })
}

/// One long-division step for a divisor below 2^127. Bring down
/// `word < base <= 10^9` and return the next quotient word.
#[inline]
fn divide_step(remainder: &mut u128, right: u128, base: u64, word: u64) -> u64 {
    // A 34-bit remainder followed by a decimal word fits in u64.
    if right < (1 << 34) {
        let value = *remainder as u64 * base + word;
        *remainder = u128::from(value % right as u64);
        return value / right as u64;
    }
    let cut = 128 - right.leading_zeros() - 34;
    let divisor = (right >> cut) as u64;
    // Round the dividend up and divisor down.
    // Since divisor >= 2^33, the excess in the ratio is less than
    // 2 * base / divisor < 1. The trial is at most one high.
    let upper = ((*remainder >> cut) as u64 + 1) * base;
    let mut next = upper / divisor;
    // The products can overflow, but their difference is in (-right,
    // right). A wrapped negative difference is distinguishable because
    // right < 2^127.
    *remainder = remainder
        .wrapping_mul(u128::from(base))
        .wrapping_add(u128::from(word))
        .wrapping_sub(right.wrapping_mul(u128::from(next)));
    if *remainder >= right {
        next -= 1;
        *remainder = remainder.wrapping_add(right);
    }
    next
}

/// Append quotient digits when only the scaled numerator exceeds u128.
fn extend_quotient(left: u128, right: u128, mut shift: u32) -> Option<(u128, u128)> {
    if right >= 1 << 127 {
        return None;
    }
    let mut quotient = left / right;
    let mut remainder = left % right;
    while shift != 0 {
        let step = shift.min(DIGITS_PER_WORD as u32);
        let base = CODEC_POWERS10[step as usize] as u64;
        let next = divide_step(&mut remainder, right, base, 0);
        quotient = quotient
            .checked_mul(u128::from(base))?
            .checked_add(u128::from(next))?;
        shift -= step;
    }
    Some((quotient, remainder))
}

/// Divide a wide numerator by a divisor of up to four words. The input and
/// quotient use the same right-aligned buffer of decimal words.
#[inline(always)]
fn divide_wide(a: &[u8], right: u128, shift: usize, keep: usize) -> DecimalDigits {
    const W: usize = DIGITS_PER_WORD;
    const N: usize = (CODEC_WORD_BUF_LEN + 1) * W;

    let mut data = [b'0'; N];
    let start = N - shift - a.len();
    let mut rem = 0;
    let mut len = 0;
    let first = start / W;
    let last = (N - 1 - shift) / W;
    let head = if first == last {
        crate::mydecimal::parse_decimal_group(a) as u64 * CODEC_POWERS10[shift % W] as u64
    } else {
        data[start..N - shift].copy_from_slice(a);
        crate::mydecimal::parse_decimal_group(&data[first * W..first * W + W]) as u64
    };
    for (i, dst) in data
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .enumerate()
        .skip(start / W)
    {
        let low = if i == first {
            head
        } else if i <= last {
            crate::mydecimal::parse_decimal_group(dst) as u64
        } else if rem == 0 {
            break;
        } else {
            0
        };
        let q = divide_step(&mut rem, right, 1_000_000_000, low) as u32;
        if len == 0 && q > 0 {
            len = N - (i + 1) * W + q.ilog10() as usize + 1;
        }
        codec::write_word_digits(q, dst);
    }
    if len == 0 {
        return DecimalDigits::zero(1);
    }
    let len = len.max(keep);
    if len <= INLINE_DECIMAL_DIGITS {
        DecimalDigits::Inline {
            data: *data.last_chunk().unwrap(),
            len: len as u8,
        }
    } else {
        DecimalDigits::Wide(data[N - len..].into())
    }
}

// For small multiples reuse packed decimal addition and subtraction. Otherwise
// subtract q * b, one base-1e9 word at a time. Adding q
// units of BASE before each subtraction keeps the intermediate
// unsigned. The borrow into the next word is at most q.
#[inline]
fn subtract_multiple<const N: usize>(
    a: &[u8; N],
    b: &[u8; N],
    q: u64,
    width: usize,
    min_len: usize,
) -> ([u8; N], usize) {
    const BASE: u64 = 1_000_000_000;
    let mut borrow = 0;
    let mut data = [b'0'; N];
    if (1..=3).contains(&q) {
        let mut carry = true;
        let mut twice = false;
        let mut plus = false;
        for i in 0..N.div_ceil(8) {
            let end = N - i * 8;
            let b = decimal_block(b, end as isize);
            let rhs = if q == 1 {
                b
            } else {
                let two = combine_block(b, b, false, &mut twice);
                if q == 2 {
                    two
                } else {
                    combine_block(two, b, false, &mut plus)
                }
            };
            let d = combine_block(decimal_block(a, end as isize), rhs, true, &mut carry);
            let n = end.min(8);
            data[end - n..end].copy_from_slice(&d.to_be_bytes()[8 - n..]);
        }
    } else {
        for i in (0..N / DIGITS_PER_WORD).rev() {
            let range = i * DIGITS_PER_WORD..(i + 1) * DIGITS_PER_WORD;
            let x = crate::mydecimal::parse_decimal_group(&a[range.clone()]) as u64;
            let y = crate::mydecimal::parse_decimal_group(&b[range.clone()]) as u64;
            let diff = x + q * (BASE - y) - borrow;
            borrow = q - diff / BASE;
            codec::write_word_digits((diff % BASE) as u32, (&mut data[range]).try_into().unwrap());
        }
    }
    let mut first = N - width.max(min_len);
    while first < N - min_len && data[first] == b'0' {
        first += 1;
    }
    (data, N - first)
}

// The remainder fits in the width of b. Subtracting modulo
// 10^M lets us omit any digits of a above that width.
#[inline]
fn subtract_scaled(
    a: &DecimalDigits,
    b: &DecimalDigits,
    left_width: usize,
    right_width: usize,
    q: u64,
    min_len: usize,
) -> DecimalDigits {
    const N: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
    #[inline]
    fn subtract<const M: usize>(
        a: &DecimalDigits,
        b: &DecimalDigits,
        left_width: usize,
        right_width: usize,
        q: u64,
        min_len: usize,
    ) -> DecimalDigits {
        let a = if left_width <= M {
            a.padded::<M>(left_width)
        } else {
            let mut padded = [b'0'; M];
            if let Some(tail) = a.as_bytes().get(left_width - M..) {
                padded[..tail.len()].copy_from_slice(tail);
            }
            padded
        };
        let (data, len) = if q == 0 {
            (
                a,
                trimmed_coefficient(&a[M - right_width..])
                    .len()
                    .max(min_len),
            )
        } else {
            subtract_multiple(&a, &b.padded::<M>(right_width), q, right_width, min_len)
        };
        if M == INLINE_DECIMAL_DIGITS || len <= INLINE_DECIMAL_DIGITS {
            DecimalDigits::Inline {
                data: *data.last_chunk().unwrap(),
                len: len as u8,
            }
        } else {
            DecimalDigits::Wide(data[M - len..].into())
        }
    }

    let min_len = min_len.max(1);
    if right_width <= INLINE_DECIMAL_DIGITS {
        subtract::<INLINE_DECIMAL_DIGITS>(a, b, left_width, right_width, q, min_len)
    } else if right_width <= 6 * DIGITS_PER_WORD {
        subtract::<{ 6 * DIGITS_PER_WORD }>(a, b, left_width, right_width, q, min_len)
    } else {
        subtract::<N>(a, b, left_width, right_width, q, min_len)
    }
}

#[inline]
fn trimmed_coefficient(mut d: &[u8]) -> &[u8] {
    if d[0] != b'0' {
        return d;
    }
    // Skip long runs of fractional padding without scanning past an early significant digit.
    while let Some((head, tail)) = d.split_first_chunk::<32>() {
        if *head != [b'0'; 32] {
            break;
        }
        d = tail;
    }
    while let Some((head, tail)) = d.split_first_chunk::<8>() {
        let nonzero = u64::from_be_bytes(*head) ^ u64::from_be_bytes(*b"00000000");
        if nonzero != 0 {
            return &d[nonzero.leading_zeros() as usize / 8..];
        }
        d = tail;
    }
    &d[d.iter().take_while(|&&c| c == b'0').count()..]
}

#[inline]
fn scaled_remainder(
    left: &Decimal,
    right: &Decimal,
    scale: u32,
    storage_scale: u32,
) -> Option<Decimal> {
    const N: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
    let left_shift = (storage_scale - left.storage_scale) as usize;
    let right_shift = (storage_scale - right.storage_scale) as usize;
    let a = trimmed_coefficient(left.digits.as_bytes());
    let b = trimmed_coefficient(right.digits.as_bytes());
    if a.is_empty() {
        return Some(Decimal::from_normalized(
            false,
            DecimalDigits::zero(1),
            scale,
            storage_scale,
        ));
    }
    let x = a.len() + left_shift;
    let y = b.len() + right_shift;
    let left_width = left.digits.len() + left_shift;
    let right_width = right.digits.len() + right_shift;
    if x < y || x == y && a[0] < b[0] {
        let d = if left_shift == 0 {
            left.digits.clone()
        } else if left_width <= INLINE_DECIMAL_DIGITS {
            DecimalDigits::Inline {
                data: left.digits.padded::<INLINE_DECIMAL_DIGITS>(left_width),
                len: left_width as u8,
            }
        } else if left_width <= N {
            DecimalDigits::from_slice(&left.digits.padded::<N>(left_width)[N - left_width..])
        } else {
            return None;
        };
        return Some(Decimal::from_scaled_digits(
            left.negative,
            d,
            scale,
            storage_scale,
        ));
    }
    if right_width > N {
        return None;
    }
    // Here y <= x. After scale alignment both operands still fit
    // a single word, even when the stored fractions are much wider.
    if x <= DIGITS_PER_WORD {
        let dividend = crate::mydecimal::parse_decimal_group(a) * CODEC_POWERS10[left_shift];
        let divisor = crate::mydecimal::parse_decimal_group(b) * CODEC_POWERS10[right_shift];
        let r = (dividend % divisor) as u64;
        let digits = DecimalDigits::padded_pair(r, storage_scale);
        return Some(Decimal::from_scaled_digits(
            left.negative && r != 0,
            digits,
            scale,
            storage_scale,
        ));
    }
    // Let scaled_u128 handle shorter unequal coefficients.
    if x != y && left_width.max(right_width) <= 38 {
        return None;
    }
    if x - y < DIGITS_PER_WORD {
        #[inline]
        fn head(d: &[u8]) -> u64 {
            let k = d.len().min(DIGITS_PER_WORD);
            crate::mydecimal::parse_decimal_group(&d[..k]) as u64
                * CODEC_POWERS10[DIGITS_PER_WORD - k] as u64
        }
        let (l, span, r) = if x == y && a.len() >= 3 && b.len() >= 3 {
            (
                crate::mydecimal::parse_decimal_group(&a[..3]) as u64,
                1,
                crate::mydecimal::parse_decimal_group(&b[..3]) as u64,
            )
        } else {
            let factor = CODEC_POWERS10[x - y] as u64;
            (head(a) * factor, factor, head(b))
        };
        // In the same units the operands lie in [l, l+span) and
        // [r, r+1). The lower bound gives q. When the upper bound
        // excludes q+1 and q > 0, the remainder is strictly positive
        // in magnitude, so padding it cannot change its sign.
        let q = l / (r + 1);
        if (q + 1) * r >= l + span {
            if q == 0 && left_shift == 0 {
                return Some(Decimal::from_scaled_digits(
                    left.negative,
                    left.digits.clone(),
                    scale,
                    storage_scale,
                ));
            }
            // An integer modulo a pure fraction has magnitude below one.
            // Its scaled coefficient is -q*b modulo 10^storage_scale.
            // Subtract only those low words. Each borrow is at most q.
            if left_shift == storage_scale as usize
                && right_width == left_shift
                && left_shift > INLINE_DECIMAL_DIGITS
            {
                let b = right.digits.as_bytes();
                let mut result = [b'0'; N];
                let mut borrow = 0;
                const W: usize = DIGITS_PER_WORD;
                const BASE: u64 = 1_000_000_000;
                for (src, dst) in b.rchunks(W).zip(result.rchunks_exact_mut(W)) {
                    let term =
                        q * (BASE - crate::mydecimal::parse_decimal_group(src) as u64) - borrow;
                    borrow = q - term / BASE;
                    codec::write_word_digits((term % BASE) as u32, dst.try_into().unwrap());
                }
                let digits = DecimalDigits::Wide(result[N - right_width..].into());
                return Some(Decimal::from_scaled_digits(
                    left.negative,
                    digits,
                    scale,
                    storage_scale,
                ));
            }
            let digits = subtract_scaled(
                &left.digits,
                &right.digits,
                left_width,
                right_width,
                q,
                storage_scale as usize,
            );
            return Some(Decimal::from_scaled_digits(
                left.negative,
                digits,
                scale,
                storage_scale,
            ));
        }
    }
    let mut padded;
    let b = if right_shift == 0 {
        b
    } else {
        padded = [b'0'; N];
        padded[..b.len()].copy_from_slice(b);
        &padded[..y]
    };
    // With a one-word divisor each step, including the implicit
    // fractional zeros, stays below 10^18.
    if b.len() <= DIGITS_PER_WORD {
        let div = crate::mydecimal::parse_decimal_group(b) as u64;
        let mut rem = 0;
        for d in a.chunks(DIGITS_PER_WORD) {
            rem = (rem * CODEC_POWERS10[d.len()] as u64
                + crate::mydecimal::parse_decimal_group(d) as u64)
                % div;
        }
        for _ in 0..left_shift / DIGITS_PER_WORD {
            rem = rem * 1_000_000_000 % div;
        }
        rem = rem * CODEC_POWERS10[left_shift % DIGITS_PER_WORD] as u64 % div;
        return Some(Decimal::from_normalized(
            left.negative,
            DecimalDigits::from_unsigned(u128::from(rem)),
            scale,
            storage_scale,
        ));
    }
    let digits = word_division::<true>(a, b, left_shift, storage_scale as usize)?;
    if digits.as_bytes() == b"0" {
        return Some(Decimal::from_normalized(
            false,
            DecimalDigits::zero(1),
            scale,
            storage_scale,
        ));
    }
    Some(Decimal::from_scaled_digits(
        left.negative,
        digits,
        scale,
        storage_scale,
    ))
}

#[inline]
fn wide_remainder(
    left: &DecimalDigits,
    right: &DecimalDigits,
    aligned: bool,
) -> Option<DecimalDigits> {
    if !aligned || left.len() <= 2 * DIGITS_PER_WORD {
        return None;
    }
    let a = left.as_bytes();
    let b = right.as_bytes();
    // With a short divisor and a long quotient, discard each quotient
    // word as it is produced. Four divisor words fit below 2^127.
    if b.len() <= 4 * DIGITS_PER_WORD
        && (b.len() <= 2 * DIGITS_PER_WORD || a.len() > b.len() + DIGITS_PER_WORD)
    {
        if a.len() <= 4 * DIGITS_PER_WORD {
            return None;
        }
        let divisor = right.unsigned_coefficient()?;
        let mut remainder = 0;
        for digits in a.chunks(DIGITS_PER_WORD) {
            let word = crate::mydecimal::parse_decimal_group(digits) as u64;
            divide_step(
                &mut remainder,
                divisor,
                CODEC_POWERS10[digits.len()] as u64,
                word,
            );
        }
        return Some(DecimalDigits::from_unsigned(remainder));
    }
    const WIDTH: usize = CODEC_WORD_BUF_LEN * DIGITS_PER_WORD;
    if a.len() > WIDTH || b.len() > a.len() {
        return None;
    }
    if b[0] == b'0' || a.len() - b.len() > DIGITS_PER_WORD {
        return word_division::<true>(a, b, 0, 0);
    }
    // The same bounds as prefix_quotient suffice here. At most one
    // extra word keeps q below 10^10 and q * BASE within u64.
    let x = crate::mydecimal::parse_decimal_group(&a[..DIGITS_PER_WORD]) as u64;
    let y = crate::mydecimal::parse_decimal_group(&b[..DIGITS_PER_WORD]) as u64;
    // Include extra digits from both prefixes if the estimated
    // quotient is long. Keep the scaled prefix below 10^19.
    let (x, y) = match a.len() - b.len() {
        9 => (
            x * 10 + u64::from(a[9] - b'0'),
            y * 10 + u64::from(b[9] - b'0'),
        ),
        7 | 8 => (
            x * 100 + crate::mydecimal::parse_decimal_group(&a[9..11]) as u64,
            y * 100 + crate::mydecimal::parse_decimal_group(&b[9..11]) as u64,
        ),
        _ => (x, y),
    };
    let factor = CODEC_POWERS10[a.len() - b.len()] as u64;
    let numerator = x * factor;
    let q = numerator / (y + 1);
    if (q + 1) * y < numerator + factor {
        return word_division::<true>(a, b, 0, 0);
    }
    if let (DecimalDigits::Inline { data: a, .. }, DecimalDigits::Inline { data: b, len }) =
        (left, right)
    {
        let (data, len) = subtract_multiple(a, b, q, usize::from(*len), 1);
        Some(DecimalDigits::Inline {
            data,
            len: len as u8,
        })
    } else {
        Some(subtract_scaled(left, right, a.len(), b.len(), q, 1))
    }
}

#[inline]
fn scaled_quotient(a: &DecimalDigits, b: &DecimalDigits, shift: u32) -> DecimalDigits {
    if a.len() > 18 || b.len() > 18 {
        if let Some(value) = prefix_quotient(a.as_bytes(), b.as_bytes(), shift) {
            return DecimalDigits::from_unsigned(value);
        }
    }
    if a.len() > 4 * DIGITS_PER_WORD
        && b.len() <= 4 * DIGITS_PER_WORD
        && a.len() + shift as usize <= CODEC_WORD_BUF_LEN * DIGITS_PER_WORD
    {
        // A nonzero divisor of at most 36 digits always fits below 2^127.
        return divide_wide(
            a.as_bytes(),
            b.unsigned_coefficient().unwrap(),
            shift as usize,
            0,
        );
    }
    // A quotient with more than 38 digits may not fit in u128.
    if a.len().max(b.len()) > 4 * DIGITS_PER_WORD || a.len() + shift as usize >= b.len() + 38 {
        if let Some(q) = word_division::<false>(a.as_bytes(), b.as_bytes(), shift as usize, 0) {
            return q;
        }
    }
    if let (Some(left), Some(right)) = (a.unsigned_coefficient(), b.unsigned_coefficient()) {
        if let Some(scaled) = scale_unsigned(left, shift) {
            let quotient = if scaled <= u128::from(u64::MAX) && right <= u128::from(u64::MAX) {
                (scaled as u64 / right as u64) as u128
            } else {
                scaled / right
            };
            return DecimalDigits::from_unsigned(quotient);
        }
        if let Some((quotient, _)) = extend_quotient(left, right, shift) {
            return DecimalDigits::from_unsigned(quotient);
        }
    }
    let quotient = scaled_big_uint(a, shift) / scaled_big_uint(b, 0);
    quotient.to_str_radix(10).into()
}

pub(crate) mod codec;

use codec::{
    digits_to_words, fix_word_cnt_error, MyDecimalWords, CODEC_MAX_DECIMAL_SCALE, CODEC_POWERS10,
    CODEC_WORD_BUF_LEN, DIGITS_PER_WORD,
};

pub use codec::{decimal_bin_size, DecimalCodecError, DecimalCodecFailure, DecimalCodecWarning};

#[cfg(test)]
mod tests {
    use crate::{CoreTime, MySqlDuration, Time, TimeType};

    #[test]
    fn div_rem_preserves_sign_scale_and_quotient_words() {
        use super::Decimal;
        for (a, b, q, r) in [
            (
                "-9223372036854775808.5",
                "1",
                "-9223372036854775808",
                "-0.5",
            ),
            ("9223372036854775808", "1", "9223372036854775808", "0"),
            (
                "-0.000000000000000000001",
                "2",
                "0",
                "-0.000000000000000000001",
            ),
            (
                "10000000000000000000000000000000000000000000",
                "-9999999999999999999999999999999999999999999",
                "-1",
                "1",
            ),
            (
                "1000000000000000001000000000000000000000001",
                "1000000000000000000000000",
                "1000000000000000001",
                "1",
            ),
            (
                "-10000000000000000000000000000000000000000001",
                "-10",
                "1000000000000000000000000000000000000000000",
                "-1",
            ),
        ] {
            let (a, b) = (Decimal::from_literal(a), Decimal::from_literal(b));
            let (quotient, remainder) = a.div_rem_unbounded(&b).unwrap();
            assert_eq!(quotient.storage_string(), q);
            assert_eq!(remainder.storage_string(), r);
            assert_eq!(
                a.div_rem(&b).map(|(v, t)| (v, t.storage_string())),
                q.parse::<i64>().ok().map(|v| (v, r.to_owned()))
            );
        }
        let zero = Decimal::from_literal("0");
        assert!(zero.div_rem(&zero).is_none());
        assert!(zero.div_rem_unbounded(&zero).is_none());
    }

    #[test]
    fn exact_product_keeps_unrounded_width_and_precision() {
        use super::{digit_mul, Decimal};

        // Keep the digit-by-digit oracle independent of the SQL fast path.
        for n in [1, 9, 18, 19, 27, 36, 40, 45, 46, 50, 60, 69, 72, 80, 81] {
            let x = Decimal::from_literal(&"9".repeat(n));
            let y = Decimal::from_literal(&format!(
                "-{}",
                "9".repeat(81usize.saturating_sub(n).max(1))
            ));
            for b in [
                y,
                Decimal::from_literal("0.001"),
                Decimal::from_literal("0.00"),
            ] {
                let exact = Decimal::new_with_storage(
                    b.negative,
                    digit_mul(&x.digits, &b.digits),
                    b.scale,
                    b.storage_scale,
                );
                let actual = x.mul(&b);
                assert_eq!(actual, exact);
                assert_eq!(actual.storage_string(), exact.storage_string());
                assert_eq!(actual.integer_digits, exact.integer_digits);
            }
        }
    }

    #[test]
    fn short_product_carries_and_shifts_across_ascii_blocks() {
        use super::{digit_mul, Decimal};
        for width in [10, 18, 19, 24, 44, 45, 46, 63, 64, 80] {
            for pattern in ["1234567890", "9", "3"] {
                let mut digits = pattern.repeat(width);
                digits.truncate(width - 1);
                digits.push('4');
                let x = Decimal::from_literal(&digits);
                for f in (2..=9).chain((width < 79).then_some(100)) {
                    let y = Decimal::from_literal(&f.to_string());
                    let expected = digit_mul(&x.digits, &y.digits);
                    assert_eq!(x.mul(&y).storage_string(), expected);
                    let (product, warning) = y.mul_mysql(&x);
                    assert_eq!(warning, None);
                    assert_eq!(product.storage_string(), expected);
                }
            }
        }
    }

    #[test]
    fn product_with_short_factor_matches_go_in_both_orders() {
        use super::Decimal;
        let wide = "-1234567890123456789012345678901234567890123456";
        for (a, b, stored) in [
            (
                wide,
                "0.01",
                "-12345678901234567890123456789012345678901234.56",
            ),
            (wide, "7", "-8641975230864197523086419752308641975230864192"),
            (wide, "0.00", "0.00"),
            (
                "0.01234567890123456789012345678901234567890",
                "10",
                "0.1234567890123456789012345678901",
            ),
            (
                "0.0001234567890123456789",
                "1000",
                "0.1234567890123456789000",
            ),
        ] {
            let (a, b) = (Decimal::from_literal(a), Decimal::from_literal(b));
            for (x, y) in [(&a, &b), (&b, &a)] {
                let (v, w) = x.mul_mysql(y);
                assert_eq!(w, None);
                assert_eq!(v.storage_string(), stored);
                assert_eq!(v.is_negative(), stored.starts_with('-'));
            }
        }
    }

    #[test]
    fn short_product_shifts_only_powers_of_ten() {
        use super::Decimal;

        let n = 123_456_789_012_345_678i128;
        let a = Decimal::from_literal(&n.to_string());
        for m in [
            0,
            1,
            2,
            4,
            8,
            10,
            -100,
            101,
            10_000_000,
            100_000_000,
            100_000_001,
        ] {
            let b = Decimal::from_literal(&m.to_string());
            for (x, y) in [(&a, &b), (&b, &a)] {
                let (v, w) = x.mul_mysql(y);
                assert_eq!(w, None);
                assert_eq!(v.storage_string(), (n * m).to_string());
            }
        }
    }

    #[test]
    fn product_retains_go_words_after_fraction_truncation() {
        use super::{Decimal, DecimalCodecWarning};
        let trunc = Some(DecimalCodecWarning::Truncated);
        let integer = format!("-{}", "9".repeat(72));
        let fraction = |n| format!("-.{}", "9".repeat(n));
        let cases = [
            (integer.clone(), "1.1".to_owned(), integer, trunc),
            (
                fraction(81),
                "1.1".to_owned(),
                format!("-0.{}", "9".repeat(31)),
                trunc,
            ),
            (
                fraction(45),
                format!(".{}", "9".repeat(36)),
                format!("-0.{}", "9".repeat(31)),
                None,
            ),
            (
                format!("-.{}10000", "0".repeat(59)),
                "1.2".to_owned(),
                format!("-0.{}", "0".repeat(31)),
                trunc,
            ),
        ];
        for (a, b, expected, warning) in cases {
            let (a, b) = (Decimal::from_literal(&a), Decimal::from_literal(&b));
            for (x, y) in [(&a, &b), (&b, &a)] {
                let (value, w) = x.mul_mysql(y);
                assert_eq!(w, warning);
                assert!(value.is_negative());
                assert_eq!(value.storage_string(), expected);
                if warning.is_none() {
                    // The full 81-place fraction carries into the last
                    // stored word, beyond Go's 31 printed digits.
                    assert_eq!(
                        value.digits.as_bytes(),
                        format!("{}8", "9".repeat(35)).as_bytes()
                    );
                }
            }
        }
    }

    #[test]
    fn wide_sign_copies_preserve_the_input_and_check_the_leading_word() {
        use super::Decimal;
        use crate::DecimalError;

        let fraction = "9".repeat(72);
        let partial =
            Decimal::from_literal(&format!("-99999999.{fraction}")).with_declared_shape(80, 72);
        let positive = partial.checked_abs().unwrap();
        assert_eq!(positive, partial.negate());
        assert_eq!(positive.declared_shape(), None);
        assert_eq!(partial.declared_shape(), Some((80, 72)));
        assert!(partial.is_negative());
        assert_eq!(positive.storage_string(), format!("99999999.{fraction}"));
        let full = Decimal::from_literal(&format!("-999999999.{fraction}"));
        assert_eq!(full.checked_abs(), Err(DecimalError::Truncated));
        let integer = Decimal::from_literal(&format!("-{}", "9".repeat(81)));
        assert_eq!(integer.checked_abs(), Err(DecimalError::Overflow));
    }

    #[test]
    fn aligned_decimal_arithmetic_preserves_word_and_scale_boundaries() {
        use super::Decimal;

        for len in [17, 18, 27, 31, 32, 33, 36, 44, 45] {
            let nines = "9".repeat(len);
            let a = Decimal::from_literal(&nines);
            let one = Decimal::from_int(1);
            let (sum, warning) = a.add_mysql(&one);
            assert_eq!(warning, None);
            assert_eq!(sum.storage_string(), format!("1{}", "0".repeat(len)));
            assert_eq!(sum.sub_mysql(&one).0, a);

            // Keep all fractional digits on borrow and on cancellation.
            let a = Decimal::from_literal(&format!("0.{nines}"));
            let b = Decimal::from_literal(&format!("0.{}8", &nines[1..]));
            let (difference, warning) = b.sub_mysql(&a);
            assert_eq!(warning, None);
            assert_eq!(
                difference.storage_string(),
                format!("-0.{}1", "0".repeat(len - 1))
            );
            assert_eq!(a.sub_mysql(&a).0.storage_scale(), len as u32);
        }

        // Go reserves a carry word even if the low word does not carry.
        let a = Decimal::from_literal("499999999000000000");
        let b = Decimal::from_literal("500000000000000000");
        assert_eq!(a.add_mysql(&b).0.integer_digits, 27);
        assert_eq!(a.add_mysql(&a).0.integer_digits, 18);
    }

    #[test]
    fn decimal_arithmetic_aligns_different_scales() {
        use super::Decimal;

        for width in [17, 18, 32, 33, 45, 46, 64] {
            let whole = "9".repeat(width / 2);
            let frac = "9".repeat(width - width / 2);
            let a = Decimal::from_literal(&whole);
            let b = Decimal::from_literal(&format!("0.{frac}"));
            assert_eq!(
                a.add_mysql(&b).0.storage_string(),
                format!("{whole}.{frac}")
            );
            let expected = format!("{}8.{}1", &whole[1..], "0".repeat(frac.len() - 1));
            assert_eq!(a.sub_mysql(&b).0.storage_string(), expected);
            assert_eq!(b.sub_mysql(&a).0.storage_string(), format!("-{expected}"));
        }

        // Unbounded addition can retain both complete inline coefficients.
        let digits = "8".repeat(45);
        let a = Decimal::from_literal(&digits);
        let b = Decimal::from_literal(&format!(".{digits}"));
        assert_eq!(a.add(&b).storage_string(), format!("{digits}.{digits}"));

        // Go tests the leading fractional word before adding lower words.
        let a = Decimal::from_literal(".499999999000000000");
        for (b, reserved) in [(".4", 0), (".5", 9), (".6", 9)] {
            assert_eq!(
                a.add_mysql(&Decimal::from_literal(b)).0.integer_digits,
                reserved
            );
        }
    }

    #[test]
    fn decimal_blocks_pad_both_ends_with_ascii_zeros() {
        let digits = b"12345678901234567";
        for len in 1..=digits.len() {
            for end in -1..=len as isize + 8 {
                let mut expected = [b'0'; 8];
                for (i, digit) in expected.iter_mut().enumerate() {
                    if let Some(&v) = digits[..len].get((end - 8 + i as isize) as usize) {
                        *digit = v;
                    }
                }
                assert_eq!(
                    super::decimal_block(&digits[..len], end).to_be_bytes(),
                    expected
                );
            }
        }
    }

    #[test]
    fn wide_quotients_cover_partial_words_and_trial_corrections() {
        use super::{word_division, BigUint};
        // Compare the word loop with independent arbitrary-precision
        // division, including an exact multiple and either side of it.
        for digits in [9, 17, 27, 37, 45, 64, 81] {
            let divisor = BigUint::from(10u8).pow(digits - 1) + 62_500_001u32;
            let multiple = &divisor * 999_999_999u32;
            for a in [&multiple - 1u32, multiple.clone(), &multiple + 1u32] {
                for shift in [0, 7, 18, 37, 72] {
                    let q = word_division::<false>(
                        a.to_string().as_bytes(),
                        divisor.to_string().as_bytes(),
                        shift,
                        0,
                    )
                    .unwrap();
                    let scaled = &a * BigUint::from(10u8).pow(shift as u32);
                    assert_eq!(q.as_str(), (&scaled / &divisor).to_string());
                    let r = word_division::<true>(
                        a.to_string().as_bytes(),
                        divisor.to_string().as_bytes(),
                        shift,
                        0,
                    )
                    .unwrap();
                    assert_eq!(r.as_str(), (scaled % &divisor).to_string());
                }
            }
        }
    }

    #[test]
    fn scaled_remainder_handles_wide_equal_and_overlapping_coefficients() {
        use super::Decimal;

        for width in [18, 19, 37, 45, 46, 65, 72] {
            let high = "7".repeat(width - 2);
            let a = Decimal::from_literal(&format!("-{high}01"));
            let b = Decimal::from_literal(&format!("{high}.01"));
            assert_eq!(a.rem_mysql(&b).unwrap().storage_string(), "0.00");
            assert_eq!(b.rem_mysql(&a).unwrap(), b);

            let c = Decimal::from_literal(&format!("-{high}.02"));
            assert_eq!(c.rem_mysql(&b).unwrap().storage_string(), "-0.01");
            let whole = Decimal::from_literal(&high);
            assert_eq!(c.rem_mysql(&whole).unwrap().storage_string(), "-0.02");
        }
    }

    #[test]
    fn fractional_remainder_keeps_sign_scale_and_low_digits() {
        use super::{BigUint, Decimal};

        let a = Decimal::from_literal("-0.0991107324343363147626895749663899817251449943405");
        let b = Decimal::from_literal("0.4140170785235567850369295783586378552000000000000");
        assert_eq!(
            a.rem_mysql(&b).unwrap().storage_string(),
            a.storage_string()
        );

        // Aligning the operands can require more than nine words. The
        // fractional divisor still bounds the result to its own width.
        for scale in [37, 45, 46, 54, 60, 61, 62, 63, 72] {
            let factor = BigUint::from(10u8).pow(scale);
            for b in [
                BigUint::from(7u8),
                &factor / 19u8 + 3u8,
                &factor * 7u8 / 19u8,
            ] {
                let width = scale as usize;
                let rhs = Decimal::from_literal(&format!("0.{b:0width$}"));
                for a in [BigUint::from(345u32), &factor - 9u8] {
                    let lhs = Decimal::from_literal(&format!("-{a}"));
                    let rem = (&a * &factor) % &b;
                    let sign = if rem == BigUint::from(0u8) { "" } else { "-" };
                    assert_eq!(
                        lhs.rem_mysql(&rhs).unwrap().storage_string(),
                        format!("{sign}0.{rem:0width$}")
                    );
                }
            }
        }
    }

    #[test]
    fn exponent_preserves_prior_integer_overflow() {
        use super::{Decimal, DecimalParseError};
        let digits = "3".repeat(81);
        for exponent in ["1", "-1", "-1073741825"] {
            let (d, err) = Decimal::parse_mysql(&format!("-2{digits}e{exponent}"));
            assert_eq!(err, Some(DecimalParseError::Overflow));
            assert_eq!(d.storage_string(), format!("-{digits}"));
        }
    }

    #[test]
    fn exponent_overflow_after_rounding_keeps_the_carried_word() {
        use super::{Decimal, DecimalParseError};
        let input = format!("{}e-1", "9".repeat(81));
        let expected = format!("1{}", "0".repeat(72));
        let (d, err) = Decimal::parse_mysql(&input);
        assert_eq!(err, Some(DecimalParseError::Overflow));
        assert_eq!(d.storage_string(), expected);
    }

    #[test]
    fn bad_exponent_resets_the_sign_before_saturating() {
        use super::{Decimal, DecimalParseError};
        for text in ["-3e9223372036854775808", "-3e9223372036854775808x"] {
            let (d, err) = Decimal::parse_mysql(text);
            assert_eq!(err, Some(DecimalParseError::Overflow));
            assert_eq!(d.storage_string(), "9".repeat(81));
        }
    }

    #[test]
    fn whole_number_and_fraction_preserve_word_limits_and_borrow() {
        use super::{Decimal, DecimalCodecWarning};

        for n in [16, 32, 44, 45, 46, 62, 72] {
            let whole = Decimal::from_literal("1");
            let frac = Decimal::from_literal(&format!(".{}50", "0".repeat(n - 2)));
            let (sum, warning) = frac.add_mysql(&whole);
            assert_eq!(warning, None);
            assert_eq!(sum.storage_string(), format!("1.{}50", "0".repeat(n - 2)));
            let (diff, warning) = frac.sub_mysql(&whole);
            assert_eq!(warning, None);
            assert_eq!(diff.storage_string(), format!("-0.{}50", "9".repeat(n - 2)));
        }
        // A leading word of nines reserves another word even without overlap.
        let whole = Decimal::from_literal("999999999");
        let frac = Decimal::from_literal(&format!(".{}1", "0".repeat(71)));
        let (sum, warning) = whole.add_mysql(&frac);
        assert_eq!(warning, Some(DecimalCodecWarning::Truncated));
        assert_eq!(
            sum.storage_string(),
            format!("999999999.{}", "0".repeat(63))
        );
        // Discard low digits before borrowing from a power of ten.
        let whole = Decimal::from_literal("1000000000");
        let (diff, warning) = whole.sub_mysql(&frac);
        assert_eq!(warning, Some(DecimalCodecWarning::Truncated));
        assert_eq!(
            diff.storage_string(),
            format!("1000000000.{}", "0".repeat(63))
        );
        let frac = Decimal::from_literal(&format!(".5{}", "0".repeat(62)));
        let (diff, warning) = whole.sub_mysql(&frac);
        assert_eq!(warning, None);
        assert_eq!(
            diff.storage_string(),
            format!("999999999.5{}", "0".repeat(62))
        );
    }

    #[test]
    fn small_fractional_remainder_at_different_scales() {
        use super::Decimal;
        for scale in [19, 38, 45, 46, 72] {
            let rhs = Decimal::from_literal(&format!("0.{:0width$}", 2741, width = scale - 3));
            for value in [2_741_000, 123_456_789, 999_999_999] {
                let lhs = Decimal::from_literal(&format!("-0.{value:0scale$}"));
                let r = value % 2_741_000;
                let sign = if r == 0 { "" } else { "-" };
                let result = lhs.rem_mysql(&rhs).unwrap();
                assert_eq!(result.storage_string(), format!("{sign}0.{r:0scale$}"));
                assert_eq!(result.is_negative(), r != 0);
            }
        }
    }

    #[test]
    fn division_of_short_fractions_keeps_full_words() {
        use super::Decimal;
        for (a, b, expected) in [
            ("0.093039", "-0.03639", "-2.556718878812860676"),
            ("-0.03639", "0.093039", "-0.391126301873407925"),
            ("0.000000001", "999999999", "0.000000000000000001"),
            (
                "999999999",
                "0.000000001",
                "999999999000000000.000000000000000000",
            ),
            ("123456.789", "0.00012", "1028806575.000000000000000000"),
        ] {
            let a = Decimal::from_literal(a);
            let b = Decimal::from_literal(b);
            let (q, warning) = a.div_mysql_with_warning(&b, 4).unwrap();
            assert_eq!(warning, None);
            assert_eq!(q.storage_string(), expected);
        }
    }

    #[test]
    fn division_preserves_small_coefficients_at_wide_scales() {
        use super::Decimal;
        let divisor = Decimal::from_int(7);
        for width in [9usize, 16, 17, 36, 45, 54, 70, 71, 72] {
            for value in [1u128, 9_999_999, 99_999_999, 999_999_999] {
                let a = Decimal::from_literal(&format!("-0.{value:0width$}"));
                let (q, warning) = a.div_mysql_with_warning(&divisor, 4).unwrap();
                let stored = (width + 4).next_multiple_of(9);
                let coeff = value * 10u128.pow((stored - width) as u32) / 7;
                assert_eq!(warning, None);
                assert_eq!(q.storage_string(), format!("-0.{coeff:0stored$}"));
            }
        }
    }

    #[test]
    fn division_overflow_retains_go_leading_words() {
        use super::{Decimal, DecimalCodecWarning};
        let a = Decimal::from_literal(&format!("1{}", "0".repeat(64)));
        let b = Decimal::from_literal("-0.000000000000000000000000000007");
        let (q, status) = a.div_mysql_with_warning(&b, 4).unwrap();
        assert_eq!(status, Some(DecimalCodecWarning::Overflow));
        assert_eq!(q.storage_scale(), 0);
        assert_eq!(q.storage_string(), format!("-{}1428", "142857".repeat(12)));
    }

    #[test]
    fn division_warns_even_when_retained_quotient_is_zero() {
        use super::{Decimal, DecimalCodecWarning};
        let a = Decimal::from_literal(&format!("0.{}1", "0".repeat(65)));
        let b = Decimal::from_literal(&format!("-1{}.1234567890123", "0".repeat(54)));
        let (q, status) = a.div_mysql_with_warning(&b, 4).unwrap();
        assert_eq!(status, Some(DecimalCodecWarning::Truncated));
        assert_eq!(q.storage_scale(), 81);
        assert!(q.is_zero() && !q.is_negative());
    }

    #[test]
    fn division_uses_freed_integer_word_for_display_padding() {
        use super::{Decimal, DecimalCodecWarning};
        let a = Decimal::from_literal("9.000000000001");
        let b = Decimal::from_literal(&format!("0.{}95", "0".repeat(62)));
        let (q, status) = a.div_mysql_with_warning(&b, 4).unwrap();
        assert_eq!(status, Some(DecimalCodecWarning::Truncated));
        assert_eq!(q.storage_scale(), 9);
        assert_eq!(q.scale(), 16);
        assert_eq!(q.to_string(), format!("{}0000000", q.storage_string()));
    }

    #[test]
    fn division_cancels_only_identical_powers_of_ten() {
        use super::Decimal;
        let zeros = "0".repeat(40);
        let a = Decimal::from_literal(&format!("-1{zeros}.000000"));
        let b = Decimal::from_literal(&format!("3{zeros}.000000"));
        let (q, warning) = a.div_mysql_with_warning(&b, 4).unwrap();
        assert_eq!(warning, None);
        assert_eq!(q.storage_string(), "-0.333333333333333333");
        assert_eq!(q.to_string(), "-0.3333333333");
        let c = Decimal::from_literal(&format!("2{zeros}.000001"));
        assert_eq!(
            a.decimal_div(&c, 4).unwrap().storage_string(),
            "-0.499999999999999999"
        );
    }

    #[test]
    fn division_reserves_space_for_tied_leading_words() {
        use super::{Decimal, DecimalCodecWarning};
        let a = Decimal::from_literal("3.516068883976753523184191510174471524");
        let b = Decimal::from_literal("-3.516068883976753523184191510174471525");
        let (q, warning) = a.div_mysql_with_warning(&b, 4).unwrap();
        assert_eq!(warning, Some(DecimalCodecWarning::Truncated));
        assert_eq!(
            q.storage_string(),
            "-0.999999999999999999999999999999999999715591465071361924883882154312339597"
        );
    }

    #[test]
    fn division_of_close_coefficients_retains_both_scales() {
        use super::Decimal;
        let a = Decimal::from_literal("123456789012345678901");
        let b = Decimal::from_literal("123456789012345678902");
        let c = Decimal::from_literal("-123456789012.345678901");
        for (x, y, expected) in [
            (&a, &b, "0.999999999"),
            (&b, &a, "1.000000000"),
            (&c, &a, "-0.000000001000000000"),
            (&a, &c, "-1000000000.000000000000000000"),
        ] {
            let (q, warning) = x.div_mysql_with_warning(y, 4).unwrap();
            assert_eq!(warning, None);
            assert_eq!(q.storage_string(), expected);
        }
    }

    #[test]
    fn integer_quotients_keep_the_full_fraction_word() {
        use super::Decimal;
        let large = 999_999_999_999_999_999;
        for (a, b, stored, shown) in [
            (-1, large, "0.000000000", "0.0000"),
            (-2, 999_999_999, "-0.000000002", "0.0000"),
            (
                large,
                1,
                "999999999999999999.000000000",
                "999999999999999999.0000",
            ),
        ] {
            let (value, warning) = Decimal::from_int(a)
                .div_mysql_with_warning(&Decimal::from_int(b), 4)
                .unwrap();
            assert_eq!(warning, None);
            assert_eq!(value.storage_string(), stored);
            assert_eq!(value.to_string(), shown);
        }
    }

    #[test]
    fn compact_decimal_width_at_integer_boundaries() {
        use super::Decimal;
        for base in [2_u64, 10] {
            let mut power = 1_u64;
            loop {
                for value in [power - 1, power, power + 1, u64::MAX] {
                    let dec = Decimal::from_uint(value);
                    let digits = value.to_string();
                    assert_eq!(dec.coefficient_digits(), digits);
                    assert_eq!(usize::from(dec.integer_digits), digits.len());
                }
                let Some(next) = power.checked_mul(base) else {
                    break;
                };
                power = next;
            }
        }
        let dec = Decimal::from_scaled_i128(-i128::from(u64::MAX), 21);
        assert_eq!(dec.to_string(), "-0.018446744073709551615");
    }

    #[test]
    fn temporal_numbers_preserve_literal_width_and_truncate_fractions() {
        let core = CoreTime::from_date(1, 2, 3, 4, 5, 6, 1_023_456);
        let date = Time::new(core, TimeType::Date, 0).unwrap();
        let timestamp = Time::new(core, TimeType::Timestamp, 3).unwrap();
        for (number, width, text) in [
            (date.to_number(), 8, "10203"),
            (timestamp.to_number(), 14, "10203040506.102"),
            (
                MySqlDuration::from_raw_parts(-1_999, 6).to_number(),
                6,
                "-0.000001",
            ),
            (
                MySqlDuration::from_raw_parts(-1_999, 3).to_number(),
                6,
                "0.000",
            ),
            (MySqlDuration::maximum(0).unwrap().to_number(), 7, "8385959"),
        ] {
            assert_eq!(number.integer_digits, width);
            assert_eq!(number.to_string(), text);
        }
    }
}
