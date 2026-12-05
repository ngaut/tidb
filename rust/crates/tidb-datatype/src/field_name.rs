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

//! Source-shaped field-name authority from `pkg/types/field_name.go`.
use tidb_hack::GoToLower;

/// The string returned by Go's `(*FieldName).String` for a hidden field.
pub const EMPTY_NAME: &str = "EMPTY_NAME";

/// A source-shaped case-insensitive identifier (`ast.CIStr`).
///
/// Go preserves both the spelling supplied by the caller (`O`) and the
/// normalized lookup spelling (`L`). Metadata adapters must not reconstruct
/// one spelling from the other because aliases truncate them independently.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct IdentifierMetadata {
    /// Original/display spelling (`CIStr.O`).
    pub original: String,
    /// Normalized lookup spelling (`CIStr.L`).
    pub lower: String,
}

impl IdentifierMetadata {
    /// Go `CIStr.MemoryUsage` (`ast/model.go:326`): two string headers plus
    /// both spellings.
    #[must_use]
    pub fn memory_usage(&self) -> i64 {
        const SIZE_OF_STRING: i64 = 16;
        SIZE_OF_STRING * 2 + (self.original.len() + self.lower.len()) as i64
    }

    /// Creates the ordinary `ast.NewCIStr` shape for ASCII SQL identifiers.
    ///
    /// Call [`Self::from_parts`] at an AST boundary that already has Go's
    /// one-rune-at-a-time Unicode `strings.ToLower` result. Rust applies full
    /// Unicode lowercasing here, whose expansion behavior is not identical for
    /// a small set of non-ASCII code points.
    pub fn new(original: impl Into<String>) -> Self {
        let original = original.into();
        let lower = original.go_to_lower();
        Self { original, lower }
    }

    /// Preserves an already-supplied `O`/`L` pair exactly.
    pub fn from_parts(original: impl Into<String>, lower: impl Into<String>) -> Self {
        Self {
            original: original.into(),
            lower: lower.into(),
        }
    }
}

/// The five name fields shared by TiDB's executor/protocol adapters.
///
/// Keeping this source-owned core in `tidb-datatype` removes the former
/// executor-local duplicate without making the datatype leaf depend on AST or
/// expression crates.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FieldNameMetadata {
    /// Original table name (`OrigTblName`).
    pub original_table: IdentifierMetadata,
    /// Original column name (`OrigColName`).
    pub original_column: IdentifierMetadata,
    /// Database/schema name (`DBName`).
    pub database: IdentifierMetadata,
    /// Visible table name or alias (`TblName`).
    pub table: IdentifierMetadata,
    /// Visible column name or alias (`ColName`).
    pub column: IdentifierMetadata,
}

/// Complete resolution-relevant `types.FieldName` value.
///
/// Go stores these booleans beside the five names. The metadata core remains
/// separately reusable because executor result fields do not assign
/// resolution flags at that adapter boundary.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FieldName {
    /// Source name spellings.
    pub names: FieldNameMetadata,
    /// Hidden fields stringify as [`EMPTY_NAME`].
    pub hidden: bool,
    /// A non-public column that must not be referenced explicitly.
    pub not_explicit_usable: bool,
    /// A duplicate field retained only for qualified resolution.
    pub redundant: bool,
}

impl FieldName {
    /// Go `FieldName.MemoryUsage` (`types/field_name.go:62`): the five name
    /// spellings plus the three flag bytes.
    #[must_use]
    pub fn memory_usage(&self) -> i64 {
        const SIZE_OF_BOOL: i64 = 1;
        self.names.original_table.memory_usage()
            + self.names.original_column.memory_usage()
            + self.names.database.memory_usage()
            + self.names.table.memory_usage()
            + self.names.column.memory_usage()
            + SIZE_OF_BOOL * 3
    }

    /// Constructs a visible, explicitly usable, non-redundant field.
    pub fn new(names: FieldNameMetadata) -> Self {
        Self {
            names,
            ..Self::default()
        }
    }

    /// Go's `(*FieldName).String`, using normalized (`L`) spellings.
    #[inline]
    pub fn display_name(&self) -> String {
        if self.hidden {
            return EMPTY_NAME.to_owned();
        }
        qualified_name(
            &self.names.database.lower,
            &self.names.table.lower,
            &self.names.column.lower,
        )
    }

    /// Go's `NameSlice.FindAstColName` predicate for one field.
    #[inline]
    pub fn matches_column(&self, column: &QualifiedColumnName) -> bool {
        self.matches_with(column, name_eq)
    }

    #[inline(always)]
    fn matches_with(&self, column: &QualifiedColumnName, eq: impl Fn(&str, &str) -> bool) -> bool {
        (column.database.lower.is_empty() || eq(&column.database.lower, &self.names.database.lower))
            && (column.table.lower.is_empty() || eq(&column.table.lower, &self.names.table.lower))
            && eq(&column.column.lower, &self.names.column.lower)
    }
}

/// AST-column-name spellings accepted by the dependency-free datatype leaf.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct QualifiedColumnName {
    /// Optional schema qualifier.
    pub database: IdentifierMetadata,
    /// Optional table qualifier.
    pub table: IdentifierMetadata,
    /// Required column name.
    pub column: IdentifierMetadata,
}

impl QualifiedColumnName {
    /// Builds the ordinary source shape from original spellings.
    pub fn new(
        database: impl Into<String>,
        table: impl Into<String>,
        column: impl Into<String>,
    ) -> Self {
        Self {
            database: IdentifierMetadata::new(database),
            table: IdentifierMetadata::new(table),
            column: IdentifierMetadata::new(column),
        }
    }

    /// Go's `ast.ColumnName.String` shape used by `FindFieldName` errors.
    #[inline]
    pub fn display_name(&self) -> String {
        qualified_name(&self.database.lower, &self.table.lower, &self.column.lower)
    }
}

#[inline]
fn qualified_name(database: &str, table: &str, column: &str) -> String {
    if database.is_empty() && table.is_empty() {
        return column.to_owned();
    }
    let mut name = String::with_capacity(database.len() + table.len() + column.len() + 2);
    for part in [database, table] {
        if !part.is_empty() {
            name.push_str(part);
            name.push('.');
        }
    }
    name.push_str(column);
    name
}

/// Go's `NameSlice.FindAstColName` over the shared field-name authority.
#[inline]
pub fn contains_column(names: &[FieldName], column: &QualifiedColumnName) -> bool {
    // Fields often share qualifiers. Reject unequal column ends cheaply,
    // but still compare every byte when the ends and qualifiers match.
    if column.column.lower.len() > 16 {
        let want = column.column.lower.as_bytes();
        return names.iter().any(|f| {
            let name = f.names.column.lower.as_bytes();
            name.len() == want.len()
                && name.last_chunk::<8>() == want.last_chunk::<8>()
                && name.first_chunk::<8>() == want.first_chunk::<8>()
                && f.matches_with(column, |a, b| a == b)
        });
    }
    names.iter().any(|name| name.matches_column(column))
}
// Comparing both ends covers each byte of a short identifier.
// Use the ordinary slice comparison for longer names.
#[inline(always)]
fn name_eq(a: &str, b: &str) -> bool {
    #[inline]
    fn ends<const N: usize>(a: &[u8], b: &[u8]) -> bool {
        a.first_chunk::<N>() == b.first_chunk::<N>() && a.last_chunk::<N>() == b.last_chunk::<N>()
    }
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }

    match a.len() {
        0 => true,
        1 => a[0] == b[0],
        2..=3 => ends::<2>(a, b),
        4..=7 => ends::<4>(a, b),
        8..=16 => ends::<8>(a, b),
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_name_keeps_normalized_qualifiers_and_empty_columns() {
        for (db, table, column, want) in [
            ("", "", "Col", "col"),
            ("DB", "", "Col", "db.col"),
            ("", "T", "", "t."),
            ("DB", "T", "Col", "db.t.col"),
        ] {
            let name = QualifiedColumnName::new(db, table, column);
            assert_eq!(name.display_name(), want);
            let mut field = FieldName::new(FieldNameMetadata {
                database: name.database,
                table: name.table,
                column: name.column,
                ..FieldNameMetadata::default()
            });
            assert_eq!(field.display_name(), want);
            field.hidden = true;
            assert_eq!(field.display_name(), EMPTY_NAME);
        }
    }

    #[test]
    fn column_match_checks_every_byte_of_short_and_long_names() {
        for n in 0..=65 {
            let column = QualifiedColumnName::new("", "", "a".repeat(n));
            let mut field = FieldName::new(FieldNameMetadata {
                column: column.column.clone(),
                ..FieldNameMetadata::default()
            });
            assert!(field.matches_column(&column));
            assert!(contains_column(std::slice::from_ref(&field), &column));
            for i in 0..n {
                field.names.column.lower.replace_range(i..i + 1, "b");
                assert!(!field.matches_column(&column));
                assert!(!contains_column(std::slice::from_ref(&field), &column));
                field.names.column.lower.replace_range(i..i + 1, "a");
            }
            field.names.column.lower.push('a');
            assert!(!field.matches_column(&column));
            assert!(!contains_column(std::slice::from_ref(&field), &column));
        }
    }
}
