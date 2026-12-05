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

//! Go `pkg/testkit/testdata`: shared JSON golden-suite loader for Rust TiDB
//! tests.
//!
//! Reads Go's checked-in `*_in.json` / `*_out.json` (and optional `*_xut.json`
//! when `TIDB_TEST_CASCADES=on`) fixtures directly from the repository tree,
//! stripping Go's `(?sm)^\s*//.*?\n` whole-line comments before parsing.

#[cfg(test)]
use tidb_jemalloc as _;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use regex::Regex;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
struct SuiteEntry {
    #[serde(rename = "Name", alias = "name")]
    name: String,
    #[serde(rename = "Cases", alias = "cases", default)]
    cases: Value,
}

/// Go `pkg/testkit/testdata.TestData`: parsed golden input/output suite table.
#[derive(Debug, Clone)]
pub struct TestData {
    input: Vec<SuiteEntry>,
    output: Vec<SuiteEntry>,
    casout: Option<Vec<SuiteEntry>>,
    func_map: HashMap<String, usize>,
    file_path_prefix: Option<PathBuf>,
}

/// Strips Go `testdata.loadTestSuiteCases` whole-line `//` comments
/// (`(?sm)^\s*//.*?\n`, plus a trailing comment line without a final newline).
#[must_use]
pub fn strip_json_comments(raw: &str) -> String {
    static COMMENT_RE: OnceLock<Regex> = OnceLock::new();
    let re = COMMENT_RE.get_or_init(|| {
        Regex::new(r"(?m)^\s*//[^\n]*(?:\n|$)").expect("valid testdata comment regex")
    });
    re.replace_all(raw, "").into_owned()
}

/// Go `testdata.Record()`: enabled when `TIDB_RECORD=1`.
#[must_use]
pub fn is_record_mode() -> bool {
    std::env::var("TIDB_RECORD").ok().as_deref() == Some("1")
}

/// Whether the optional Cascades golden diagnostic mode (`TIDB_TEST_CASCADES=on`)
/// is active.
#[must_use]
pub fn cascades_mode_enabled() -> bool {
    std::env::var("TIDB_TEST_CASCADES")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("on"))
}

/// Go `testdata.OnRecord(updateFunc)`: executes `f` only when [`is_record_mode`]
/// is true.
pub fn on_record(f: impl FnOnce()) {
    if is_record_mode() {
        f();
    }
}

/// Go `testdata.ConvertRowsToStrings(rows)`: formats each row as cells joined
/// by a single space (matching Go's `fmt.Sprintf("%v", row)[1..len-1]`).
#[must_use]
pub fn convert_rows_to_strings(rows: &[Vec<String>]) -> Vec<String> {
    rows.iter().map(|row| row.join(" ")).collect()
}

/// Returns the repository root directory (parent of `rust/` and `pkg/`).
#[must_use]
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.."))
}

/// Resolves a fixture path relative to `pkg/planner/`, preferring any Go-master
/// delta mirrored under `rust/testport/go_master_planner_testdata/`.
#[must_use]
pub fn resolve_planner_fixture(rel_after_planner: &str) -> PathBuf {
    let root = repo_root();
    let mirrored = root
        .join("rust/testport/go_master_planner_testdata")
        .join(rel_after_planner);
    if mirrored.exists() {
        return mirrored;
    }
    root.join("pkg/planner").join(rel_after_planner)
}

fn parse_entries(raw: &str, label: &str) -> Result<Vec<SuiteEntry>, String> {
    let cleaned = strip_json_comments(raw);
    serde_json::from_str(&cleaned).map_err(|err| format!("testdata: parse {label}: {err}"))
}

fn read_entries(path: &Path) -> Result<Vec<SuiteEntry>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|err| format!("testdata: read {}: {err}", path.display()))?;
    parse_entries(&raw, &path.display().to_string())
}

impl TestData {
    /// Go `testdata.loadTestSuiteData(dir, suiteName, cascades...)`: loads
    /// `<dir>/<suite_name>_in.json`, `<dir>/<suite_name>_out.json`, and when
    /// `load_cascades` is true (or `TIDB_TEST_CASCADES=on`),
    /// `<dir>/<suite_name>_xut.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if any required file cannot be read, contains invalid
    /// JSON, or has mismatched suite counts or suite names.
    pub fn load_suite(
        dir: impl AsRef<Path>,
        suite_name: &str,
        load_cascades: bool,
    ) -> Result<Self, String> {
        let prefix = dir.as_ref().join(suite_name);
        let in_path = PathBuf::from(format!("{}_in.json", prefix.display()));
        let out_path = PathBuf::from(format!("{}_out.json", prefix.display()));
        let xut_path = PathBuf::from(format!("{}_xut.json", prefix.display()));

        let input = read_entries(&in_path)?;
        let output = read_entries(&out_path)?;
        let casout = if load_cascades || cascades_mode_enabled() {
            Some(read_entries(&xut_path)?)
        } else {
            None
        };
        Self::build(input, output, casout, Some(prefix))
    }

    /// Loads a Go planner golden suite under `pkg/planner/<rel_dir_after_planner>`,
    /// resolving each individual file (`_in.json`, `_out.json`, `_xut.json`)
    /// from `rust/testport/go_master_planner_testdata/` first and falling back
    /// to `pkg/planner/`.
    ///
    /// # Errors
    ///
    /// Returns an error if any required fixture file cannot be read or fails
    /// structural validation.
    pub fn load_planner_suite(
        rel_dir_after_planner: &str,
        suite_name: &str,
        load_cascades: bool,
    ) -> Result<Self, String> {
        let dir = rel_dir_after_planner.trim_end_matches('/');
        let in_path = resolve_planner_fixture(&format!("{dir}/{suite_name}_in.json"));
        let out_path = resolve_planner_fixture(&format!("{dir}/{suite_name}_out.json"));
        let xut_path = resolve_planner_fixture(&format!("{dir}/{suite_name}_xut.json"));

        let input = read_entries(&in_path)?;
        let output = read_entries(&out_path)?;
        let casout = if load_cascades || cascades_mode_enabled() {
            Some(read_entries(&xut_path)?)
        } else {
            None
        };
        let prefix = out_path
            .parent()
            .map(|p| p.join(suite_name));
        Self::build(input, output, casout, prefix)
    }

    /// Parses golden suite data directly from in-memory JSON strings (for
    /// example via `include_str!`).
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON is malformed or suite names/counts differ.
    pub fn from_strs(
        in_json: &str,
        out_json: &str,
        xut_json: Option<&str>,
    ) -> Result<Self, String> {
        let input = parse_entries(in_json, "<in_json>")?;
        let output = parse_entries(out_json, "<out_json>")?;
        let casout = match xut_json {
            Some(raw) => Some(parse_entries(raw, "<xut_json>")?),
            None => None,
        };
        Self::build(input, output, casout, None)
    }

    fn build(
        input: Vec<SuiteEntry>,
        output: Vec<SuiteEntry>,
        casout: Option<Vec<SuiteEntry>>,
        file_path_prefix: Option<PathBuf>,
    ) -> Result<Self, String> {
        if input.len() != output.len() {
            return Err(format!(
                "Number of test input cases {} does not match test output cases {}",
                input.len(),
                output.len()
            ));
        }
        if let Some(ref cas) = casout {
            if input.len() != cas.len() {
                return Err(format!(
                    "Number of test input cases {} does not match test casout cases {}",
                    input.len(),
                    cas.len()
                ));
            }
        }
        let mut func_map = HashMap::with_capacity(input.len());
        for (i, entry) in input.iter().enumerate() {
            func_map.insert(entry.name.clone(), i);
            if entry.name != output[i].name {
                return Err(format!(
                    "Input name of the {i}-case {} does not match output {}",
                    entry.name, output[i].name
                ));
            }
            if let Some(ref cas) = casout {
                if entry.name != cas[i].name {
                    return Err(format!(
                        "Input name of the {i}-case {} does not match casout {}",
                        entry.name, cas[i].name
                    ));
                }
            }
        }
        Ok(Self {
            input,
            output,
            casout,
            func_map,
            file_path_prefix,
        })
    }

    /// Returns the ordered list of suite names in this fixture.
    #[must_use]
    pub fn suite_names(&self) -> Vec<&str> {
        self.input.iter().map(|entry| entry.name.as_str()).collect()
    }

    /// Returns the file path prefix used when loading from disk, if any.
    #[must_use]
    pub fn file_path_prefix(&self) -> Option<&Path> {
        self.file_path_prefix.as_deref()
    }

    /// Returns the raw input and output JSON `Cases` values for `case_name`.
    ///
    /// # Panics
    ///
    /// Panics if `case_name` does not exist or if `cascades == "on"` was
    /// requested without loading `*_xut.json`.
    #[must_use]
    pub fn load_raw_cases_by_name(&self, case_name: &str, cascades: &str) -> (&Value, &Value) {
        let idx = *self
            .func_map
            .get(case_name)
            .unwrap_or_else(|| panic!("testdata: missing case suite {case_name:?}"));
        let in_val = &self.input[idx].cases;
        let out_val = if cascades == "on" {
            &self
                .casout
                .as_ref()
                .unwrap_or_else(|| {
                    panic!("testdata: cascades=\"on\" requested for {case_name:?} but *_xut.json was not loaded")
                })[idx]
                .cases
        } else {
            &self.output[idx].cases
        };
        (in_val, out_val)
    }

    /// Go `(*TestData).LoadTestCasesByName`: deserializes input and expected
    /// output cases for `case_name`. Pass `cascades = "off"` (or `""`) for
    /// standard `*_out.json`, or `"on"` for `*_xut.json`.
    ///
    /// # Panics
    ///
    /// Panics if `case_name` is missing or deserialization fails.
    #[must_use]
    pub fn load_cases_by_name<In, Out>(&self, case_name: &str, cascades: &str) -> (In, Out)
    where
        In: DeserializeOwned,
        Out: DeserializeOwned,
    {
        let (in_val, out_val) = self.load_raw_cases_by_name(case_name, cascades);
        let input: In = serde_json::from_value(in_val.clone()).unwrap_or_else(|err| {
            panic!("testdata: deserialize input for {case_name:?}: {err}")
        });
        let output: Out = serde_json::from_value(out_val.clone()).unwrap_or_else(|err| {
            panic!("testdata: deserialize output for {case_name:?}: {err}")
        });
        (input, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_comments_and_parse_mixed_case_keys() {
        let in_json = r#"
// leading comment
[
  {
    "name": "TestAlpha",
    // inline whole-line comment
    "cases": ["select 1", "select 2"]
  }
]
// trailing comment"#;
        let out_json = r#"
[
  {
    "Name": "TestAlpha",
    "Cases": [
      {"SQL": "select 1", "Plan": ["Projection_3 root 1.00"]},
      {"SQL": "select 2", "Plan": ["Projection_4 root 1.00"]}
    ]
  }
]
"#;
        let td = TestData::from_strs(in_json, out_json, None).expect("parse suite");
        assert_eq!(td.suite_names(), vec!["TestAlpha"]);
        let (inputs, outputs): (Vec<String>, Vec<Value>) =
            td.load_cases_by_name("TestAlpha", "off");
        assert_eq!(inputs, vec!["select 1", "select 2"]);
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0]["SQL"], "select 1");
    }

    #[test]
    fn rejects_mismatched_suite_names() {
        let err = TestData::from_strs(
            r#"[{"Name":"TestA","Cases":[]}]"#,
            r#"[{"Name":"TestB","Cases":[]}]"#,
            None,
        )
        .unwrap_err();
        assert!(err.contains("does not match output"), "{err}");
    }

    #[test]
    fn loads_from_disk_and_cascades_xut() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("demo_in.json"),
            r#"[{"Name":"TestDemo","Cases":["q1"]}]"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("demo_out.json"),
            r#"[{"Name":"TestDemo","Cases":["volcano"]}]"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("demo_xut.json"),
            r#"[{"Name":"TestDemo","Cases":["cascades"]}]"#,
        )
        .unwrap();

        let td = TestData::load_suite(dir.path(), "demo", true).expect("load suite");
        let (in1, out1): (Vec<String>, Vec<String>) = td.load_cases_by_name("TestDemo", "off");
        let (in2, out2): (Vec<String>, Vec<String>) = td.load_cases_by_name("TestDemo", "on");
        assert_eq!(in1, vec!["q1"]);
        assert_eq!(out1, vec!["volcano"]);
        assert_eq!(in2, vec!["q1"]);
        assert_eq!(out2, vec!["cascades"]);
    }

    #[test]
    fn convert_rows_joins_cells_with_single_space() {
        let rows = vec![
            vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            vec!["1".to_owned()],
        ];
        assert_eq!(convert_rows_to_strings(&rows), vec!["a b c", "1"]);
    }

    #[test]
    fn loads_real_planner_suite_and_mirrored_delta() {
        // Unchanged fixture from pkg/planner/util/fixcontrol/testdata
        let fix = TestData::load_planner_suite("util/fixcontrol/testdata", "fix_control_suite", false)
            .expect("load fix_control_suite");
        assert_eq!(fix.suite_names(), vec!["TestFixControl"]);

        // Go-master-added fixture from rust/testport/go_master_planner_testdata
        let ci = TestData::load_planner_suite(
            "core/casetest/cbotest/testdata",
            "clustered_index",
            false,
        )
        .expect("load clustered_index");
        assert!(!ci.suite_names().is_empty());
    }
}
