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

//! M1 shared planner test harness verification: `stringer::{to_string_logical,
//! fd_to_string}` and `test_support::LogicalTestRunner` over `coretestsdk`.

use tidb_planner::stringer::{fd_to_string, to_string_logical};
use tidb_planner::test_support::LogicalTestRunner;
use tidb_planner_core_rule::flags;
use tidb_planner_coretestsdk::create_planner_suite_elems;

#[test]
fn m1_coretestsdk_logical_build_optimize_and_stringer() {
    let suite = create_planner_suite_elems();
    let runner = LogicalTestRunner::new();
    let (lp, _flag) = runner
        .build_logical_plan(suite.get_is(), "select a from t where b = 1")
        .expect("build logical plan against coretestsdk table t");
    let opt = runner
        .logical_optimize(
            flags::PREDICATE_PUSH_DOWN | flags::PRUNE_COLUMNS | flags::PRUNE_COLUMNS_AGAIN,
            lp,
        )
        .expect("logical optimize");
    let text = to_string_logical(&opt);
    assert!(text.contains("DataScan(t)"), "unexpected ToString: {text}");
    assert!(text.contains("Projection"), "unexpected ToString: {text}");
    let fd = fd_to_string(&opt);
    assert!(fd.contains("{"), "unexpected FDToString: {fd}");
}

#[test]
fn m1_testdata_loads_plan_suite_unexported() {
    let td = tidb_testdata::TestData::load_planner_suite(
        "core/testdata",
        "plan_suite_unexported",
        false,
    )
    .expect("load plan_suite_unexported");
    let (inputs, outputs): (Vec<String>, Vec<String>) =
        td.load_cases_by_name("TestPredicatePushDown", "off");
    assert!(!inputs.is_empty());
    assert_eq!(inputs.len(), outputs.len());
}
