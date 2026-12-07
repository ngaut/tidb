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

//! M1 `TestKit` optimizer harness checks: `run_test_under_cascades`,
//! `load_table_stats_from_zip`, `flush_stats_delta_and_update`,
//! `handle_next_ddl_event_with_txn`, and planner failpoints.

use crate::support::testkit::*;

#[test]
fn m1_run_test_under_cascades_and_stats_helpers() {
    run_test_under_cascades("TestM1Harness", |tk, cascades, caller| {
        assert_eq!(caller, "TestM1Harness");
        assert!(cascades == "off" || cascades == "on");
        tk.must_exec("drop table if exists t_m1");
        tk.must_exec("create table t_m1(a int primary key, b int, key idx_b(b))");
        tk.handle_next_ddl_event_with_txn();
        tk.must_exec("insert into t_m1 values (1, 10), (2, 20), (3, 30)");
        tk.flush_stats_delta_and_update();
        let plan = tk.must_query_plan_tree("select * from t_m1 where b = 10");
        plan.check_contain("idx_b");
    });
}

#[test]
fn m1_load_table_stats_from_zip_works() {
    let mut tk = TestKit::new();
    tk.must_exec("drop table if exists ab");
    tk.must_exec("create table ab (a int, b int, key idx_ab(a, b))");
    let zip = tidb_testdata::resolve_planner_fixture("core/casetest/cbotest/testdata/stats.zip");
    tk.load_table_stats_from_zip(&zip, "ab.simplified.json");
    let rs = tk.must_query("show stats_meta where table_name = 'ab'");
    assert!(!rs.rows().is_empty(), "expected stats_meta row for ab");
}

#[test]
fn m1_failpoint_mock_random_plan_id_and_check_optimize_count_one() {
    let mut tk = TestKit::new();
    tk.must_exec("drop table if exists t_fp");
    tk.must_exec("create table t_fp(a int)");
    {
        let _guard = enable_failpoint("github.com/pingcap/tidb/pkg/planner/mockRandomPlanID", "return(true)");
        tk.must_query("select * from t_fp").check_empty();
    }
    let sql = "select * from t_fp where a = 1";
    let _guard = enable_failpoint(
        "github.com/pingcap/tidb/pkg/planner/checkOptimizeCountOne",
        &format!("return(\"{sql}\")"),
    );
    tk.must_query(sql).check_empty();
    let err = tk.must_exec_to_err(sql);
    assert!(
        err.error_string().contains("gofail wrong optimizerCnt error"),
        "unexpected error: {}",
        err.error_string()
    );
}
