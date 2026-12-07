# Port 100% of Go TiDB Master Optimizer Module Tests to Rust TiDB

This ExecPlan is a living document. Keep `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` up to date as work proceeds.

Reference: `PLANS.md` at repository root; this plan must be maintained according to it and the stricter repository policies in `AGENTS.md` and `docs/design/2026-07-11-tidb-rust-rewrite.md`.

## Purpose / Big Picture

After completing this ExecPlan, every test in Go TiDB's optimizer module (`pkg/planner/**` and `tests/integrationtest/t/planner/**` on `pingcap/tidb` `master` as of `86e528b330bf`, 2026-12-05) will have either a faithfully ported, passing Rust test preserving its Go source test name and golden `testdata` table, or an audited, code-verified explicit disposition recorded in the repository's automated audit script.

Concretely, a contributor or CI pipeline running from `rust/` will be able to:

1. Execute all **1,076 live Go `pkg/planner/**` `Test*` functions** (out of 1,098 real tests, with the remaining 22 tests in dead Cascades v1 `memo`/`implementation` and Go AST code generators explicitly dispositioned and covered by Rust equivalents) through `cargo nextest run --locked --cargo-profile gate` against `tidb-planner*` crates and `tidb-session`.
2. Execute all **46 Go golden `testdata/*_{in,out}.json` suites (252 named suites, 3,144 golden cases)** directly against Go's checked-in JSON fixtures via a single shared `TestData` loader rather than hand-curated partial samples.
3. Replay all **51 `tests/integrationtest/t/planner/**` topics** plus the **2 optimizer-adjacent unenrolled topics** (`explain_generate_column_substitute` and `index_merge`) through `cargo test -p tidb-server --lib integration_corpus_matches_recordings -- --ignored` with zero unapproved divergences against Go master recordings.
4. Run the **284 Go optimizer benchmarks** via Cargo benchmark targets (`cargo bench --no-run` in CI; selectable Criterion benchmarks on demand) and enforce zero silent regressions via `python3 -I rust/scripts/go-planner-test-audit.py --check <go-master-tree>`.

## Progress

- [x] (2026-12-05 10:35Z) Completed full baseline audit comparing `ngaut/tidb` (`hparser-integration` @ `5f7a6979`) against Go branch base (`b94006d3abf`) and Go upstream `pingcap/tidb` (`master` @ `86e528b330bf`): cataloged 210 `*_test.go` files, 1,098 real `Test*` functions (+ 49 `TestMain`), 284 `Benchmark*` functions, 46 `*_in.json`/`*_out.json` pairs (252 suites, 3,144 cases), 39 legacy `*_xut.json` files, 15 stats/fixture JSONs, 51 `tests/integrationtest/t/planner/**` topics, and 24 production failpoints.
- [x] (2026-12-05 11:30Z) M0: Synced the 13 Go master `pkg/planner/**/testdata/*` delta fixtures under `rust/testport/go_master_planner_testdata/` with `MANIFEST.json`, and added automated audit script `rust/scripts/go-planner-test-audit.py`, `go-planner-test-audit.dispositions.json`, and `go-planner-test-audit.baseline` ratchet (initial baseline: 831 unported tests / 267 matched including crate-internal `tests_*.rs` and `*_tests.rs` suites; 37 unloaded golden `*_out.json` files, 229 uncovered suites, 2,824 uncovered cases; 13 unenrolled planner integration topics; 284 unported benchmarks).
- [x] (2026-12-05 12:33Z) M1: Built shared optimizer test infrastructure — new workspace crate `tidb-testdata` (`TestData::{load_suite, load_planner_suite}`, `resolve_planner_fixture`, `strip_json_comments`, `on_record`, `convert_rows_to_strings`, `cascades_mode_enabled`), `tidb_planner::stringer` (`to_string_logical`, `to_string_physical`, `fd_to_string`) and `tidb_planner::test_support` (`LogicalTestRunner`, `build_logical_plan_for_test`, `logical_optimize_for_test`), `tidb_session::testkit` helpers (`run_test_under_cascades[_with_tiflash]`, `load_table_stats_from_{json,zip}`, `handle_next_ddl_event_with_txn`, `flush_stats_delta_and_update`, `set_stats_lease_for_test`, `must_query_plan_tree`), refactored 3 existing ad-hoc JSON loaders onto `tidb-testdata`, and wired all 6 missing non-masking planner failpoints (`go-failpoint-audit` baseline tightened 119 -> 114).
- [ ] M2: Complete pure IR, operator, rule, property, `funcdep`, `fixcontrol`, `joinorder`, and utility unit suites (28 Go files; 107 real tests: 45 matched, 62 remaining; 2 golden JSONs / 15 cases).
- [ ] M3: Complete cardinality, statistics loading, cost model v2, and CBO suites (14 Go files; 107 real tests: 41 matched, 66 remaining; 5 golden JSONs / 367 cases).
- [ ] M4: Complete `pkg/planner/core` root unit/integration tests, `issuetest`, and `core/tests/*` suites (45 Go files; 266 real tests: 57 matched, 209 remaining; 2 golden JSONs / 423 cases including `plan_suite_unexported_{in,out}.json`).
- [ ] M5: Complete `pkg/planner/core/casetest/*` golden plan suites (`physicalplantest`, `dag`, `rule`, `binaryplan`, `flatplan`, `windows`, `pushdown`, `join`, `correlated`, `scalarsubquery`, `parallelapply`, `schema`, and casetest root; 45 Go files; 141 real tests: 13 matched, 128 remaining; 22 golden JSONs / 1,235 cases).
- [ ] M6: Complete index, partial index, index-merge, partition pruning, optimizer hint, and vector-search suites (16 Go files; 68 real tests: 14 matched, 54 remaining; 7 golden JSONs / 615 cases).
- [ ] M7: Complete TiFlash, MPP, EnforceMPP, runtime-filter generator, and analytical workload (`tpch`, `tpcds`, `ch`) suites (14 Go files; 61 real tests: 8 matched, 53 remaining; 6 golden JSONs / 365 cases).
- [ ] M8: Complete prepared plan cache, non-prepared plan cache, instance plan cache, and `core/tests/prepare` suites (18 Go files; 121 real tests: 4 matched, 117 remaining; 1 golden JSON / 122 cases).
- [ ] M9: Complete `indexadvisor` (48 tests across 6 Go files) and `mview` remainder (1 remaining internal test out of 44 total mview tests; 12 Go files total, 92 real tests: 43 matched, 49 remaining).
- [ ] M10: Port Go master (July–Dec 2026) new optimizer subsystems and their test suites: Masking Policy planner integration (100 tests across 5 dedicated files + 2 core tests), Full Outer Join (`casetest/fulljoin`: 11 tests + `TestFullOuterJoinSyntaxUnsupported`), `EXPLAIN [ANALYZE] FORMAT='ru'` (4 tests + 1 golden JSON), Skip Index Scan (`SKIP_INDEX_SCAN`), TiFlash LM filter hint, and duplicate expression index binding (9 dedicated files, 113 new tests + drift items in earlier milestones).
- [ ] M11: Enroll all 11 remaining `tests/integrationtest/t/planner/**` topics and 2 optimizer-adjacent topics (`explain_generate_column_substitute`, `index_merge`) in `rust/difftests/result-tests/src/enrolled_topics.rs`, and reconcile all 5 drifted enrolled `planner/*` topics against Go master recordings.
- [ ] M12: Port all 284 Go optimizer benchmarks as Cargo benchmarks, lock formal dispositions for the 22 dead Cascades v1 (`memo`/`implementation`) and Go codegen (`generator/*`) tests, run optional Cascades-on (`*_xut.json`) diagnostic audit, and tighten `go-planner-test-audit.py` baseline to 0 unported tests.

## Surprises & Discoveries

- Observation: `testkit.RunTestUnderCascades`, `RunTestUnderCascadesWithDomain`, and `RunTestUnderCascadesAndDomainWithSchemaLease` on Go master (`pingcap/tidb`) only run Cascades `"off"` (`WithCascades(false)`), not `"on"`.
  Evidence: `pkg/testkit/mockstore.go:79-151` defines `options := []struct{ name string; opt TestOption }{{"off", WithCascades(false)}}`. Consequently, all 316 Go tests using `RunTestUnderCascades*` validate classic Volcano optimizer output (`*_out.json`), not legacy `*_xut.json` files, and are not blocked on Cascades v2 physical rule completeness.

- Observation: Go upstream master deleted all 17 unit test files under `pkg/planner/cascades/**` plus `pkg/planner/core/casetest/cascades/**` and `pkg/planner/optimize_engine_rounds_test.go`, while Rust `tidb-planner` already ported and retains the Cascades v2 unit tests.
  Evidence: Diff of `ngaut/tidb/pkg/planner` (July 2026 base) vs. `pingcap/tidb/pkg/planner` (Dec 2026 master) shows 32 removed files, 30 of which are `cascades/**/_test.go`, `cascades/old/testdata/*.json`, and `core/casetest/cascades/**`. Rust retains `rust/crates/tidb-planner/src/cascades/tests.rs` (614 LOC) and `rust/crates/tidb-planner-cascades-base/tests/` (510 LOC).

- Observation: `pkg/planner/memo` (17 tests) and `pkg/planner/implementation` (1 test) are dead Cascades v1 packages unreachable from `cmd/tidb-server` on Go master.
  Evidence: Grepping non-test Go files across `pingcap/tidb/pkg/` for imports of `pkg/planner/memo` and `pkg/planner/implementation` returns only `pkg/planner/cascades/old/*.go` and `pkg/planner/implementation/*.go`; `pkg/planner/core/optimizer.go` calls `pkg/planner/cascades` (v2), which uses `pkg/planner/cascades/memo`.

- Observation: Rust TiDB already ports 100% of Go's 35 logical optimizer rules (`OPT_RULE_LIST`) and 100% of `coretestsdk` mock tables (`create_planner_suite_elems`), yet executes only 10.2% of Go's golden JSON planner cases (320 of 3,144 cases across 9 of 46 `*_out.json` files).
  Evidence: `rust/crates/tidb-planner/src/rule/mod.rs:299-376` maps all 35 `RuleId` variants to `Some(...)`; `rust/crates/tidb-planner-coretestsdk/src/lib.rs:1124` implements `create_planner_suite_elems()`. However, `pkg/planner/core/stringer.go` (`ToString` / `FDToString`) is unported and no shared `testdata::TestData` loader exists, leaving 37 of 46 `*_out.json` files unloaded (including `plan_suite_unexported_out.json` with 415 cases).

- Observation: Masking policy DDL, AST, model, metadata, and infoschema are already ported in Rust (`tidb-ddl`, `tidb-model`, `tidb-infoschema`, `tidb-domain-core`), but planner-side masking enforcement has zero lines ported, blocking 100 Go master tests.
  Evidence: Searching `rust/crates/tidb-planner*` for `masking_policy` or `MaskingPolicy` returns 0 hits, while `pingcap/tidb/pkg/planner/core/` adds `masking_policy_projection.go` (984 LOC), `masking_policy_restrict.go` (655 LOC), and `masking_policy_expr_cache.go` (199 LOC), tested by 98 tests in dedicated files plus 2 tests in `logical_plans_test.go` and `physical_plan_test.go`.

- Observation: `tidb-planner-indexadvisor` has 2,067 lines of Rust production code and zero tests inside the crate, while `tidb-session/src/tests_index_advisor.rs` covers only 9 hand-curated scenarios against Go's 48 tests across 6 files.
  Evidence: `rust/crates/tidb-planner-indexadvisor/src/` contains 5 files (`algorithm.rs`, `lib.rs`, `model.rs`, `options.rs`, `query.rs`) with 0 `#[test]` attributes; Go `pkg/planner/indexadvisor/` contains 6 `*_test.go` files totaling 2,285 LOC and 48 `Test*` functions.

- Observation: `pkg/planner/core/runtime_filter_generator.go` (257 LOC) is not ported in Rust.
  Evidence: Grepping `rust/crates/tidb-planner*` for `RuntimeFilter` finds only the enum variant `RuntimeFilter` in `rust/crates/tidb-planner-core-operator-logicalop/src/tikv_scan_spec.rs:109`.

- Observation: `pkg/planner/core/casetest/planstats/plan_stats_test.go` enables failpoint paths `github.com/pingcap/tidb/pkg/planner/core/assertSyncWaitFailed` and `github.com/pingcap/executor/assertSyncStatsFailed`, whereas Go's production inject site lives at `pkg/planner/core/rule/rule_collect_plan_stats.go:348` (already ported at `rust/crates/tidb-planner-core-rule/src/rule_collect_plan_stats.rs:134`).
  Evidence: Verified by grepping `failpoint.Inject` across `pingcap/tidb/pkg/planner` and `failpoint.Enable` in `plan_stats_test.go`.

- Observation: `github.com/pingcap/tidb/pkg/statistics/mockQueryBytesMaxUint64` is already ported in `rust/crates/tidb-stats/src/cmsketch.rs:408`, and `tidb-topsql::mock_high_cpu_load` already exists in leaf crate `tidb-topsql`. Of the 6 newly wired non-masking planner failpoints, 5 exist in the repo's Go snapshot (dropping `go-failpoint-audit` missing count from 119 to 114) and `afterCheckSchemaReadOnlyWithoutMDL` is Go-master-only.
  Evidence: `python3 -I rust/scripts/go-failpoint-audit.py --check` (`114 missing of 858, none above baseline`).
- Observation: `go-port-census.py` ratchets `StmtContextData` fields (`6.stmt_context_fields = 301`), so passing the original SQL text into `optimize.rs` for `checkOptimizeCountOne` without regressing the census is cleanly handled via a scoped thread-local `CurrentOriginalSqlGuard` entered by `Session::run`.
  Evidence: `python3 -I rust/scripts/go-port-census.py --check` (`6.stmt_context_fields: 301`, zero regressions).

## Decision Log

- Decision: Target Go TiDB `master` (`pingcap/tidb` @ `86e528b330bf`, 2026-12-05) as the authoritative test inventory, rather than stopping at `ngaut/tidb`'s July 2026 merge-base (`b94006d3abf`).
  Rationale: The user explicitly requested comparison with Go master upstream, and `ngaut/tidb` is already actively tracking Go master (commits `11037fe6`, `fab1f706`, `37bfefe9`, `f96a3861`, `83c07890`, `8311e7fd`, plus 43/44 Materialized View planner tests already ported from Go master). Separating Go-master-only new subsystems into M10 keeps Milestones M1–M9 unblocked on July–Dec production parity while guaranteeing 100% Go master closure by M10–M12.
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Place pure IR / `coretestsdk` / operator / rule unit tests in their owning planner crate (`tidb-planner/tests/all.rs` or crate-local `#[cfg(test)]` modules), and place all SQL-level `TestKit` tests (`pkg/planner/core/casetest/**`, `pkg/planner/core/tests/**`, `pkg/planner/cardinality` SQL tests, `pkg/planner/indexadvisor` SQL tests, `pkg/planner/core/integration_test.go`) in `tidb-session/tests/all.rs` (grouped into per-Go-package submodules under `rust/crates/tidb-session/tests/planner_port/`).
  Rationale: `tidb-planner` sits below `tidb-executor` and `tidb-session` in the Cargo DAG and cannot depend on `tidb-session::testkit` without creating a dependency cycle. Registering modules under `tests/all.rs` follows `rust/scripts/README.md` (single linked test binary, jemalloc + `tidb_planner_init::link!()` once, fast incremental link times) while keeping one recognizable Rust module per Go `*_test.go` file per `docs/design/2026-07-11-tidb-rust-rewrite.md`.
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Read Go's checked-in `pkg/planner/**/testdata/*_{in,out}.json` and stats fixture files directly via a shared `tidb_session::testkit::testdata::TestData` loader (using `CARGO_MANIFEST_DIR`-relative paths or `include_str!`) instead of duplicating 3+ MB of JSON into `rust/`, and sync any missing/updated Go master testdata files into `pkg/planner/**/testdata/` (or a versioned mirror directory `rust/testport/go_master_planner_testdata/` if modifying `pkg/` is deferred until Go merge).
  Rationale: Zero fixture drift and zero manual transcription errors. Mirroring only the 13 Go-master-added/changed testdata files under `rust/testport/go_master_planner_testdata/` avoids touching Go/Bazel files (`make bazel_prepare` gate in `AGENTS.md`) until `ngaut/tidb` merges Go master into `pkg/`, while allowing Rust tests to validate against Go master's exact golden outputs immediately.
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Preserve exact Go `TestXxx` names via a doc-comment header (`/// Go port of \`pkg/planner/...:TestXxx\`.`) AND snake_case function names (`fn test_xxx()`), never collapsing multiple Go tests into one unnamed behavioral test.
  Rationale: Directly enforces `docs/design/2026-07-11-tidb-rust-rewrite.md` lines 82–84 ("Preserve source test names and tables during the first pass so missing work is visible from the directory tree and ordinary test output") and enables deterministic verification by `rust/scripts/go-planner-test-audit.py`.
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Assign explicit equivalent dispositions (not blind line-by-line ports) to two non-live Go test groups totaling 22 tests: (a) `pkg/planner/memo` (17 tests) and `pkg/planner/implementation` (1 test), which are dead Cascades v1 packages unreferenced by `cmd/tidb-server` and superseded by `tidb-planner/src/cascades/` + `src/cascades/tests.rs`; and (b) `pkg/planner/core/generator/{hash64_equals,plan_cache,shallow_ref}` (4 tests), which test Go `go generate` AST generators replaced in Rust by native traits/derives verified in `tidb-planner/tests/logicalop_hash64_*` and `physicalop_memory_trace_clone_stream_count_source.rs`.
  Rationale: `docs/design/2026-07-11-tidb-rust-rewrite.md` line 42 defines whole-package completion as "transcreated or given an explicit equivalent disposition". Porting dead Go v1 memo structs or Go AST code generators into Rust would introduce dead code forbidden by `rust/scripts/go-port-census.py` ("claimed Go functions with no caller outside tests").
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Mirror Go master's `RunTestUnderCascades` default (`cascades = "off"`, comparing against `*_out.json`) in M1–M10, and add an opt-in environment variable `TIDB_TEST_CASCADES=on` that exercises the 39 legacy `*_xut.json` suites as a diagnostic track in M12.
  Rationale: Matches Go master's own CI behavior without blocking volcano parity, while preserving observability into Rust's Cascades v2 engine (`tidb-planner/src/cascades/`).
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Never approximate or weaken a golden expectation to force a Rust test green. When a ported Go test exposes a real optimizer bug or divergence against Go master, fix the owning Rust planner/expression/session code first, cite the Go source/commit in the fix, and verify the ported test fails before the fix and passes after it.
  Rationale: Required by `AGENTS.md` Non-negotiable #1, #2, #5 and `rust/README.md` ("Unsupported behavior fails before mutation; it is never approximated with a locally convenient rule to make a golden pass").
  Date/Author: 2026-12-05 / Antigravity review

- Decision: Expose the shared `TestData` JSON harness as a dedicated lightweight workspace crate `rust/crates/tidb-testdata` rather than inside `tidb-session::testkit`.
  Rationale: Both `tidb-planner` (for `plan_suite_unexported`, `coretestsdk` unit tests) and `tidb-session` (for SQL integration suites) plus `tidb-planner-cardinality` and `tidb-fixcontrol` need `TestData` without creating a circular dependency on `tidb-session`.
  Date/Author: 2026-12-05 / Antigravity
- Decision: Add `tidb-failpoint = { path = "../tidb-failpoint", features = ["failpoints"] }` to `tidb-planner`'s `[dev-dependencies]` and extract `stats.zip` entries in memory via `unzip -p`.
  Rationale: Unifies Cargo's feature graph between `tidb-planner` and `tidb-session` tests (preventing double compilation of workspace crates) and avoids temp-file races when multiple nextest processes read `stats.zip`.
  Date/Author: 2026-12-05 / Antigravity

## Outcomes & Retrospective

Baseline (2026-12-05, pre-execution):
- `pkg/planner/**` Go master inventory: 210 `*_test.go` files (81,917 LOC), 1,098 real `Test*` functions (+ 49 `TestMain`), 284 `Benchmark*` functions, 46 golden `testdata/*_{in,out}.json` suites (252 named suites, 3,144 cases), 15 stats/fixture JSONs.
- Current Rust parity (M0 verified by `rust/scripts/go-planner-test-audit.py`): 267 / 1,098 Go `Test*` functions matched (24.3%, including crate-internal `tests_*.rs` and `*_tests.rs` modules; 831 unported), 9 / 46 `*_out.json` files loaded (23 / 252 suites, 320 / 3,144 cases = 10.2%), 0 / 284 benchmarks, 40 / 53 planner + adjacent integration topics enrolled (5 drifted on Go master).
- Target state at completion of M12: 1,076 / 1,076 live Go `Test*` functions ported and green + 22 explicitly dispositioned = 1,098 / 1,098 accounted (100%); 46 / 46 golden `*_out.json` files (252 / 252 suites, 3,144 / 3,144 cases) passing; 51 / 51 `planner/*` + 2 optimizer-adjacent integration topics enrolled and passing; 284 / 284 benchmarks compiling and runnable; `go-planner-test-audit.py --check` passing with zero unmapped tests.

This section will be updated after each milestone closes with actual bugs uncovered, fixes landed, and runtime timings.

## Context and Orientation

This repository (`ngaut/tidb`, branch `hparser-integration`) contains both the original Go TiDB source tree under `pkg/` and `tests/` (branched from Go TiDB around `b94006d3abf`, July 2026) and a standalone Rust rewrite of the TiDB SQL layer under `rust/`. Go and Rust never link into the same binary; cross-language compatibility is verified by porting Go packages and their original tests, plus replaying Go's mysqltest integration corpus (`tests/integrationtest/t/**` against `tests/integrationtest/r/**`).

Key terms used throughout this plan:

- **Go upstream master (`<gomaster>`)**: A local checkout of `https://github.com/pingcap/tidb` at `master` (audited at `86e528b330bf`). Pass its path to audit scripts such as `rust/scripts/go-func-drift.py <gomaster>` and the new `rust/scripts/go-planner-test-audit.py <gomaster>`.
- **Volcano vs. Cascades optimizer**: TiDB's classic rule-based logical optimization (`OPT_RULE_LIST`, 35 rules) followed by top-down memoized physical enumeration (`find_best_task`) is called Volcano (default, `tidb_enable_cascades_planner = off`). TiDB's newer memo-group search framework (`pkg/planner/cascades`, ported in `rust/crates/tidb-planner/src/cascades/`) is Cascades v2 (`tidb_enable_cascades_planner = on`).
- **`testdata` golden suite (`*_in.json` / `*_out.json`)**: Go's `pkg/testkit/testdata` format. Each `*_in.json` is a JSON array of `{"Name": "TestFoo", "Cases": [...]}` objects (allowing `//` whole-line comments stripped before parsing); the paired `*_out.json` holds expected outputs (`Plan`, `SQL`, `Result`, `Warn`, or compact `ToString` strings) keyed by the identical `Name`.
- **Aggregate test binary (`tests/all.rs`)**: Both `rust/crates/tidb-planner/Cargo.toml` and `rust/crates/tidb-session/Cargo.toml` set `autotests = false` and expose a single `[[test]] name = "all" path = "tests/all.rs"` integration test binary (using `use tidb_jemalloc as _;` and `tidb_planner_init::link!();`) so adding dozens of test files does not multiply link time or disk usage.
- **Nextest & gate profile**: Per `AGENTS.md` and `rust/scripts/README.md`, always run tests from `rust/` with `CARGO_INCREMENTAL=1` and `cargo nextest run --locked --cargo-profile gate -p <crate> -E 'test(<filter>)'`. Nextest isolates every `#[test]` in its own OS process so process-global sysvars, failpoints, and `config::update_global` cannot interfere across tests.

Key repository paths for the optimizer module:

- `rust/crates/tidb-planner/src/` (140 files, 128,140 LOC): Core planner (`plan_builder/`, `expression_rewriter/`, `rule/`, `find_best_task/`, `access_path/`, `stats/`, `cascades/`, `mview.rs`, `plan_cache*.rs`, `plan_cost_ver{1,2}.rs`, `point_get_plan.rs`, `flat_plan.rs`, `explain/`, `optimize.rs`, `optimizer.rs`).
- `rust/crates/tidb-planner-core-operator-logicalop/` (22,957 LOC) & `tidb-planner-core-operator-physicalop/` (15,817 LOC): Logical and physical operator IR definitions.
- `rust/crates/tidb-planner-core-rule/` (9,281 LOC) & `tidb-planner-core-joinorder/` (3,078 LOC): Standalone logical rule crates and DP/greedy join order solver.
- `rust/crates/tidb-planner-cardinality/` (8,372 LOC): Selectivity, row-count, NDV, out-of-range, and exponential-backoff estimators.
- `rust/crates/tidb-planner-indexadvisor/` (2,067 LOC): Hypothetical index selection and recommendation algorithm.
- `rust/crates/tidb-planner-coretestsdk/` (1,144 LOC): Rust port of `pkg/planner/util/coretestsdk` (`create_planner_suite_elems()`, mock tables `t`, `t2`, `t3`, `v`, partitioned tables).
- `rust/crates/tidb-funcdep/`, `tidb-fixcontrol/`, `tidb-planner-property/`, `tidb-planner-util/`, `tidb-planner-extstore/`, `tidb-planner-cascades-base/`, `tidb-resolve/`: Supporting planner crates.
- `rust/crates/tidb-session/src/testkit.rs` (910 LOC): Rust port of `pkg/testkit` (`TestKit`, `TkResult`, `set_tiflash_replica`, `new_with_mock_tiflash`, `enable_failpoint`, `update_global_config`, prepared statement helpers).
- `rust/crates/tidb-server/src/production_replay.rs` & `rust/difftests/result-tests/src/enrolled_topics.rs`: Production unistore mysqltest replay harness for `tests/integrationtest/t/**`.

Repository non-negotiables (`AGENTS.md`):

- Never modify Go or Bazel files unless explicitly syncing Go tests, in which case `make bazel_prepare` and `make lint` apply. To keep this ExecPlan pure-Rust until an intentional Go upstream sync, mirror only Go-master-new/modified JSON/stats fixtures under `rust/testport/go_master_planner_testdata/`.
- Every new Rust binary or integration test target must include `use tidb_jemalloc as _;`.
- Every failpoint must use `tidb-failpoint` with Go's exact path (`github.com/pingcap/tidb/pkg/<pkg>/<name>`) and `tidb_failpoint::enable_for_test` / `enable_call_for_test` in tests; never create custom seam traits.
- Before pushing any branch with `rust/` changes, `cd rust && cargo build --locked -p tidb-server` must pass.

## Plan of Work

Work proceeds strictly milestone by milestone from M0 to M12. Every milestone is self-contained, builds on the previous milestone's infrastructure, and closes with green `cargo nextest` runs plus an updated `go-planner-test-audit.py` baseline ratchet. Never weaken assertions or drop golden cases to force a test green; fix the underlying Rust optimizer bug and record the finding in `Surprises & Discoveries`.

### Milestone 0 (M0): Sync Go Master Testdata Fixtures & Establish Automated Parity Audit Ratchet

Scope: Create a deterministic, machine-checked inventory and CI ratchet script `rust/scripts/go-planner-test-audit.py` (modeled after `rust/scripts/go-port-census.py` and `rust/scripts/go-failpoint-audit.py`) plus `rust/scripts/go-planner-test-audit.baseline`, and mirror the 13 Go-master-added/modified `pkg/planner/**/testdata/*` files (`cbotest/testdata/clustered_index_{in,out}.json`, `cbotest/testdata/stats.zip`, `enforcempp/testdata/enforce_mpp_suite_{out,xut}.json`, `physicalplantest/testdata/cascades_template_out.json`, `rule/testdata/stats.zip`, `casetest/testdata/plan_normalized_suite_{in,out}.json`, `tpch/testdata/tpch_suite_out.json`, `core/testdata/explain_analyze_ru_suite_{in,out}.json`, and `core/testdata/runtime_filter_generator_suite_out.json`) under `rust/testport/go_master_planner_testdata/` with a provenance manifest `MANIFEST.json` recording the Go master commit SHA (`86e528b330bf`).

What newly exists after M0: Running `python3 -I rust/scripts/go-planner-test-audit.py <gomaster>` enumerates every non-`TestMain` Go `Test*` and `Benchmark*` function in `<gomaster>/pkg/planner/**`, every named suite in every `*_out.json`, and every `tests/integrationtest/t/planner/**` topic, verifies exact Rust port citations (`/// Go port of \`pkg/planner/...:TestXxx\`` or exact `test_xxx` functions plus `TestData` JSON loaders), checks explicit dispositions listed in `rust/scripts/go-planner-test-audit.dispositions.json`, and compares remaining counts against `go-planner-test-audit.baseline` so coverage can only increase monotonically across M1–M12.

### Milestone 1 (M1): Shared Optimizer Test Harness Foundations

Scope: Build the four missing shared harnesses that unblock over 750 Go tests before bulk porting begins:

1. **Shared `TestData` JSON loader** in `rust/crates/tidb-session/src/testkit/testdata.rs` (and a lightweight copy or re-exportable `tidb-testdata` dev-helper crate if needed by `tidb-planner` directly, since `tidb-planner` cannot depend on `tidb-session`!). Putting the pure JSON/comment-stripping `TestData` parser in a tiny workspace helper crate `rust/crates/tidb-testdata` (dev-dependency of both `tidb-planner` and `tidb-session`, containing only `serde`, `serde_json`, `regex`, and `tidb-jemalloc` in dev-deps) eliminates all duplication cleanly! It must strip Go's `(?sm)^\s*//.*?\n` line comments, load `*_in.json` / `*_out.json` (and optional `*_xut.json` when `TIDB_TEST_CASCADES=on`), verify equal suite counts and matching `Name`s, support `load_test_cases` and `load_test_cases_by_name`, support `TIDB_RECORD=1` golden update mode (`on_record`), and provide `convert_rows_to_strings` / `convert_sql_warn_to_strings`. Refactor the existing ad-hoc JSON loaders (`tests_fix_control.rs`, `executor_prepared_test.rs`, `topn_assisted_string_match.rs`, `cardinality_stats_loading.rs`, etc.) to use `tidb-testdata` as proof-of-concept validation.
2. **`TestKit` optimizer extensions** in `rust/crates/tidb-session/src/testkit.rs`: add `run_test_under_cascades`, `run_test_under_cascades_with_domain`, `run_test_under_cascades_with_tiflash`, `load_table_stats_from_json(path)`, `load_table_stats_from_zip(zip_path, entry)`, `handle_next_ddl_event_with_txn()`, `flush_stats_delta_and_update()`, `set_stats_lease_for_test(duration)`, and `must_query_plan_tree(sql)` helpers mirroring `pkg/testkit/mockstore.go` and `pkg/testkit/stats.go`.
3. **Direct logical/physical plan stringer & test entrypoint** in `rust/crates/tidb-planner/src/stringer.rs` (porting all 387 lines of `pkg/planner/core/stringer.go`: `to_string(&Plan)` and `fd_to_string(&LogicalPlan)`) plus `rust/crates/tidb-planner/src/test_support.rs` exposing `build_logical_plan_for_test(&mut PlannerSuiteElems, sql)` and `logical_optimize_for_test(&mut PlannerSuiteElems, opt_flag, plan)` over `tidb-planner-coretestsdk::create_planner_suite_elems()`.
4. **Missing non-masking production failpoints**: add the exact Go failpoint sites with `tidb-failpoint` (note `github.com/pingcap/tidb/pkg/planner/core/mockPlanRowCount` is already ported at `rust/crates/tidb-executor/src/explain.rs:187` and `github.com/pingcap/tidb/pkg/statistics/mockQueryBytesMaxUint64` is already ported at `rust/crates/tidb-stats/src/cmsketch.rs:408`, leaving 6 non-masking sites in `pkg/planner/**`):
   - `github.com/pingcap/tidb/pkg/planner/mockRandomPlanID`, `checkOptimizeCountOne`, `mockHighLoadForOptimize`, `failIfAlternativeLogicalPlanRoundTriggered` in `rust/crates/tidb-planner/src/optimize.rs`.
   - `github.com/pingcap/tidb/pkg/planner/core/afterCheckSchemaReadOnlyWithoutMDL` in `rust/crates/tidb-planner/src/preprocess.rs`.
   - `github.com/pingcap/tidb/pkg/planner/cascades/memo/MockPlanSkipMemoDeriveStats` in `rust/crates/tidb-planner/src/cascades/memo.rs`.

What newly exists after M1: Every crate in `tidb-planner*` and `tidb-session` can load Go's `testdata/*_{in,out}.json`, run `run_test_under_cascades`, load JSON/zip table stats, format compact `ToString` / `FDToString` plans, and trigger all core optimizer failpoints.

### Milestone 2 (M2): Pure IR, Operators, Rules, Properties, FuncDep, FixControl, JoinOrder & Utilities

Scope: Port all 62 remaining Go tests across 28 files (107 real tests total, 14 new on Go master, 2 golden JSONs / 15 cases) in 11 leaf/IR Go packages:
- `pkg/planner/extstore/extstore_test.go` (5/5 matched — verify exact 1:1 coverage in `tidb-planner-extstore`).
- `pkg/planner/planctx/context_test.go` (1/1), `pkg/planner/property/physical_property_test.go` (1/1), `pkg/planner/util/*_test.go` (6/6), `pkg/planner/util/utilfuncp/func_pointer_misc_test.go` (0/1 — port to `tidb-planner-util`).
- `pkg/planner/util/fixcontrol/fixcontrol_test.go` (1/2 — port remaining unit test in `tidb-fixcontrol` alongside `fix_control_suite_{in,out}.json` in `tidb-session`).
- `pkg/planner/funcdep/extract_fd_test.go` (0/3 — blocked before M1 on `FDToString`; now port to `tidb-session/tests/planner_port/funcdep_extract_fd_test.rs`; verify `fd_graph_test.go` 8/8 in `tidb-funcdep`).
- `pkg/planner/core/joinorder/join_order_test.go` (0/3, incl. Go master's `TestArmGreedyOutputRowsRound` — port to `tidb-planner-core-joinorder`).
- `pkg/planner/core/rule/{collect_column_stats_usage,rule_max_min_eliminate,rule_partition_pruning,rule_prune_indexes_internal}_test.go` (5/16 matched, 11 remaining incl. 2 Go master tests `TestEffectiveIndexColumnIDsWithUnresolvedColumn`, `TestScoreIndexPathPartialIndexBadOffset` — port to `tidb-planner-core-rule`).
- `pkg/planner/core/operator/physicalop/{fragment,physical_batch_point_get,physical_utils}_test.go` (2/9 matched, 7 remaining incl. 3 Go master tests `TestBatchPointGetOperatorInfoRedaction`, `TestPruneCommonHandleDuplicateValues`, `TestTryToGetMppHashAggsForMaxMinCount` — port to `tidb-planner-core-operator-physicalop` / `tidb-planner`).
- `pkg/planner/core/operator/logicalop/logicalop_test/{hash64_equals,logical_mem_table_predicate_extractor,logical_operator,plan_execute}_test.go` (16/52 matched, 36 remaining incl. 12 `hash64_equals` tests in `tidb-planner/tests/all.rs`, `cascades_suite_{in,out}.json` 2 cases, and 19 `logical_mem_table_predicate_extractor` tests — 8 new on Go master including `63cd22c529a` prepared time-range pruning for `statements_summary` — in `tidb-session/tests/planner_port/`).

Production drift to port alongside M2 tests: Go master commit `63cd22c529a` (prune `statements_summary_history` for prepared time parameters), `TestBatchPointGetOperatorInfoRedaction`, and `TestScoreIndexPathPartialIndexBadOffset`.

### Milestone 3 (M3): Cardinality, Statistics Loading, Cost Model Ver2 & CBO Suites

Scope: Port all 66 remaining Go tests across 14 files (107 real tests total, 12 new on Go master, 5 golden `*_out.json` files totaling 46 suites and 367 cases — currently 133/367 executed):
- `pkg/planner/cardinality/{exponential,ndv,row_size,selectivity}_test.go` (38/63 matched, 25 remaining incl. 11 new on Go master; complete all 16/16 suites and 202/202 cases of `cardinality_suite_{in,out}.json`, currently only 8/16 suites & 133/202 cases).
- `pkg/planner/core/casetest/cbotest/{cbo,clustered_index}_test.go` (1/20 matched, 19 remaining; execute all 23/23 suites / 84 cases of `analyze_suite_{in,out}.json` + new Go master `clustered_index_{in,out}.json` 18 cases, using `load_table_stats_from_json` for `issue62438.json`, `test.t0da79f8d.json`, `test.t19f3e4f1.json`, etc.).
- `pkg/planner/core/casetest/planstats/plan_stats_test.go` (1/8 matched, 7 remaining; all 4 suites / 24 cases of `plan_stats_suite_{in,out}.json`; verify failpoint path alignment with `rule_collect_plan_stats.rs`).
- `pkg/planner/core/casetest/stats_test.go` (1/2 matched; all 2 suites / 39 cases of `stats_suite_{in,out}.json`).
- `pkg/planner/core/{plan_cost_ver2,stats}_test.go` (0/14 matched, 14 remaining).

Production drift to port alongside M3 tests: Go master commits `93f713cf551` (split `OutOfRangeRowCount`), `fac4601cc60` (propagate recursive index estimates in exponential backoff), and `TestMissingStatsIndexRangeMaxIncludesTopN` / `TestOutOfRangeNullOnlyRange` / `TestOrderingIdxSelectivityRatioForSemiMergeJoin`.

### Milestone 4 (M4): Core Planner Unit, PlanBuilder, Preprocessor, Logical/Physical Plans, `issuetest` & `core/tests/*`

Scope: Port all 209 remaining Go tests across 45 files (266 real tests total, 42 new on Go master, 2 golden `*_out.json` files totaling 423 cases — currently 8/423 executed):
- Direct unit / `coretestsdk` + `ToString` suites in `rust/crates/tidb-planner/tests/`:
  - `pkg/planner/core/logical_plans_test.go` (3/46 matched -> port all 42 non-masking remaining tests and all 20/20 suites / 415/415 cases of `plan_suite_unexported_{in,out}.json`; defer only `TestMaskingPolicyScalarSemiJoinInputs` to M10).
  - `pkg/planner/core/planbuilder_test.go` (7/22 -> 15 remaining), `lateral_join_test.go` (0/14), `optimizer_test.go` (1/6), `common_plans_test.go` (0/6, all new on Go master for MV explain & `GetExplainRowsForPlan`), `rule_join_reorder_dp_test.go` (0/4), `util_test.go` (2/3), `plan_to_pb_test.go` (0/2), `panicrisk_regression_test.go` (0/2), `task_test.go` (0/2; `TestSkipScanCandidateProperties` coordinates with M10), `task_heavy_function_optimize_test.go` (0/1), `find_best_task_test.go` (0/1), plus verify 1:1 completeness of `exhaust_physical_plans_test.go` (2/2), `expression_test.go` (9/9), `fulltext_to_like_test.go` (2/2).
- SQL-level `TestKit` suites in `rust/crates/tidb-session/tests/planner_port/`:
  - `pkg/planner/core/integration_test.go` (7/64 -> 57 remaining, incl. 11 new on Go master), `physical_plan_test.go` (4/22 -> 16 remaining; defer `TestMaskedPointGetPlanMemoryUsage` & `TestFullOuterJoinSyntaxUnsupported` to M10), `preprocess_test.go` (2/9 -> 7 remaining), `plan_test.go` (4/9 -> 4 remaining; defer `TestStreamAggSkipScan` to M10), `fts_resolve_index_test.go` (4/4 — verify all 8/8 cases of `fts_resolve_index_suite_{in,out}.json`), `hint_test.go` (0/1), `stringer_test.go` (0/1), `plan_replayer_capture_test.go` (0/1).
  - `pkg/planner/core/issuetest/{planner_issue,panicrisk_tier2}_test.go` (0/8; note `TestDuplicateExpressionIndexOrdering` and `TestExpressionIndexMergeSort` require Go master commit `dbbbaf900ca`).
  - `pkg/planner/core/tests/{analyze,cte,extractor,null,pointget,redact,rewriter,subquery}/*_test.go` (12/26 matched -> 14 remaining, including Go master's `table_name_batch_test.go` `193e3a5a1fc` and `TestInfoSchemaTableNameLikeEscape`).

### Milestone 5 (M5): `pkg/planner/core/casetest/*` Golden Plan Suites

Scope: Port all 128 remaining Go tests across 45 files (141 real tests total, 9 new on Go master) and execute all **22 golden `*_out.json` files (123 suites, 1,235 cases — currently only 57/1,235 executed)** under `rust/crates/tidb-session/tests/planner_port/casetest_*.rs` using `TestKit::run_test_under_cascades` and `tidb_testdata::TestData`:
- `casetest/physicalplantest/physical_plan_test.go` (6/38 -> 32 remaining; `plan_suite_{in,out}.json` 35 suites / 378 cases + `cascades_template_{in,out}.json` 2 suites / 12 cases).
- `casetest/dag/dag_test.go` (0/11; `plan_suite_{in,out}.json` 11 suites / 192 cases).
- `casetest/{integration_test,plan_test}.go` (1/22 -> 21 remaining; `integration_suite_{in,out}.json` 85 cases, `plan_normalized_suite_{in,out}.json` 108 cases, `json_plan_suite_{in,out}.json` 10 cases).
- `casetest/rule/*_test.go` (14 test files, 4/29 -> 25 remaining; all 9 `*_out.json` suites totaling 307 cases: `join_reorder_suite` 84, `cdc_join_reorder_suite` 75, `outer2inner` 49, `outer_to_semi_join_suite` 41, `correlate_suite` 27, `order_aware_join_reorder_suite` 19, `predicate_pushdown_suite` 18, `predicate_simplification` 7, `derive_topn_from_window` 4, plus `rule/testdata/stats.zip`).
- `casetest/binaryplan/{binary_plan_core,binary_plan}_test.go` (0/7; `binary_plan_suite` 15 cases; reuses `mockPlanRowCount` already ported in `tidb-executor/src/explain.rs:187`).
- `casetest/flatplan/flat_plan_test.go` (0/1; `flat_plan_suite` 6 cases).
- `casetest/pushdown/{push_down,pb_to_plan}_test.go` (0/8; `integration_suite` 44 cases + Go master `TestPBAggregationGroupByColumnIdentity`).
- `casetest/windows/{window_push_down,window_with_exist_subquery}_test.go` (0/6; `window_push_down_suite` 39 cases).
- `casetest/join/join_test.go` (1/7 -> 6 remaining; includes Go master `19a41f0d4a3` `TestIndexJoinInnerRowCountUsesUsableJoinKeys` and `9e298833cf8` / `dfb1cb4001a`).
- `casetest/correlated/correlated_test.go` (0/3; `correlated_subquery_suite` 3 cases), `casetest/scalarsubquery/cases_test.go` (0/3; `plan_suite` 17 cases), `casetest/parallelapply/parallel_apply_test.go` (0/3), `casetest/logicalplan/logical_plan_builder_test.go` (1/2), `casetest/schema/cannot_find_column_test.go` (0/1; 2 cases).

### Milestone 6 (M6): Indexes, Partial Indexes, IndexMerge, Partitions, Hints & Vector Search

Scope: Port all 54 remaining Go tests across 16 files (68 real tests total, 9 new on Go master) and all **7 golden `*_out.json` files (27 suites, 615 cases — currently 65/615 executed)**:
- `casetest/index/index_test.go` (7/19 -> 12 remaining; `index_range_{in,out}.json` 44 cases + `integration_suite_{in,out}.json` 27 cases; includes Go master `TestPartialIndexCoversItsCondition`, `TestSingleScanUnderJoin`, and `50f33bcf3ed` multi-valued index trailing non-array column).
- `casetest/indexmerge/{indexmerge,indexmerge_intersection,indexmerge_path}_test.go` (1/10 -> 9 remaining; `index_merge_suite_{in,out}.json` 46 cases).
- `casetest/partition/{integration_partition,list_partition_integration,partition_pruner}_test.go` + `core/tests/partition/bench_test.go`'s 1 non-benchmark test (1/21 -> 20 remaining; `integration_partition_suite_{in,out}.json` 169 cases + `partition_pruner_{in,out}.json` 134 cases; includes Go master `TestPointGetWithDirtyPartition` and `PointGetPlan` `singlePartID` fix from `rust/docs/parity/go-master-drift.md`).
- `casetest/hint/hint_test.go` (1/10 -> 9 remaining; `integration_suite_{in,out}.json` 116 cases).
- `casetest/vectorsearch/vector_index_test.go` (4/8 -> 4 remaining; complete 5/5 suites and 79/79 cases of `ann_index_suite_{in,out}.json`).

### Milestone 7 (M7): TiFlash, MPP, EnforceMPP, Runtime Filters & Analytical Workloads (`tpch`, `tpcds`, `ch`)

Scope: Port all 53 remaining Go tests across 14 files (61 real tests total) and all **6 golden `*_out.json` files (52 suites, 365 cases — currently 44/365 executed)**, plus port `pkg/planner/core/runtime_filter_generator.go` (257 LOC):
- Production prerequisite: port `pkg/planner/core/runtime_filter_generator.go` into `rust/crates/tidb-planner/src/runtime_filter_generator.rs` and wire into physical post-optimization for TiFlash MPP joins when `tidb_runtime_filter_mode != OFF`, plus Go master commit `e2f259adf7d` (TiFlash LM filter hint).
- `casetest/mpp/{mpp,engine_rounds}_test.go` (3/26 -> 23 remaining; complete all 24/24 suites and 169/169 cases of `mpp/testdata/integration_suite_{in,out}.json`).
- `casetest/enforcempp/enforce_mpp_test.go` + `core/enforce_mpp_test.go` (4/15 -> 11 remaining; complete all 13/13 suites and 164/164 cases of `enforce_mpp_suite_{in,out}.json`).
- `casetest/tiflash_predicate_push_down_test.go` (1/2 -> 1 remaining).
- `core/runtime_filter_generator_test.go` (0/1; all 12 cases of `runtime_filter_generator_suite_{in,out}.json`).
- `casetest/tpch/tpch_test.go` (0/13; 12 suites / 17 cases of `tpch_suite_{in,out}.json` + TPCH stats fixtures), `casetest/tpcds/tpcds_test.go` (0/2; `tpcds_suite` 1 case), `casetest/ch/ch_test.go` (0/2; `ch_suite` 2 cases). All run over `TestKit::new_with_mock_tiflash(2)` + `set_tiflash_replica` + `load_table_stats_from_json`.

### Milestone 8 (M8): Session Plan Cache, Non-Prepared Plan Cache, Instance Plan Cache & Prepare Suites

Scope: Port all 117 remaining Go tests across 18 files (121 real tests total, 3 new on Go master, 1 golden JSON / 122 cases):
- `core/plan_cache_instance_test.go` (0/1) and `core/plan_cache_lru_test.go` (0/1) in `rust/crates/tidb-planner/tests/`.
- `casetest/plancache/{plan_cache_suite,plan_cache,plan_cache_param,plan_cache_partition,plan_cache_partition_table,plan_cache_rebuild,plan_cacheable_checker}_test.go` (2/50 -> 48 remaining; execute all 122/122 cases of `plan_cache_suite_{in,out}.json`; include Go master commit `e953a09d9d5` `TestCoalescePlanCacheUpdate` and `hasSequenceWrite` in plan cache from `go-master-drift.md`).
- `casetest/instanceplancache/{builtin_func,concurrency,concurrency_tpcc,dml,main,others}_test.go` (0/43 -> all 43 tests, including multi-threaded `std::thread::scope` concurrency stress tests against `tidb-planner::plan_cache_instance::InstancePlanCache` shared across `TestKit::new_tk()` sessions).
- `core/tests/prepare/prepare_test.go` (2/26 -> 24 remaining).

Note: Keep existing Rust tests in `tidb-session/src/tests_prepared_plan_cache.rs` (91 tests) and `tests_non_prepared_plan_cache.rs` (32 tests); do not delete them until every assertion they cover is strictly subsumed by the ported Go suites, avoiding any regression in mutation probes.

### Milestone 9 (M9): Index Advisor & Materialized Views Suites

Scope: Port all 49 remaining Go tests across 12 files (92 real tests total, 44 new on Go master):
- `pkg/planner/indexadvisor/{indexadvisor,indexadvisor_sql,indexadvisor_tpch,optimizer,options,utils}_test.go` (0/48 -> port all 48 tests: put pure option/util/algorithm unit tests in `rust/crates/tidb-planner-indexadvisor/src/` or `tests/all.rs`, and SQL-level `RECOMMEND INDEX` & TPC-H tests in `rust/crates/tidb-session/tests/planner_port/indexadvisor_*.rs`). Also resolve Go master gap `c09f6278deb` (hypothetical expression indexes) so `RECOMMEND INDEX` and `planner/core/plan` handle expression indexes cleanly.
- `pkg/planner/mview/mview_internal_test.go` (0/1: `TestValidateCompleteDiffSelectFieldsNil` in `rust/crates/tidb-planner/src/mview.rs`), and audit all 43 already-matched tests from `pkg/planner/mview/{mview,stats}_test.go`, `core/stats_mview_test.go`, and `casetest/mview/mv_refresh_test.go` to ensure exact Go test-name annotations and zero skipped subtests.

### Milestone 10 (M10): Go Master Upstream New Subsystems (Masking Policy, Full Outer Join, RU v2 EXPLAIN, Skip Index Scan)

Scope: Port the Go master (July–Dec 2026) production features that currently have zero or partial Rust planner implementations, together with all **113 dedicated Go tests** (+ 4 deferred tests from M4 = 117 tests) and `explain_analyze_ru_suite_{in,out}.json`:
1. **Masking Policy Planner Integration (100 tests)**:
   - Port `pkg/planner/core/masking_policy_projection.go` (984 LOC), `masking_policy_restrict.go` (655 LOC), and `masking_policy_expr_cache.go` (199 LOC) into `rust/crates/tidb-planner/src/masking_policy/` (wiring into `plan_builder`, `point_get_plan`, `plan_cache`, and `tidb-executor` result-level masking; adding failpoints `maskingTraceColumn`, `skipLoadMaskingPolicies`, `mockLoadMaskingPoliciesError`, `copResponseWarnings`).
   - Port all 66 tests of `masking_policy_projection_test.go`, 19 tests of `casetest/maskingpolicy/restrict_test.go`, 7 tests of `masking_policy_diagnostics_test.go`, 5 tests of `masking_policy_expr_cache_test.go`, 1 test of `masking_policy_at_result_test.go`, plus `TestMaskingPolicyScalarSemiJoinInputs` (`logical_plans_test.go`) and `TestMaskedPointGetPlanMemoryUsage` (`physical_plan_test.go`).
2. **Full Outer Join Planning & Guards (12 tests)**:
   - Complete Go master's `EnableFullOuterJoin` semantics in `tidb-planner` (feature switch default-off, logical build, fail-fast on unsupported forms & Cascades, physical plan restricted to HashJoin only, `OuterJoinEliminator` preservation).
   - Port all 11 tests of `pkg/planner/core/casetest/fulljoin/full_join_test.go` plus `TestFullOuterJoinSyntaxUnsupported` (`physical_plan_test.go`).
3. **EXPLAIN [ANALYZE] FORMAT='ru' / RU v2 (4 tests + 1 golden JSON)**:
   - Port Go master commits `b76bfbc56bc`, `0419c93284f`, `31c9768698c`, `2d74e8cae90`, `d2bab8dfce4`, `f6c6d1adba7`, `f7676f04786` (RU v2 model, weights, and `EXPLAIN [ANALYZE] FORMAT='ru'` rendering in `tidb-planner/src/explain/` & `tidb-executor`).
   - Port all 4 tests of `pkg/planner/core/explain_ru_test.go` and `pkg/planner/core/testdata/explain_analyze_ru_suite_{in,out}.json`.
4. **Skip Index Scan (`SKIP_INDEX_SCAN`, 2 tests)**:
   - Port Go master commit `f840673761d` (`tidb_opt_enable_skip_scan` sysvar in `tidb-vardef`, `SKIP_INDEX_SCAN` hint in `tidb-hint` / `tidb-parser`, candidate generation in `tidb-planner`).
   - Port `TestStreamAggSkipScan` (`plan_test.go`) and `TestSkipScanCandidateProperties` (`task_test.go`).

### Milestone 11 (M11): Integration Corpus Enrollment & Go Master Recording Alignment

Scope: Close every remaining `tests/integrationtest/t/planner/**` and optimizer-adjacent mysqltest gap in `rust/difftests/result-tests/src/enrolled_topics.rs`:
1. Fix verified divergences documented in `rust/docs/parity/go-master-drift.md` and enroll all **11 unenrolled `planner/*` topics** + **2 optimizer-adjacent topics**:
   - `planner/core/index_advisor` (brand new on Go master, 16 LOC; enroll immediately after syncing topic fixture).
   - `planner/core/casetest/integration` (fix identity Projection elimination over UNION derived table in multi-table UPDATE).
   - `planner/core/casetest/predicate_simplification` (fix join predicate propagation for `t1.col1 < c AND t2.col1 IN (...)`).
   - `planner/core/plan` (resolved once hypothetical expression indexes `c09f6278deb` and `CAST(... AS varbinary(274) BINARY)` explain text match Go).
   - `explain_generate_column_substitute` (fix index reader output column preservation and DELETE over expression index Projection).
   - `planner/core/casetest/index/partialindex`, `planner/core/casetest/physicalplantest/physical_plan`, `planner/core/expression_rewriter`, `planner/core/issuetest/planner_issue`, `planner/core/memtable_predicate_extractor`, `planner/core/plan_cache`, `planner/core/point_get_plan` (replay each via `INTEGRATION_TOPIC=<topic> INTEGRATION_SHOW_DIVERGENCES=1`, fix root optimizer divergences, enroll).
   - `index_merge` (enroll with `SHOW CREATE VIEW` space entry recorded in `STALE_RECORDINGS` if hparser branch grammar keeps `USE_INDEX_MERGE(\`t1\`)`, or update once hparser syncs).
2. Reconcile the **5 drifted enrolled `planner/*` topics** (`planner/cardinality/selectivity`, `planner/core/indexjoin`, `planner/core/indexmerge_path`, `planner/core/lateral_join`, `planner/core/rule_constant_propagation`) plus `explain_easy` and `tpch` against Go master's `tests/integrationtest` using `INTEGRATIONTEST_DIR=<gomaster>/tests/integrationtest`.

### Milestone 12 (M12): Benchmarks, Explicit Dispositions, Optional Cascades Audit & Zero-Gap Ratchet

Scope:
1. **Port all 284 Go optimizer benchmarks** into Cargo `[[bench]]` targets (`harness = false` with `criterion` or lightweight `libtest`/custom runner using `use tidb_jemalloc as _;`, built under `profile.bench` with `lto = false` per `rust/Cargo.toml:610`):
   - `rust/crates/tidb-planner/benches/planner_benches.rs`: 17 unit-level benchmarks (`joinorder/bitset_bench_test.go`: 1, `core/rule/rule_partition_pruning_test.go`: 5, `core/plan_test.go`: 3, `core/common_plans_test.go`: 1, `core/cbo_test.go`: 1, `core/plan_cost_ver2_test.go`: 1, `core/rule_generate_column_substitute_test.go`: 1, `cardinality/selectivity_test.go`: 1, `plancache/{plan_cache_param,plan_cache_rebuild}_test.go`: 3).
   - `rust/crates/tidb-session/benches/planner_session_benches.rs`: 267 SQL/session benchmarks (`tests/partition/bench_test.go`: 248 parameterized matrix benchmarks, `plancache`: 8, `tpch`: 5, `index/index_prune_bench_test.go`: 4, `tpcds`: 1, `partition/list_partition_integration_test.go`: 1).
2. **Lock formal dispositions** in `rust/scripts/go-planner-test-audit.dispositions.toml` for the 22 non-live tests:
   - `pkg/planner/memo/*_test.go` (17 tests) & `pkg/planner/implementation/base_test.go` (1 test): disposition `DEAD_CASCADES_V1`, verified by import-graph check in `go-planner-test-audit.py` proving zero live callers outside `pkg/planner/cascades/old`, superseded by `tidb-planner/src/cascades/tests.rs`.
   - `pkg/planner/core/generator/{hash64_equals,plan_cache,shallow_ref}/*_test.go` (4 tests): disposition `GO_AST_CODEGEN`, superseded by Rust trait/clone tests in `tidb-planner/tests/logicalop_hash64_*` and `physicalop_memory_trace_clone_stream_count_source.rs`.
3. **Optional Cascades-on diagnostic audit**: run `TIDB_TEST_CASCADES=on` across M5–M7 `*_xut.json` suites, log any Rust Cascades v2 discrepancies into `rust/docs/parity/cascades-v2-audit.md` without blocking default Volcano parity.
4. **Ratchet baseline to zero**: update `rust/scripts/go-planner-test-audit.baseline` to `unported_tests = 0`, `unloaded_golden_files = 0`, `unexecuted_golden_cases = 0`, `unenrolled_planner_topics = 0`, `unported_benchmarks = 0`, and wire `go-planner-test-audit.py --check` into CI.

## Concrete Steps

All Rust commands run with working directory `rust/` (repository-relative) and `CARGO_INCREMENTAL=1`. Keep one incremental setting throughout so workspace artifacts are not invalidated.

1. Run the parity audit against a local Go TiDB master checkout (assumed at `../gomaster`; replace with your local path):

    python3 -I rust/scripts/go-planner-test-audit.py ../gomaster --check

    Expected output at M0 baseline:

    go_master_pkg_planner_tests: 1098 (matched=225, dispositioned=0, unported=873)
    golden_out_json_files: 46 (loaded=9, suites=23/252, cases=320/3144)
    planner_integration_topics: 51 (enrolled=40, unenrolled=11, drifted_enrolled=5)
    go_master_benchmarks: 284 (ported=0, unported=284)

    Expected output after M12:

    go_master_pkg_planner_tests: 1098 (matched=1076, dispositioned=22, unported=0)
    golden_out_json_files: 46 (loaded=46, suites=252/252, cases=3144/3144)
    planner_integration_topics: 51 (enrolled=51, unenrolled=0, drifted_enrolled=0)
    go_master_benchmarks: 284 (ported=284, unported=0)

2. Fast compile check while iterating on a milestone (from `rust/`):

    CARGO_INCREMENTAL=1 cargo check --locked --profile gate -p tidb-planner -p tidb-session --tests

3. Run targeted newly ported tests while iterating (from `rust/`):

    CARGO_INCREMENTAL=1 cargo nextest run --locked --cargo-profile gate -p tidb-planner -E 'test(logical_plans)'
    CARGO_INCREMENTAL=1 cargo nextest run --locked --cargo-profile gate -p tidb-session -E 'test(planner_port::cbotest)'

4. Run full owning crate suites before committing each milestone (from `rust/`):

    CARGO_INCREMENTAL=1 cargo nextest run --locked --cargo-profile gate \
      -p tidb-planner \
      -p tidb-planner-cardinality \
      -p tidb-planner-core-operator-logicalop \
      -p tidb-planner-core-operator-physicalop \
      -p tidb-planner-core-rule \
      -p tidb-planner-core-joinorder \
      -p tidb-planner-indexadvisor \
      -p tidb-funcdep \
      -p tidb-fixcontrol \
      -p tidb-planner-util \
      -p tidb-planner-property \
      -p tidb-planner-extstore \
      -p tidb-planner-cascades-base

    CARGO_INCREMENTAL=1 cargo nextest run --locked --cargo-profile gate -p tidb-session -E 'test(planner_port)'

5. Replay individual unenrolled or drifted integration topics during M11 (from `rust/`):

    INTEGRATIONTEST_DIR=../../gomaster/tests/integrationtest \
    INTEGRATION_TOPIC=planner/core/casetest/predicate_simplification \
    INTEGRATION_SHOW_DIVERGENCES=1 \
    CARGO_INCREMENTAL=1 cargo test --locked --profile gate -p tidb-server --lib replay_topics -- --ignored --nocapture

6. Run milestone integration corpus gate and server build check (from `rust/`):

    CARGO_INCREMENTAL=1 cargo build --locked -p tidb-server
    CARGO_INCREMENTAL=1 cargo test --locked --profile gate -p tidb-server --lib integration_corpus_matches_recordings -- --ignored --nocapture

7. Verify all 284 benchmarks compile cleanly in M12 (from `rust/`):

    CARGO_INCREMENTAL=1 cargo bench --locked -p tidb-planner -p tidb-session --no-run

8. Run existing repository parity ratchets to confirm zero structural regressions (from repository root):

    python3 -I rust/scripts/go-port-census.py --check
    python3 -I rust/scripts/go-failpoint-audit.py --check
    python3 -I rust/scripts/physicalop-field-audit.py
    python3 -I rust/scripts/go-vardef-audit.py ../gomaster

## Validation and Acceptance

Each milestone is accepted only when all four behavioral conditions hold simultaneously:

1. **Test execution green under nextest**: Every ported Go `TestXxx` in the milestone compiles and passes under `cargo nextest run --locked --cargo-profile gate` without `#[ignore]`, without weakening expected plans/rows/errors/warnings, and without process-global leakage across parallel workers.
2. **Golden JSON completeness**: Every `*_out.json` file belonging to the milestone is loaded by `tidb_testdata::TestData`, and 100% of its named suites and individual cases execute and match Go's expected output (including warnings and errors where asserted by Go).
3. **Bug-fix regression discipline (`AGENTS.md` #5)**: Any Rust optimizer fix made to pass a ported Go test is verified by confirming the ported test failed before the fix and passes after it, and any Go master drift commit ported cites the upstream Go SHA in its commit message so `rust/scripts/go-func-drift.py` removes it automatically.
4. **Audit ratchet lowered**: Running `python3 -I rust/scripts/go-planner-test-audit.py ../gomaster --update` reduces the unported counts by the exact number of tests, golden suites, golden cases, topics, or benchmarks closed in that milestone, and `cargo build --locked -p tidb-server` passes.

Final end-to-end acceptance after M12 requires:
- `go-planner-test-audit.py ../gomaster --check` exits 0 with `unported=0` across all 1,098 Go `Test*` functions, `cases=3144/3144` across all 46 golden `*_out.json` files, `enrolled=51/51` across `tests/integrationtest/t/planner/**` plus `explain_generate_column_substitute` and `index_merge`, and `ported=284/284` benchmarks.
- `cargo test --locked --profile gate -p tidb-server --lib integration_corpus_matches_recordings -- --ignored` exits 0 with zero unapproved divergences and zero refused statements.
- `cargo build --locked -p tidb-server` and `cargo bench --locked -p tidb-planner -p tidb-session --no-run` exit 0.

## Idempotence and Recovery

- Every audit command (`go-planner-test-audit.py --check`, `go-port-census.py --check`, `go-failpoint-audit.py --check`) and every `cargo nextest run` invocation is read-only and safe to rerun arbitrarily.
- Always keep `CARGO_INCREMENTAL=1` and `--profile gate` / `--cargo-profile gate` consistent across runs; switching profiles or toggling `CARGO_INCREMENTAL` invalidates workspace caches and triggers multi-minute full rebuilds.
- Failpoint tests must always bind the returned `tidb_failpoint::Guard` to a local variable (`let _guard = enable_failpoint(...);`) so `Drop` disables the failpoint even on panic; never call raw global enable without a RAII guard.
- Tests touching process-wide global variables (`SET GLOBAL ...`, `config::update_global`) must hold `let _serial = serial();` (from `tidb_session::testkit::serial()`) so running with `cargo test` in addition to `cargo nextest` remains deterministic.
- Stats fixtures from `tests/integrationtest/s.zip` are unpacked atomically via `tidb_session::testkit::ensure_stats_fixtures_unzipped`; mirror the exact atomic scratch-dir-then-rename pattern for `pkg/planner/core/casetest/rule/testdata/stats.zip` so parallel nextest workers never read partial files.
- If a ported golden suite uncovers a large multi-file optimizer bug mid-milestone, split the fix into its own clean commit (citing the failing ported test and Go owner file) before continuing the remaining files in the milestone. Never commit `#[ignore]` placeholders to bypass a failing assertion.

## Artifacts and Notes

Baseline quantitative evidence collected on 2026-12-05 (`ngaut/tidb` `hparser-integration` @ `5f7a6979` vs. `pingcap/tidb` `master` @ `86e528b330bf`):

    Milestone  Files  RealTests  Matched  Gap  NewOnMaster  Bench  GoLOC   JSONs  Cases  CovCases
    M2            28        107       45   62           14      6   8906       2     15        13
    M3            14        107       41   66           12      3   7391       5    367       133
    M4            45        266       57  209           42      5  19865       2    423         8
    M5            45        141       13  128            9      0  10046      22   1235        57
    M6            16         68       14   54            9    253   6784       7    615        65
    M7            14         61        8   53            0      6   4181       6    365        44
    M8            18        121        4  117            3     11  10922       1    122         0
    M9            12         92       43   49           44      0   6364       0      0         0
    M10            9        113        0  113          113      0   6456       1      2         0
    M12            9         22        0   22            0      0   1002       0      0         0
    TOTAL        210       1098      225  873          246    284  81917      46   3144       320

Existing structural audit evidence:

    python3 rust/scripts/physicalop-field-audit.py
    -> missing 0 | go structs 41 | rust 39 | go structs absent in rust: (none)

    rust/docs/parity/current-audit/structural-findings.md
    -> 0 open planner/bindings structural findings (all 2 open findings are executor/domain: T35, T36)

    rust/difftests/result-tests/src/enrolled_topics.rs
    -> 217 enrolled topics total; 40 of 51 planner/* topics enrolled; 11 planner/* + 2 adjacent unenrolled

## Interfaces and Dependencies

All new test infrastructure must follow Go's exact names and contracts so ported tests read line-for-line like their Go originals.

1. In new workspace crate `rust/crates/tidb-testdata/src/lib.rs` (dev-dependency of `tidb-planner`, `tidb-session`, `tidb-planner-cardinality`, `tidb-fixcontrol`):

    pub struct TestData { ... }

    impl TestData {
        /// Loads `<dir>/<suite_name>_in.json` and `<dir>/<suite_name>_out.json`
        /// (and `<suite_name>_xut.json` when `with_cascades` is true and
        /// `TIDB_TEST_CASCADES=on`), stripping Go-style `//` whole-line comments.
        pub fn load_suite(dir: impl AsRef<std::path::Path>, suite_name: &str, with_cascades: bool) -> Self;

        /// Loads from embedded `&str` pairs (zero filesystem path sensitivity).
        pub fn from_strs(input_json: &str, output_json: &str, casout_json: Option<&str>) -> Self;

        /// Go `td.LoadTestCasesByName(caseName, t, &in, &out, cascades)`.
        pub fn load_cases_by_name<In, Out>(&self, case_name: &str, cascades: &str) -> (Vec<In>, Vec<Out>)
        where
            In: serde::de::DeserializeOwned,
            Out: serde::de::DeserializeOwned;

        /// Returns true when `TIDB_RECORD=1` is set (Go `testdata.Record()`).
        pub fn is_record_mode() -> bool;

        /// Go `testdata.ConvertRowsToStrings(rows)`.
        pub fn convert_rows_to_strings(rows: &[Vec<String>]) -> Vec<String>;
    }

2. In `rust/crates/tidb-session/src/testkit.rs`, extend `TestKit` and module free functions:

    /// Go `testkit.RunTestUnderCascades`: runs `f(&mut tk, cascades, caller)`
    /// with `set @@tidb_enable_cascades_planner = off` (and additionally `"on"`
    /// when `TIDB_TEST_CASCADES=on`).
    pub fn run_test_under_cascades(
        caller: &str,
        f: impl Fn(&mut TestKit, &str, &str),
    );

    /// Go `testkit.RunTestUnderCascadesWithDomain` with optional mock TiFlash count.
    pub fn run_test_under_cascades_with_tiflash(
        caller: &str,
        tiflash_nodes: usize,
        f: impl Fn(&mut TestKit, &str, &str),
    );

    impl TestKit {
        /// Go `testkit.LoadTableStats(fileName, dom)`: decodes a TiDB JSON stats
        /// dump (`handle.LoadStatsFromJSON`) into the session's mock-store StatsHandle.
        pub fn load_table_stats_from_json(&mut self, path: impl AsRef<std::path::Path>);

        /// Atomically extracts `entry` from `zip_path` (e.g. `rule/testdata/stats.zip`)
        /// and calls `load_table_stats_from_json`.
        pub fn load_table_stats_from_zip(
            &mut self,
            zip_path: impl AsRef<std::path::Path>,
            entry: &str,
        );

        /// Go `statstestutil.HandleNextDDLEventWithTxn(dom.StatsHandle())`.
        pub fn handle_next_ddl_event_with_txn(&mut self);

        /// Go `tk.MustExec("flush stats_delta *.*")` + `dom.StatsHandle().Cache().Update(...)`.
        pub fn flush_stats_delta_and_update(&mut self);

        /// Go `dom.StatsHandle().SetLeaseForTest(lease)`.
        pub fn set_stats_lease_for_test(&mut self, lease: std::time::Duration) -> std::time::Duration;
    }

3. In `rust/crates/tidb-planner/src/stringer.rs` (port of `pkg/planner/core/stringer.go`):

    /// Go `core.ToString(p)`: compact single-line operator chain (`DataSource(t)->Selection->Projection`).
    pub fn to_string_logical(plan: &tidb_planner_core_operator_logicalop::LogicalPlan) -> String;
    pub fn to_string_physical(plan: &tidb_planner_core_operator_physicalop::PhysicalPlan) -> String;

    /// Go `core.FDToString(p)`: functional-dependency transfer chain separated by ` >>> `.
    pub fn fd_to_string(plan: &tidb_planner_core_operator_logicalop::LogicalPlan) -> String;

4. In `rust/crates/tidb-planner/src/test_support.rs` (gated under `#[cfg(any(test, feature = "test-support"))]`, used by `tidb-planner/tests/all.rs`):

    /// Go `core.BuildLogicalPlanForTest(ctx, s.GetSCtx(), nodeW, s.GetIS())`.
    pub fn build_logical_plan_for_test(
        suite: &mut tidb_planner_coretestsdk::PlannerSuiteElems,
        sql: &str,
    ) -> Result<tidb_planner_core_operator_logicalop::LogicalPlan, tidb_planner_core_base::PlanError>;

    /// Go `logicalOptimize(ctx, flag, lp)` with Go's exact `rule::flags::*` bitmask.
    pub fn logical_optimize_for_test(
        suite: &mut tidb_planner_coretestsdk::PlannerSuiteElems,
        opt_flag: u64,
        plan: tidb_planner_core_operator_logicalop::LogicalPlan,
    ) -> Result<tidb_planner_core_operator_logicalop::LogicalPlan, tidb_planner_core_base::PlanError>;

5. In `rust/scripts/go-planner-test-audit.py`:

    CLI: `python3 -I rust/scripts/go-planner-test-audit.py <go-master-dir> [--check | --update | --milestone M<n>]`
    - Scans `<go-master-dir>/pkg/planner/**/*_test.go`, `<go-master-dir>/pkg/planner/**/testdata/*_out.json`, and `<go-master-dir>/tests/integrationtest/t/planner/**/*.test`.
    - Verifies Rust port matches by exact `/// Go port of \`pkg/planner/...:TestXxx\`` doc comments or exact `#[test] fn test_xxx()` definitions inside planner/session test modules (excluding `TestMain` and excluding doc-only mentions outside tests).
    - Reads explicit dispositions from `rust/scripts/go-planner-test-audit.dispositions.json` and verifies any `DEAD_*` disposition has zero live non-test callers in `<go-master-dir>/pkg/`.
    - Compares unported counts against `rust/scripts/go-planner-test-audit.baseline` on `--check`, failing non-zero if any count regresses above baseline.

6. Workspace registration rules (`rust/Cargo.toml`, `rust/crates/tidb-planner/tests/all.rs`, `rust/crates/tidb-session/tests/all.rs`):
   - Add `"crates/tidb-testdata"` to `[workspace].members` in `rust/Cargo.toml` and run `cargo update --workspace --offline` (or normal lockfile update) so `rust/Cargo.lock` stays valid under `--locked`.
   - Register all new planner unit test modules under `rust/crates/tidb-planner/tests/all.rs` (naming convention: `<pkg>_<go_file_stem>.rs`, e.g. `core_logical_plans_test.rs`).
   - Register all new SQL-level `TestKit` optimizer test modules under `rust/crates/tidb-session/tests/planner_port/mod.rs` and include `mod planner_port;` in `rust/crates/tidb-session/tests/all.rs` (keeping one file per Go `*_test.go` so directory listing mirrors Go's `pkg/planner/**` tree).

---

Revision Note (2026-12-05): Initial ExecPlan compiled from full code- and fixture-level audit of `ngaut/tidb` (`hparser-integration` @ `5f7a6979`) versus `pingcap/tidb` (`master` @ `86e528b330bf`).
