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

//! Go `pkg/planner/core` logical-plan unit-test harness:
//! `BuildLogicalPlanForTest` and `logicalOptimize` over any [`TableSource`]
//! (such as `tidb_planner_coretestsdk::create_planner_suite_elems()`).

use tidb_ast::Stmt;
use tidb_datatype::SessionTimeZone;
use tidb_expr::expr_util::builder::RealFunctionBuilder;
use tidb_exprctx::ZonedNoColumns;
use tidb_infoschema::table_source::TableSource;
use tidb_planner_core_base::{ColumnIdAllocator, PlanError, PlanIdAllocator};
use tidb_planner_core_operator_logicalop::LogicalPlan;
use tidb_planner_core_operator_logicalop::plan_context::{DisabledLogicalRules, RuleContext};

use crate::plan_builder::PlanBuilder;

/// Reusable logical-plan build & optimize runner mirroring Go's
/// `coretestsdk.PlannerSuite` + `BuildLogicalPlanForTest` + `logicalOptimize`.
#[derive(Debug)]
pub struct LogicalTestRunner {
    /// Plan-node ID allocator shared between build and logical optimization.
    pub plan_ids: PlanIdAllocator,
    /// Column unique-ID allocator shared between build and logical optimization.
    pub column_ids: ColumnIdAllocator,
    /// Session time zone used during expression evaluation and rewriting.
    pub time_zone: SessionTimeZone,
    /// Go `SessionVars.AllowAggPushDown`.
    pub allow_agg_push_down: bool,
    /// Go `optRuleBlacklist`.
    pub disabled_rules: DisabledLogicalRules,
}

impl Default for LogicalTestRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl LogicalTestRunner {
    /// Creates a new logical test runner with Go's default `SessionVars`
    /// settings and UTC session time zone.
    #[must_use]
    pub fn new() -> Self {
        Self {
            plan_ids: PlanIdAllocator::new(),
            column_ids: ColumnIdAllocator::new(),
            time_zone: SessionTimeZone::utc(),
            allow_agg_push_down: false,
            disabled_rules: DisabledLogicalRules::default(),
        }
    }

    /// Go `core.BuildLogicalPlanForTest(ctx, s.GetSCtx(), nodeW, s.GetIS())`:
    /// resets the plan and column ID allocators, parses `sql`, and builds the
    /// logical plan along with the builder's `opt_flag`.
    ///
    /// # Errors
    ///
    /// Returns a [`PlanError`] if parsing fails, the statement is not a query,
    /// or `PlanBuilder` returns an error.
    pub fn build_logical_plan<S: TableSource>(
        &self,
        source: &S,
        sql: &str,
    ) -> Result<(LogicalPlan, u64), PlanError> {
        self.plan_ids.store(0);
        self.column_ids.store(0);
        let stmt = tidb_parser::parse(sql)
            .map_err(|err| PlanError::internal(format!("parse {sql:?}: {err:?}")))?;
        let query = match stmt {
            Stmt::Query(query) => query.into_inner(),
            other => {
                return Err(PlanError::internal(format!(
                    "BuildLogicalPlanForTest expected query statement for {sql:?}, got {other:?}"
                )));
            }
        };
        let eval_ctx = ZonedNoColumns(self.time_zone.clone());
        let mut builder = PlanBuilder::new(
            source,
            &eval_ctx,
            &self.plan_ids,
            &self.column_ids,
            self.time_zone.clone(),
        );
        let plan = builder.build_query_stmt(&query, false)?;
        let opt_flag = builder.get_opt_flag();
        Ok((plan, opt_flag))
    }

    /// Go `logicalOptimize(ctx, flag, lp)` with Go's exact `rule::flags::*`
    /// bitmask.
    ///
    /// # Errors
    ///
    /// Returns the rule's [`PlanError`] on failure.
    pub fn logical_optimize(
        &self,
        opt_flag: u64,
        plan: LogicalPlan,
    ) -> Result<LogicalPlan, PlanError> {
        let eval_ctx = ZonedNoColumns(self.time_zone.clone());
        let builder = RealFunctionBuilder::new(&eval_ctx);
        let ctx = RuleContext {
            estimator_options: Default::default(),
            allocator: &self.plan_ids,
            column_allocator: &self.column_ids,
            builder: &builder,
            eval_context: &eval_ctx,
            use_plan_cache: false,
            plan_cache_marker: None,
            allow_derive_topn: true,
            expr_pushdown_blacklist: Default::default(),
            disabled_rules: self.disabled_rules.clone(),
            statistics_load: None,
            opt_index_prune_threshold: 20,
            opt_prefix_index_single_scan: true,
            index_merge_enabled: true,
            no_index_merge_hint: false,
            in_explain_stmt: false,
            range_max_size: 0,
            selectivity_factor: tidb_planner_core_cost::SELECTION_FACTOR,
            range_fallback_handler: None,
            always_keep_join_key: true,
            enable_unsafe_substitute: false,
            enable_semi_join_rewrite: false,
            enable_null_aware_anti_join: true,
            enable_no_decorrelate_in_select: false,
            allow_eliminate_apply: true,
            prefer_index_merge_by_fix_control: false,
            index_merge_skip_range_scan_check: true,
            index_lookup_push_down_session: Default::default(),
            isolation_read_engines: "tikv,tiflash,tidb",
            tiflash_engine_removed_due_to_strict_sql_mode: false,
            join_reorder_threshold: 0,
            group_ndv_skew_ratio: tidb_vardef::defaults::DEF_OPT_RISK_GROUP_NDV_SKEW_RATIO,
            scale_ndv_skew_ratio: tidb_planner_cardinality::derive_stats::DEF_SCALE_NDV_SKEW_RATIO,
            allow_agg_push_down: self.allow_agg_push_down,
            advanced_join_reorder: true,
            cartesian_join_order_threshold: 0.0,
            join_reorder_through_proj: false,
            join_reorder_through_sel: false,
            outer_join_reorder: true,
            advanced_join_hint: true,
            hint_warning_sink: None,
            used_stats_recorder: None,
            ruv2_metrics: None,
            derive_stats_sink: None,
            mpp_enforced: false,
            cte_optimizer: None,
            data_source_stats: &crate::stats::CoreDataSourceStats,
            predicate_simplifier:
                &tidb_planner_core_rule::rule_predicate_simplification::RulePredicateSimplifier,
            access_path_resolver: &crate::access_path::CoreAccessPathResolver,
        };
        crate::rule::logical_optimize(&ctx, opt_flag, plan)
            .map(|outcome| outcome.plan)
            .map_err(|(_plan, err)| err)
    }
}

/// Go `core.BuildLogicalPlanForTest`: one-shot helper over `source`.
///
/// # Errors
///
/// Propagates parsing or planning errors.
pub fn build_logical_plan_for_test<S: TableSource>(
    source: &S,
    sql: &str,
) -> Result<(LogicalPlan, u64), PlanError> {
    LogicalTestRunner::new().build_logical_plan(source, sql)
}

/// Go `logicalOptimize`: one-shot helper with Go's exact `rule::flags::*`
/// bitmask.
///
/// # Errors
///
/// Propagates optimization rule errors.
pub fn logical_optimize_for_test(
    opt_flag: u64,
    plan: LogicalPlan,
) -> Result<LogicalPlan, PlanError> {
    LogicalTestRunner::new().logical_optimize(opt_flag, plan)
}
