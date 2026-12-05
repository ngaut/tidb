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

//! Go `pkg/planner/core/stringer.go`: compact single-line operator strings
//! (`ToString`) and functional-dependency transfer strings (`FDToString`) used
//! by planner unit tests (such as `logical_plans_test.go` and
//! `funcdep/extract_fd_test.go`).

use std::fmt::Write as _;

use tidb_datatype::SessionTimeZone;
use tidb_expr::column::Column;
use tidb_expr::explain::{
    ExpressionTextStyle, RedactionMode, physical_expression_text_with_columns,
};
use tidb_expr::expression::Expression;
use tidb_expr::schema::Schema;
use tidb_exprctx::{Columns, ZonedNoColumns};
use tidb_expression_aggregation::{AggFuncDesc, ByItems, WindowFuncDesc};
use tidb_planner_core_base::LogicalJoinType;
use tidb_planner_core_operator_logicalop::LogicalPlan;
use tidb_planner_core_operator_physicalop::PhysicalPlan;
use tidb_ranger::types::Ranges;

/// Go `core.ToString(p)` for a [`LogicalPlan`] using a default UTC evaluation
/// context.
#[must_use]
pub fn to_string_logical(plan: &LogicalPlan) -> String {
    let ctx = ZonedNoColumns(SessionTimeZone::utc());
    to_string_logical_with_ctx(&ctx, plan)
}

/// Go `core.ToString(p)` for a [`LogicalPlan`] using `ctx`.
#[must_use]
pub fn to_string_logical_with_ctx(ctx: &dyn Columns, plan: &LogicalPlan) -> String {
    let mut strs = Vec::new();
    let mut idxs = Vec::new();
    append_logical(ctx, plan, &mut strs, &mut idxs);
    strs.join("->")
}

/// Go `core.ToString(p)` for a [`PhysicalPlan`] using a default UTC evaluation
/// context.
#[must_use]
pub fn to_string_physical(plan: &PhysicalPlan) -> String {
    let ctx = ZonedNoColumns(SessionTimeZone::utc());
    to_string_physical_with_ctx(&ctx, plan)
}

/// Go `core.ToString(p)` for a [`PhysicalPlan`] using `ctx`.
#[must_use]
pub fn to_string_physical_with_ctx(ctx: &dyn Columns, plan: &PhysicalPlan) -> String {
    let mut strs = Vec::new();
    let mut idxs = Vec::new();
    append_physical(ctx, plan, &mut strs, &mut idxs);
    strs.join("->")
}

/// Go `core.FDToString(p)`: functional-dependency transfer chain bottom-up
/// separated by ` >>> `.
#[must_use]
pub fn fd_to_string(plan: &LogicalPlan) -> String {
    let mut strs = Vec::new();
    append_fd_string(plan, &mut strs);
    strs.reverse();
    strs.join(" >>> ")
}

fn append_fd_string(plan: &LogicalPlan, strs: &mut Vec<String>) {
    match plan {
        LogicalPlan::Projection(_) | LogicalPlan::Aggregation(_) => {
            strs.push(format!("{{{}}}", plan.extract_fd()));
            for child in plan.children() {
                append_fd_string(child, strs);
            }
        }
        LogicalPlan::DataSource(_)
        | LogicalPlan::Apply(_)
        | LogicalPlan::Join(_)
        | LogicalPlan::UnionAll(_) => {
            strs.push(format!("{{{}}}", plan.extract_fd()));
        }
        _ => {}
    }
}

fn expr_string_with_ctx(ctx: &dyn Columns, expr: &Expression) -> String {
    physical_expression_text_with_columns(
        ctx,
        expr,
        &[],
        ExpressionTextStyle::StringWithCtx(RedactionMode::Disabled),
    )
    .unwrap_or_else(|| format!("{expr:?}"))
}

fn col_string_with_ctx(ctx: &dyn Columns, col: &Column) -> String {
    expr_string_with_ctx(ctx, &Expression::Column(col.clone()))
}

fn col_explain_info(ctx: &dyn Columns, col: &Column) -> String {
    physical_expression_text_with_columns(
        ctx,
        &Expression::Column(col.clone()),
        &[],
        ExpressionTextStyle::Explain,
    )
    .unwrap_or_else(|| format!("{col:?}"))
}

/// Go `expression.StringifyExpressionsWithCtx(ectx, exprs)`.
#[must_use]
pub fn stringify_expressions(ctx: &dyn Columns, exprs: &[Expression]) -> String {
    let mut out = String::from("[");
    for (i, expr) in exprs.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&expr_string_with_ctx(ctx, expr));
    }
    out.push(']');
    out
}

/// Go `util.StringifyByItemsWithCtx(ectx, byItems)`.
#[must_use]
pub fn stringify_by_items(ctx: &dyn Columns, items: &[ByItems]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&expr_string_with_ctx(ctx, &item.expr));
        if item.desc {
            out.push_str(" true");
        }
    }
    out.push(']');
    out
}

fn agg_string_with_ctx(ctx: &dyn Columns, agg: &AggFuncDesc) -> String {
    let mut out = String::new();
    out.push_str(agg.name());
    out.push('(');
    for (i, arg) in agg.args().iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&expr_string_with_ctx(ctx, arg));
    }
    out.push(')');
    out
}

fn window_desc_string_with_ctx(ctx: &dyn Columns, desc: &WindowFuncDesc) -> String {
    let mut out = String::new();
    out.push_str(&desc.base.name);
    out.push('(');
    for (i, arg) in desc.base.args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&expr_string_with_ctx(ctx, arg));
    }
    out.push(')');
    out
}

/// Go `physicalop.FormatWindowFuncDescs(ectx, buffer, descs, schema)`.
fn format_window_func_descs(
    ctx: &dyn Columns,
    descs: &[WindowFuncDesc],
    schema: Option<&Schema>,
) -> String {
    let mut out = String::new();
    let cols = schema.map(|s| s.columns.as_slice()).unwrap_or(&[]);
    let start_idx = cols.len().saturating_sub(descs.len());
    for (i, desc) in descs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&window_desc_string_with_ctx(ctx, desc));
        out.push_str("->");
        if let Some(col) = cols.get(start_idx + i) {
            out.push_str(&col_explain_info(ctx, col));
        }
    }
    out
}

fn format_ranges(ranges: &Ranges) -> String {
    let mut out = String::from("[");
    for (i, range) in ranges.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{range}");
    }
    out.push(']');
    out
}

fn need_include_children_logical(plan: &LogicalPlan) -> bool {
    matches!(
        plan,
        LogicalPlan::UnionAll(_) | LogicalPlan::PartitionUnionAll(_)
    ) || plan.children().len() > 1
}

fn need_include_children_physical(plan: &PhysicalPlan) -> bool {
    matches!(plan, PhysicalPlan::UnionAll(_)) || plan.children().len() > 1
}

fn pop_children(strs: &mut Vec<String>, idxs: &mut Vec<usize>) -> Vec<String> {
    let idx = idxs.pop().unwrap_or(0);
    strs.split_off(idx)
}

fn append_logical(
    ctx: &dyn Columns,
    plan: &LogicalPlan,
    strs: &mut Vec<String>,
    idxs: &mut Vec<usize>,
) {
    if need_include_children_logical(plan) {
        idxs.push(strs.len());
    }
    for child in plan.children() {
        append_logical(ctx, child, strs, idxs);
    }

    let s = match plan {
        LogicalPlan::Apply(_) => {
            let children = pop_children(strs, idxs);
            format!("Apply{{{}}}", children.join("->"))
        }
        LogicalPlan::MaxOneRow(_) => "MaxOneRow".to_owned(),
        LogicalPlan::Limit(_) => "Limit".to_owned(),
        LogicalPlan::Lock(_) => "Lock".to_owned(),
        LogicalPlan::Show(show) => match &show.extractor {
            Some(ext) => format!("Show({ext:?})"),
            None => "Show".to_owned(),
        },
        LogicalPlan::ShowDDLJobs(_) => "ShowDDLJobs".to_owned(),
        LogicalPlan::Sort(_) => "Sort".to_owned(),
        LogicalPlan::Join(join) => {
            let children = pop_children(strs, idxs);
            let mut out = format!("Join{{{}}}", children.join("->"));
            for eq in &join.equal_conditions {
                if eq.args.len() >= 2 {
                    let l = expr_string_with_ctx(ctx, &eq.args[0]);
                    let r = expr_string_with_ctx(ctx, &eq.args[1]);
                    let _ = write!(out, "({l},{r})");
                }
            }
            out
        }
        LogicalPlan::UnionAll(_) => {
            let children = pop_children(strs, idxs);
            format!("UnionAll{{{}}}", children.join("->"))
        }
        LogicalPlan::PartitionUnionAll(_) => {
            let children = pop_children(strs, idxs);
            format!("PartitionUnionAll{{{}}}", children.join("->"))
        }
        LogicalPlan::Sequence(_) => {
            let children = pop_children(strs, idxs);
            format!("Sequence{{{}}}", children.join(","))
        }
        LogicalPlan::DataSource(ds) => {
            if ds.partition_def_idx.is_some() {
                format!("Partition({})", ds.physical_table_id)
            } else if let Some(alias) = ds.table_as_name.as_deref().filter(|s| !s.is_empty()) {
                format!("DataScan({alias})")
            } else {
                let tbl_name = ds
                    .table_info
                    .as_ref()
                    .map(|t| t.read().name.original().to_owned())
                    .unwrap_or_else(|| ds.table_name().to_owned());
                format!("DataScan({tbl_name})")
            }
        }
        LogicalPlan::Selection(sel) => {
            format!("Sel({})", stringify_expressions(ctx, &sel.conditions))
        }
        LogicalPlan::Projection(_) => "Projection".to_owned(),
        LogicalPlan::TopN(topn) => format!(
            "TopN({},{},{})",
            stringify_by_items(ctx, &topn.by_items),
            topn.offset,
            topn.count
        ),
        LogicalPlan::TableDual(_) => "Dual".to_owned(),
        LogicalPlan::Aggregation(agg) => {
            let mut out = String::from("Aggr(");
            for (i, func) in agg.agg_funcs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&agg_string_with_ctx(ctx, func));
            }
            out.push(')');
            out
        }
        LogicalPlan::Window(win) => format!(
            "Window({})",
            format_window_func_descs(ctx, &win.window_func_descs, win.base.base.schema())
        ),
        LogicalPlan::CTE(_) => "*logicalop.LogicalCTE".to_owned(),
        LogicalPlan::CTETable(_) => "*logicalop.LogicalCTETable".to_owned(),
        LogicalPlan::UnionScan(_) => "*logicalop.LogicalUnionScan".to_owned(),
        LogicalPlan::TiKVSingleGather(_) => "*logicalop.TiKVSingleGather".to_owned(),
        LogicalPlan::TableScan(_) => "*logicalop.LogicalTableScan".to_owned(),
        LogicalPlan::IndexScan(_) => "*logicalop.LogicalIndexScan".to_owned(),
        LogicalPlan::Expand(_) => "*logicalop.LogicalExpand".to_owned(),
        LogicalPlan::MemTable(_) => "*logicalop.LogicalMemTable".to_owned(),
    };
    strs.push(s);
}

fn append_physical(
    ctx: &dyn Columns,
    plan: &PhysicalPlan,
    strs: &mut Vec<String>,
    idxs: &mut Vec<usize>,
) {
    if !matches!(plan, PhysicalPlan::ExchangeReceiver(_)) {
        if need_include_children_physical(plan) {
            idxs.push(strs.len());
        }
        for child in plan.children() {
            append_physical(ctx, child, strs, idxs);
        }
    }

    let s = match plan {
        PhysicalPlan::IndexScan(scan) => {
            let tbl = scan
                .table
                .as_ref()
                .map(|t| t.read().name.lowercase().to_owned())
                .unwrap_or_default();
            let idx = scan
                .index
                .as_ref()
                .map(|i| i.read().name.lowercase().to_owned())
                .unwrap_or_else(|| scan.index_name.to_ascii_lowercase());
            format!("Index({tbl}.{idx}){}", format_ranges(&scan.ranges))
        }
        PhysicalPlan::TableScan(scan) => {
            let tbl = scan
                .table
                .as_ref()
                .map(|t| t.read().name.lowercase().to_owned())
                .unwrap_or_default();
            format!("Table({tbl})")
        }
        PhysicalPlan::HashJoin(hj) => {
            let children = pop_children(strs, idxs);
            let prefix = if hj.inner_child_idx == 0 {
                "RightHashJoin"
            } else {
                "LeftHashJoin"
            };
            let mut out = format!("{prefix}{{{}}}", children.join("->"));
            for eq in &hj.equal_conditions {
                if eq.args.len() >= 2 {
                    let l = expr_string_with_ctx(ctx, &eq.args[0]);
                    let r = expr_string_with_ctx(ctx, &eq.args[1]);
                    let _ = write!(out, "({l},{r})");
                }
            }
            out
        }
        PhysicalPlan::MergeJoin(mj) => {
            let children = pop_children(strs, idxs);
            let id = match mj.join_type {
                LogicalJoinType::Semi => "MergeSemiJoin",
                LogicalJoinType::AntiSemi => "MergeAntiSemiJoin",
                LogicalJoinType::LeftOuterSemi => "MergeLeftOuterSemiJoin",
                LogicalJoinType::AntiLeftOuterSemi => "MergeAntiLeftOuterSemiJoin",
                LogicalJoinType::LeftOuter => "MergeLeftOuterJoin",
                LogicalJoinType::RightOuter => "MergeRightOuterJoin",
                LogicalJoinType::Inner => "MergeInnerJoin",
                LogicalJoinType::FullOuter => "MergeJoin",
            };
            let mut out = format!("{id}{{{}}}", children.join("->"));
            for (l, r) in mj.left_join_keys.iter().zip(&mj.right_join_keys) {
                let _ = write!(
                    out,
                    "({},{})",
                    col_string_with_ctx(ctx, l),
                    col_string_with_ctx(ctx, r)
                );
            }
            out
        }
        PhysicalPlan::Apply(_) => {
            let children = pop_children(strs, idxs);
            format!("Apply{{{}}}", children.join("->"))
        }
        PhysicalPlan::MaxOneRow(_) => "MaxOneRow".to_owned(),
        PhysicalPlan::Limit(_) => "Limit".to_owned(),
        PhysicalPlan::Lock(_) => "Lock".to_owned(),
        PhysicalPlan::Show(show) => match &show.extractor {
            Some(ext) => format!("Show({ext:?})"),
            None => "Show".to_owned(),
        },
        PhysicalPlan::ShowDDLJobs(_) => "ShowDDLJobs".to_owned(),
        PhysicalPlan::Sort(_) => "Sort".to_owned(),
        PhysicalPlan::UnionAll(_) => {
            let children = pop_children(strs, idxs);
            format!("UnionAll{{{}}}", children.join("->"))
        }
        PhysicalPlan::Sequence(_) => {
            let children = pop_children(strs, idxs);
            format!("Sequence{{{}}}", children.join(","))
        }
        PhysicalPlan::Selection(sel) => {
            format!("Sel({})", stringify_expressions(ctx, &sel.conditions))
        }
        PhysicalPlan::Projection(_) => "Projection".to_owned(),
        PhysicalPlan::TopN(topn) => format!(
            "TopN({},{},{})",
            stringify_by_items(ctx, &topn.by_items),
            topn.offset,
            topn.count
        ),
        PhysicalPlan::TableDual(_) => "Dual".to_owned(),
        PhysicalPlan::HashAgg(_) => "HashAgg".to_owned(),
        PhysicalPlan::StreamAgg(_) => "StreamAgg".to_owned(),
        PhysicalPlan::TableReader(r) => {
            let inner = r
                .table_plan
                .as_deref()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .unwrap_or_default();
            format!("TableReader({inner})")
        }
        PhysicalPlan::IndexReader(r) => {
            let inner = r
                .index_plan
                .as_deref()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .unwrap_or_default();
            format!("IndexReader({inner})")
        }
        PhysicalPlan::IndexLookUpReader(r) => {
            let idx = r
                .index_plan
                .as_deref()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .unwrap_or_default();
            let tbl = r
                .table_plan
                .as_deref()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .unwrap_or_default();
            format!("IndexLookUp({idx}, {tbl})")
        }
        PhysicalPlan::IndexMergeReader(r) => {
            let partials: Vec<String> = r
                .partial_plans_raw
                .iter()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .collect();
            let tbl = r
                .table_plan
                .as_deref()
                .map(|p| to_string_physical_with_ctx(ctx, p))
                .unwrap_or_default();
            format!(
                "IndexMergeReader(PartialPlans->[{}], TablePlan->{tbl})",
                partials.join(", ")
            )
        }
        PhysicalPlan::UnionScan(u) => {
            format!("UnionScan({})", stringify_expressions(ctx, &u.conditions))
        }
        PhysicalPlan::IndexJoin(ij) => {
            let children = pop_children(strs, idxs);
            let mut out = format!("IndexJoin{{{}}}", children.join("->"));
            for (l, r) in ij.outer_join_keys.iter().zip(&ij.inner_join_keys) {
                let _ = write!(
                    out,
                    "({},{})",
                    col_string_with_ctx(ctx, l),
                    col_string_with_ctx(ctx, r)
                );
            }
            out
        }
        PhysicalPlan::IndexHashJoin(ihj) => {
            let children = pop_children(strs, idxs);
            let mut out = format!("IndexHashJoin{{{}}}", children.join("->"));
            for (l, r) in ihj
                .physical_index_join
                .outer_join_keys
                .iter()
                .zip(&ihj.physical_index_join.inner_join_keys)
            {
                let _ = write!(
                    out,
                    "({},{})",
                    col_string_with_ctx(ctx, l),
                    col_string_with_ctx(ctx, r)
                );
            }
            out
        }
        PhysicalPlan::Dml(dml) => match &dml.select_plan {
            Some(sel) => format!(
                "{}->{}",
                to_string_physical_with_ctx(ctx, sel),
                dml.go_operator
            ),
            None => dml.go_operator.clone(),
        },
        PhysicalPlan::Window(win) => format!(
            "Window({})",
            format_window_func_descs(ctx, &win.window_func_descs, win.base.base.schema())
        ),
        PhysicalPlan::Shuffle(sh) => {
            format!("Partition({})", sh.explain_info(false).unwrap_or_default())
        }
        PhysicalPlan::ShuffleReceiver(_) => "PartitionReceiverStub()".to_owned(),
        PhysicalPlan::PointGet(pg) => {
            let tbl = pg
                .tbl_info
                .as_ref()
                .map(|t| t.read().name.lowercase().to_owned())
                .unwrap_or_default();
            if let Some(idx_id) = pg.index_id {
                let idx = pg
                    .tbl_info
                    .as_ref()
                    .and_then(|t| {
                        t.read()
                            .indices
                            .iter_deref()
                            .find(|i| i.read().id == idx_id)
                            .map(|i| i.read().name.lowercase().to_owned())
                    })
                    .unwrap_or_default();
                format!("PointGet(Index({tbl}.{idx}){})", format_ranges(&pg.ranges))
            } else {
                let pk = pg
                    .tbl_info
                    .as_ref()
                    .map(|t| t.read().get_pk_name().lowercase().to_owned())
                    .unwrap_or_default();
                format!("PointGet(Handle({tbl}.{pk}){})", format_ranges(&pg.ranges))
            }
        }
        PhysicalPlan::BatchPointGet(bpg) => {
            format!("BatchPointGet({})", format_ranges(&bpg.ranges))
        }
        PhysicalPlan::ExchangeReceiver(recv) => {
            let mut out = String::from("Recv(");
            for task in &recv.tasks {
                let _ = write!(out, "{}, ", task.id);
            }
            out.push(')');
            out
        }
        PhysicalPlan::ExchangeSender(send) => {
            let mut out = String::from("Send(");
            for task in &send.target_tasks {
                let _ = write!(out, "{}, ", task.id);
            }
            out.push(')');
            out
        }
        PhysicalPlan::CTE(cte) => {
            let id = cte
                .cte
                .read()
                .map(|c| c.id_for_storage)
                .unwrap_or_default();
            format!("CTEReader({id})")
        }
        other => format!("*physicalop.{other:?}"),
    };
    strs.push(s);
}
