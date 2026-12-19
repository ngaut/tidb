// Copyright 2026 PingCAP, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Regression tests for V2 snapshot full loads interacting with incremental
//! diff reloads in `InfoCache` (isolated in its own test binary because it
//! enables global `SCHEMA_CACHE_SIZE`).

use std::collections::BTreeMap;
use std::sync::Arc;

use tidb_ast::CiString;
use tidb_infoschema::cluster_catalog::{ClusterCatalogError, MetaPairs, MetaSnapshot};
use tidb_infoschema::infoschema_v2::{CachedTable, Data, TableLoader};
use tidb_infoschema_issyncer::catalog_reload::load_info_schema_for_mode;
use tidb_infoschema_issyncer::catalog_watch::InfoCache;
use tidb_meta::key;
use tidb_model::action_type::ActionType;
use tidb_model::{GoShared, SchemaState, TableInfo};

struct FakeSnapshot {
    entries: BTreeMap<Vec<u8>, Vec<u8>>,
    ts: u64,
}

impl FakeSnapshot {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            ts: 100,
        }
    }

    fn put(&mut self, key: Vec<u8>, value: impl Into<Vec<u8>>) {
        self.entries.insert(key, value.into());
    }

    fn remove(&mut self, key: &[u8]) {
        self.entries.remove(key);
    }

    fn commit_diff(&mut self, version: i64, diff_json: &str) {
        self.ts += 10;
        self.put(
            key::schema_version_kv_key(),
            version.to_string().into_bytes(),
        );
        self.put(key::schema_diff_kv_key(version), diff_json.as_bytes());
    }
}

impl MetaSnapshot for FakeSnapshot {
    fn get(&mut self, key: &[u8]) -> Result<Option<Vec<u8>>, ClusterCatalogError> {
        Ok(self.entries.get(key).cloned())
    }

    fn scan_prefix(&mut self, prefix: &[u8]) -> Result<MetaPairs, ClusterCatalogError> {
        Ok(self
            .entries
            .range(prefix.to_vec()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect())
    }

    fn start_ts(&self) -> u64 {
        self.ts
    }
}

fn db_kv_key(db_id: i64) -> Vec<u8> {
    key::database_kv_key(db_id)
}

fn table_kv_key(db_id: i64, table_id: i64) -> Vec<u8> {
    key::table_kv_key(db_id, table_id)
}

fn go_table(id: i64, name: &str, lower: &str) -> String {
    format!(
        r#"{{"id":{id},"name":{{"O":"{name}","L":"{lower}"}},"charset":"utf8mb4","collate":"utf8mb4_bin","cols":[{{"id":1,"name":{{"O":"a","L":"a"}},"offset":0,"origin_default":null,"default":null,"default_bit":null,"default_is_expr":false,"type":{{"Tp":8,"Flag":0,"Flen":20,"Decimal":0,"Charset":"binary","Collate":"binary","Elems":null,"ElemsIsBinaryLit":null,"Array":false}},"state":5,"comment":"","hidden":false,"generated_expr_string":"","generated_stored":false,"dependences":null,"version":2}}],"index_info":null,"constraint_info":null,"fk_info":null,"state":5,"pk_is_handle":false,"is_common_handle":false,"common_handle_version":0,"comment":"","auto_inc_id":0,"auto_id_cache":0,"auto_rand_id":0,"max_col_id":1,"max_idx_id":0,"max_cst_id":0,"update_timestamp":0,"ShardRowIDBits":0,"max_shard_row_id_bits":0,"auto_random_bits":0,"auto_random_range_bits":0,"pre_split_regions":0,"partition":null,"compression":"","view":null,"sequence":null,"Lock":null,"version":5,"tiflash_replica":null,"is_columnar":false,"temp_table_type":0,"cache_table_status":0,"policy_ref_info":null,"stats_options":null,"exchange_partition_info":null,"ttl_info":null}}"#
    )
}

fn diff_json(version: i64, action: ActionType, schema_id: i64, table_id: i64) -> String {
    format!(
        r#"{{"version":{version},"type":{},"schema_id":{schema_id},"table_id":{table_id},"old_table_id":0,"old_schema_id":0,"regenerate_schema_map":false,"affected_options":null}}"#,
        action.0
    )
}

struct FakeLoader;
impl TableLoader for FakeLoader {
    fn load_table(
        &self,
        db_id: i64,
        table_id: i64,
        _: u64,
    ) -> Result<CachedTable, ClusterCatalogError> {
        let name = match table_id {
            77 => "rows",
            78 => "other",
            79 => "rows",
            other => return Err(ClusterCatalogError::Snapshot(format!("unknown table {other}"))),
        };
        let mut info = TableInfo {
            id: table_id,
            db_id,
            name: CiString::new(name),
            state: SchemaState::PUBLIC,
            ..Default::default()
        };
        info.columns = vec![tidb_model::column::ColumnInfo {
            id: 1,
            name: CiString::new("a"),
            state: SchemaState::PUBLIC,
            field_type: tidb_datatype::FieldType::new(tidb_datatype::FieldTypeCode::LongLong),
            ..Default::default()
        }]
        .into();
        let ids = tidb_table::table_from_meta::LocalTableAutoIds::default();
        let entry = tidb_table::table_from_meta::cluster_table(
            &info,
            &tidb_table::table_from_meta::AutoIdSource::In { db_id, ids: &ids },
        )
        .unwrap();
        let info = entry.meta();
        let table = Arc::new(tidb_infoschema::TableEntry::Kv(Arc::new(entry)));
        Ok(CachedTable {
            info,
            table,
            size: 64,
        })
    }

    fn list_tables(
        &self,
        _: i64,
        _: u64,
    ) -> Result<Vec<GoShared<TableInfo>>, ClusterCatalogError> {
        Ok(Vec::new())
    }
}

/// Regression for BUG-59 (`tp-test` `ADMIN CHECK TABLE` `Error 1146` right
/// before a full reload): when a V2 snapshot read (`load_with_ts`,
/// `is_snapshot=true`) falls back to a full load at a newer version `V`,
/// `v2_data_for_build` builds `V` into an isolated `Data::new()`. Without the
/// fix:
/// 1) `V` entered `InfoCache` and became `latest_cached()`,
/// 2) `init_with_db_infos_v2` did not clear `db.table_name2id`,
/// 3) the next incremental diff `V+1` carried `v2_origin` pointing to the
///    isolated `Data`, failed `Arc::ptr_eq` against `shared_data`, fell into
///    `shared_data.reset_before_full_load(V+1)`, and resurrected dropped table
///    IDs from stale `table_name2id` (or tombstoned untouched tables).
#[test]
fn snapshot_v2_full_load_followed_by_diff_preserves_shared_v2_data() {
    tidb_planner::init();
    tidb_vardef::SCHEMA_CACHE_SIZE.store(512 * 1024 * 1024, std::sync::atomic::Ordering::SeqCst);
    let mut snapshot = FakeSnapshot::new();
    snapshot.put(
        db_kv_key(3),
        r#"{"id":3,"db_name":{"O":"Campaign","L":"campaign"},"charset":"utf8mb4","collate":"utf8mb4_bin","state":5}"#,
    );
    snapshot.put(table_kv_key(3, 77), go_table(77, "Rows", "rows"));
    snapshot.put(table_kv_key(3, 78), go_table(78, "Other", "other"));
    snapshot.commit_diff(100, &diff_json(100, ActionType::ACTION_CREATE_TABLE, 3, 77));

    let current = load_info_schema_for_mode(&mut snapshot, true).unwrap();
    let cache = InfoCache::new(current);
    let shared_data = Arc::clone(&cache.data);
    let loader: Arc<dyn TableLoader> = Arc::new(FakeLoader);
    cache.install_schema_builder(Box::new(move |loaded, _previous, is_snapshot| {
        let mut schema = loaded.metadata_copy();
        schema.inherit_loader_state(loaded);
        if schema.schema_ts() == 0 {
            schema.set_schema_ts(100);
        }
        let target_data = if is_snapshot && !schema.has_v2_origin() {
            Arc::new(Data::new())
        } else {
            Arc::clone(&shared_data)
        };
        schema.init_with_db_infos_v2(target_data, Arc::clone(&loader), 512 * 1024 * 1024);
        schema
    }));

    let published = cache.get_latest();
    assert!(published
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "rows")
        .is_some());

    // Version 101 forces a full load (`regenerate_schema_map = true`) during a
    // forward snapshot read (`load_with_ts`).
    snapshot.commit_diff(
        101,
        &format!(
            r#"{{"version":101,"type":{},"schema_id":3,"table_id":78,"old_table_id":0,"old_schema_id":0,"regenerate_schema_map":true,"affected_options":null}}"#,
            ActionType::ACTION_CREATE_TABLE.0
        ),
    );
    let snap_101 = cache.load_with_ts(&mut snapshot, 16).unwrap();
    assert_eq!(snap_101.schema_meta_version(), 101);
    assert!(snap_101
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "rows")
        .is_some());
    assert!(snap_101
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "other")
        .is_some());

    // Version 102 drops table 77 (`campaign.rows`).
    snapshot.remove(&table_kv_key(3, 77));
    snapshot.commit_diff(102, &diff_json(102, ActionType::ACTION_DROP_TABLE, 3, 77));
    let snap_102 = cache.load_with_ts(&mut snapshot, 16).unwrap();
    assert_eq!(snap_102.schema_meta_version(), 102);
    assert!(
        snap_102
            .v2()
            .unwrap()
            .table_item_by_name("campaign", "rows")
            .is_none(),
        "dropped table campaign.rows (id 77) must not be resurrected by stale table_name2id"
    );
    assert!(snap_102
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "other")
        .is_some());

    // Version 103 recreates `campaign.rows` with new ID 79. Live reload must
    // publish a `shared_data`-backed image with table ID 79 (not stale 77).
    snapshot.put(table_kv_key(3, 79), go_table(79, "Rows", "rows"));
    snapshot.commit_diff(103, &diff_json(103, ActionType::ACTION_CREATE_TABLE, 3, 79));
    let reloaded = cache.reload_with_ts(&mut snapshot, &published).unwrap();
    let live_103 = reloaded.catalog().expect("reloaded catalog");
    cache.upsert(live_103.clone());
    let latest = cache.get_latest();
    assert_eq!(latest.schema_meta_version(), 103);
    assert!(Arc::ptr_eq(&latest.v2().unwrap().data, &cache.data));
    let rows_item = latest
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "rows")
        .expect("recreated campaign.rows must exist");
    assert_eq!(rows_item.table_id, 79);
    assert!(latest
        .v2()
        .unwrap()
        .table_item_by_name("campaign", "other")
        .is_some());
}

/// A backwards full reload (`VersionWentBackwards`, e.g. from a stale read
/// whose stored schema version is older than the live cache) must build onto
/// an isolated `Data` instead of calling `reset_before_full_load` on the
/// shared live `Data` underneath concurrent readers of newer versions.
#[test]
fn backwards_v2_full_reload_does_not_tombstone_live_shared_data() {
    tidb_planner::init();
    tidb_vardef::SCHEMA_CACHE_SIZE.store(512 * 1024 * 1024, std::sync::atomic::Ordering::SeqCst);

    let mut snap_v10 = FakeSnapshot::new();
    snap_v10.put(
        db_kv_key(3),
        br#"{"id":3,"db_name":{"O":"Campaign","L":"campaign"},"charset":"utf8mb4","collate":"utf8mb4_bin","state":5}"#,
    );
    snap_v10.put(table_kv_key(3, 77), go_table(77, "Rows", "rows"));
    snap_v10.commit_diff(10, &diff_json(10, ActionType::ACTION_CREATE_TABLE, 3, 77));

    let mut snap_v11 = FakeSnapshot {
        entries: snap_v10.entries.clone(),
        ts: snap_v10.ts,
    };
    snap_v11.put(table_kv_key(3, 78), go_table(78, "Other", "other"));
    snap_v11.commit_diff(11, &diff_json(11, ActionType::ACTION_CREATE_TABLE, 3, 78));

    let initial = load_info_schema_for_mode(&mut snap_v11, true).unwrap();
    let cache = InfoCache::new(initial);
    let shared_data = Arc::clone(&cache.data);
    let loader: Arc<dyn TableLoader> = Arc::new(FakeLoader);
    cache.install_schema_builder(Box::new(move |loaded, _previous, is_snapshot| {
        let mut schema = loaded.metadata_copy();
        schema.inherit_loader_state(loaded);
        if schema.schema_ts() == 0 {
            schema.set_schema_ts(100);
        }
        let target_data = if is_snapshot && !schema.has_v2_origin() {
            Arc::new(Data::new())
        } else {
            Arc::clone(&shared_data)
        };
        schema.init_with_db_infos_v2(target_data, Arc::clone(&loader), 512 * 1024 * 1024);
        schema
    }));
    let published = cache.get_latest();
    assert_eq!(published.schema_meta_version(), 11);
    assert!(Arc::ptr_eq(&published.v2().unwrap().data, &cache.data));
    assert!(published.v2().unwrap().table_item_by_name("campaign", "other").is_some());

    // Simulate a backwards reload pass reading version 10 (older than live 11),
    // which triggers `ReloadedCatalog::Full { reason: VersionWentBackwards }`.
    let reloaded = cache.reload_with_ts(&mut snap_v10, &published).unwrap();
    assert!(
        matches!(
            reloaded,
            tidb_infoschema_issyncer::catalog_reload::ReloadedCatalog::Full { .. }
        ),
        "expected backwards reload to produce Full, got {reloaded:?}"
    );
    // Calling `upsert` with the backwards full catalog must NOT tombstone
    // `cache.data` at version 10 and must NOT replace published v11.
    let old_catalog = reloaded.catalog().expect("full catalog").clone();
    assert!(!cache.upsert(old_catalog), "older version must not replace published v11");

    // Both the cached v10 image and live v11 must be intact, and v10 must be
    // backed by an isolated `Data` (never mutating `cache.data`).
    let cached_v10 = cache
        .load_with_ts(&mut snap_v10, 16)
        .expect("historical v10 cached for snapshot reads");
    assert!(
        !Arc::ptr_eq(&cached_v10.v2().unwrap().data, &cache.data),
        "backwards full reload must use an isolated V2 Data, not shared live Data"
    );
    assert!(cached_v10.v2().unwrap().table_item_by_name("campaign", "rows").is_some());
    assert!(cached_v10.v2().unwrap().table_item_by_name("campaign", "other").is_none());
    let live_v11 = cache.get_latest();
    assert_eq!(live_v11.schema_meta_version(), 11);
    assert!(Arc::ptr_eq(&live_v11.v2().unwrap().data, &cache.data));
    assert!(live_v11.v2().unwrap().table_item_by_name("campaign", "rows").is_some());
    assert!(live_v11.v2().unwrap().table_item_by_name("campaign", "other").is_some());
}
