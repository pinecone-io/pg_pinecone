//! `ambuild`'s local-mode path. Block layout is fixed and computed entirely
//! up front, before any page is written, so every page is written exactly
//! once, in strictly increasing block order:
//! - block 0: the metapage ([`metapage::write`]).
//! - block 1 (FILTERED clustered builds only): the filter-stats page
//!   ([`super::stats`]).
//! - next `D` blocks: the `D`-page centroid directory
//!   ([`pages::dir_page_count`]).
//! - remaining blocks: each list's page chain, lists in order `0..n_lists`,
//!   empty lists contributing zero pages.
//!
//! This relies on `ReadBufferExtended(index, forknum, P_NEW, ...)` handing
//! out strictly sequential block numbers for a relation with no concurrent
//! writers — true here: `ambuild` runs under the exclusive lock `CREATE
//! INDEX`/`REINDEX` already holds on a brand-new (zero-page) index relation.
//! That determinism is what lets the centroid directory's `list_head`
//! pointers be computed once, arithmetically, before any list page exists —
//! no second "patch up the directory" pass needed.
//!
//! Every row is encoded (RaBitQ, `rabitq::encode_into`) against the centroid it is assigned to; a
//! cosine index encodes the unit vector `x / |x|` (k-means is spherical already). Codes depend on
//! nothing but `(seed, row, centroid)`, so any `build_parallelism` writes the same bytes.
//!
//! Each page is its own `GenericXLogStart`/`Finish` pair (one page per WAL
//! record — trivially inside `MAX_GENERIC_XLOG_PAGES`'s 4-page/record cap),
//! the same pattern `metapage::write`/0.3's original `write_metapage` already
//! used for the single-page case. A future optimization could batch large builds the way
//! core btree/gin avoid per-page WAL entirely under `wal_level = minimal`
//! (`RelationNeedsWAL`) — deferred; correctness, not throughput, is the bar here.

use std::borrow::Cow;
use std::{ffi::c_void, thread};

use pgrx::PgMemoryContexts;
use pgrx::prelude::*;

use super::{
    calibrate,
    kmeans::{self, KMeans},
    metapage::{self, FilterKind, INVALID_BLOCK, MetaPage, Mode, QueriesSource},
    metric::{Metric, normalise_into},
    options::Options,
    pages::{self, ListBody, ListRecord},
    queries::{self, Draw, Drawn},
    rabitq::{self, Code, EncodeScratch},
    rotation::Rotation,
    rows::{ChunkedRows, Rows},
    scan::ASSUMED_TOP_K,
    stats::FilterStats,
};

const P_NEW: pg_sys::BlockNumber = 0xFFFFFFFF;

const ASSIGN_BATCH_ROWS: usize = 65_536;

/// Wall time and `RssAnon` per build phase, logged at `DEBUG1` once the build is done.
/// `kmeans` includes drawing the `calibration_queries` sample.
struct Phases {
    last: std::time::Instant,
    done: Vec<(&'static str, f64, Option<u64>)>,
}

impl Phases {
    fn start() -> Self {
        Self {
            last: std::time::Instant::now(),
            done: Vec::new(),
        }
    }

    fn end(&mut self, name: &'static str) {
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        self.done.push((name, seconds, rss_anon_bytes()));
        self.last = now;
    }

    fn report(&self) {
        let mut line = String::new();
        for (i, (name, seconds, rss)) in self.done.iter().enumerate() {
            if i > 0 {
                line.push_str(", ");
            }
            line.push_str(&format!("{name} {seconds:.2} s"));
            if let Some(bytes) = rss {
                let label = if i == 0 { "RssAnon " } else { "" };
                line.push_str(&format!(" ({label}{:.2} GB)", *bytes as f64 / 1e9));
            }
        }
        pgrx::debug1!("pg_pinecone: build phases: {line}");
    }
}

/// The backend's private resident memory, which, unlike `ps` RSS, leaves out `shared_buffers`.
#[cfg(target_os = "linux")]
fn rss_anon_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = status
        .lines()
        .find_map(|l| l.strip_prefix("RssAnon:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kb * 1024)
}

#[cfg(not(target_os = "linux"))]
fn rss_anon_bytes() -> Option<u64> {
    None
}

/// A build holds every vector until its pages are written. Past half the memory it can use (or
/// `maintenance_work_mem`, if larger) it risks being killed for memory, so it says so once. It counts
/// the floats only: each row's TID and filter value, chunk slack, and later its code and assignment
/// come on top, a fair share at low dimensions. The other half of memory is what covers them, so do
/// not raise the limit to all of it.
struct MemoryBudget {
    limit: Option<u64>,
    held: u64,
    noticed: bool,
}

impl MemoryBudget {
    fn new() -> Self {
        let mwm = unsafe { pg_sys::maintenance_work_mem } as u64 * 1024;
        Self {
            limit: budget_bytes(usable_memory_bytes(), mwm),
            held: 0,
            noticed: false,
        }
    }

    /// True the first time the bytes held pass the limit.
    fn hold(&mut self, bytes: u64) -> bool {
        self.held += bytes;
        match self.limit {
            Some(limit) if !self.noticed && self.held > limit => {
                self.noticed = true;
                true
            }
            _ => false,
        }
    }
}

fn budget_bytes(usable: Option<u64>, maintenance_work_mem: u64) -> Option<u64> {
    usable.map(|bytes| (bytes / 2).max(maintenance_work_mem))
}

/// Physical memory, or the cgroup v2 limit if lower: in a container the cgroup is what the OOM
/// killer enforces, and the limit in force is the smallest `memory.max` on the way to the root.
/// `None` where neither can be read (not Linux).
fn usable_memory_bytes() -> Option<u64> {
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| meminfo_total(&t));
    let cgroup = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|t| cgroup_v2_path(&t).map(str::to_owned))
        .and_then(|path| {
            cgroup_and_ancestors(&path)
                .filter_map(|dir| {
                    std::fs::read_to_string(format!("/sys/fs/cgroup{dir}/memory.max")).ok()
                })
                .filter_map(|t| cgroup_limit(&t))
                .min()
        });
    match (total, cgroup) {
        (Some(t), Some(c)) => Some(t.min(c)),
        (t, c) => t.or(c),
    }
}

fn meminfo_total(meminfo: &str) -> Option<u64> {
    let kb = meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?;
    Some(kb * 1024)
}

fn cgroup_v2_path(proc_self_cgroup: &str) -> Option<&str> {
    proc_self_cgroup.lines().find_map(|l| l.strip_prefix("0::"))
}

fn cgroup_and_ancestors(path: &str) -> impl Iterator<Item = &str> {
    std::iter::successors(Some(path.trim_end_matches('/')), |dir| {
        (!dir.is_empty()).then(|| &dir[..dir.rfind('/').unwrap_or(0)])
    })
}

/// `max` means no limit.
fn cgroup_limit(memory_max: &str) -> Option<u64> {
    memory_max.trim().parse().ok()
}

/// The one optional filter key column a composite index carries
/// (`CREATE INDEX ... USING pinecone (embedding <opclass>, tenant_id)`) —
/// resolved and validated by `am::ambuild` before this module runs.
pub(crate) struct FilterSpec {
    /// The filter column's HEAP attribute number.
    pub(crate) heap_attnum: i16,
    /// Never [`FilterKind::None`] — a `FilterSpec` only exists for a real
    /// filter column.
    pub(crate) kind: FilterKind,
}

/// One heap tuple as collected by [`collect_build_callback`]: TID, vector,
/// and — when the index has a filter column — that column's stored value
/// (`0` + `fnull = true` for SQL NULL; see `pages.rs`'s filter-array docs).
struct CollectedRow {
    tid: pg_sys::ItemPointerData,
    fval: i64,
    fnull: bool,
}

struct CollectState {
    rows: Vec<CollectedRow>,
    vectors: ChunkedRows,
    filter_kind: Option<FilterKind>,
    /// Reset after every row: the scan calls back in the build's context, so a detoasted
    /// copy would otherwise live until the statement ends.
    per_row: PgMemoryContexts,
    budget: MemoryBudget,
}

#[pg_guard]
unsafe extern "C-unwind" fn collect_build_callback(
    _index: pg_sys::Relation,
    tid: pg_sys::ItemPointer,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    _tuple_is_alive: bool,
    state: *mut c_void,
) {
    unsafe {
        // NULL vectors are skipped entirely — nothing to cluster or score
        // them against (matches `am::aminsert`'s own NULL handling). A NULL
        // FILTER value is the opposite: the row is fully indexed (it must
        // appear in unfiltered scans) and merely never matches an equality
        // scankey (`fnull` below).
        if *isnull {
            return;
        }
        let state = &mut *(state as *mut CollectState);
        let filter_kind = state.filter_kind;
        let (vector, fval, fnull) = state.per_row.switch_to(|_| {
            let vector = crate::am::parse_vector(*values);
            let (fval, fnull) = match filter_kind {
                None => (0, false),
                Some(kind) => {
                    if *isnull.add(1) {
                        (0, true)
                    } else {
                        (kind.datum_to_value(*values.add(1)), false)
                    }
                }
            };
            (vector, fval, fnull)
        });
        state.per_row.reset();
        reject_non_finite(&vector, *tid);
        if state
            .budget
            .hold(std::mem::size_of_val(vector.as_slice()) as u64)
        {
            notice_over_budget(state.rows.len() + 1, &state.budget);
        }
        state.vectors.push(&vector);
        state.rows.push(CollectedRow {
            tid: *tid,
            fval,
            fnull,
        });
    }
}

fn notice_over_budget(rows: usize, budget: &MemoryBudget) {
    pgrx::pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
        format!(
            "pg_pinecone: the build's vectors passed its memory budget of {:.2} GB at {rows} rows \
             (half the memory available to Postgres, or maintenance_work_mem if larger)",
            budget.limit.unwrap_or(0) as f64 / 1e9,
        ),
        pgrx::function_name!(),
    )
    .set_hint(
        "a native build that runs out of memory is killed; build on a machine with more memory, \
         or use engine => 'remote' for a table this size",
    )
    .report(PgLogLevel::NOTICE);
}

/// Raises for a vector with a NaN or infinite component, which the native engine cannot encode:
/// pgvector stores finite components only. (A finite vector whose square overflows `f32`, 1e20 per
/// component, is stored: its code has an infinite `rnorm` and a zero `dot`, its keys are NaN, and
/// `total_cmp` sorts them last, so it is never a candidate and never an error.)
fn reject_non_finite(vector: &[f32], tid: pg_sys::ItemPointerData) {
    if let Some(at) = super::metric::first_non_finite(vector) {
        let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
        crate::backend::bad_data(format!(
            "pg_pinecone: the vector at heap tuple ({block},{offset}) has a non-finite value (NaN or \
             Infinity) in component {}: the native engine cannot encode it",
            at + 1
        ))
        .hint(format!("fix or delete the row at ({block},{offset})"))
        .raise();
    }
}

/// A pseudo-random, index-specific default for `seed` when the `seed`
/// reloption is left at its `0` ("auto") default — combines the wall clock
/// with the new index's own oid so two indexes built back-to-back (even in
/// the same test run) don't silently share a rotation. Not
/// cryptographically meaningful and not required to be: any fixed draw
/// satisfies the random-rotation guarantees equally — this only needs to
/// *vary*, not to be secret.
fn derive_seed(index_relid: pg_sys::Oid) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ (index_relid.to_u32() as u64).wrapping_mul(0x9E3779B97F4A7C15)
}

/// The local-mode `ambuild` path — see this module's docstring for the block
/// layout. Returns `(heap_tuples, index_tuples)` for `IndexBuildResult`.
#[allow(clippy::too_many_arguments)] // one arg per ambuild-resolved build input
pub(crate) unsafe fn ambuild_local(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    heap_attnum: i16,
    dim: u32,
    metric: Metric,
    opts: &Options,
    filter: Option<FilterSpec>,
) -> (f64, f64) {
    // Dim-cap validation (Part A quick win #3) — REGARDLESS of row count,
    // unlike the pre-existing check this replaces (which only ran once the
    // build had already decided NOT to go flat, i.e. only for tables at or
    // above `small_n_threshold`). A small table that starts flat today can
    // still cross into IVF mode on a later `REINDEX` once it grows past that
    // threshold, and that future build would hit this exact page-layout
    // constraint then — surfacing it here, at CREATE INDEX time, on every
    // build regardless of size, means the error is discoverable up front
    // instead of on some future maintenance REINDEX. Checked before the
    // (potentially large) heap scan below, too, so a doomed build fails
    // without paying for it. See `pages::max_centroid_dimension`'s own docs
    // for the exact page-format constraint this enforces.
    if pages::dir_entries_per_page(dim as usize) == 0 {
        crate::backend::limit(format!(
            "pg_pinecone: local mode supports at most {} dimensions (a centroid must fit one \
             {}-byte page); column has {dim}",
            pages::max_centroid_dimension(),
            pg_sys::BLCKSZ,
        ))
        .hint("reduce the dimension, or use engine => 'remote'")
        .raise();
    }

    let (rotation_rounds, bq_bits, code_bits) = metapage::native_codec(dim);
    if opts.k_bits != 0 {
        notice!(
            "pg_pinecone: the k_bits reloption ({}) is ignored: codes are D bits, the dimension padded \
             up to a multiple of 64 ({code_bits} for this column)",
            opts.k_bits
        );
    }

    // REINDEX, VACUUM FULL, CLUSTER and TRUNCATE rebuild through `reindex_index`, which marks the index;
    // CREATE INDEX does not (nor does ALTER TABLE .. TYPE, which re-creates indexes through it, nor a
    // TRUNCATE of a table created in the same transaction), and the concurrent forms are refused for a
    // native index before this runs.
    let rebuild = unsafe { pg_sys::ReindexIsProcessingIndex((*index).rd_id) };

    let mut phases = Phases::start();
    let mut state = CollectState {
        rows: Vec::new(),
        vectors: ChunkedRows::new(dim as usize),
        filter_kind: filter.as_ref().map(|f| f.kind),
        per_row: PgMemoryContexts::new("pg_pinecone build row"),
        budget: MemoryBudget::new(),
    };
    unsafe {
        pg_sys::table_index_build_scan(
            heap,
            index,
            index_info,
            true,
            true,
            Some(collect_build_callback),
            &mut state as *mut CollectState as *mut c_void,
            std::ptr::null_mut(),
        );
    }
    let collected = state.rows;
    let vectors = state.vectors;
    phases.end("scan");

    let total = collected.len();
    if u32::try_from(total).is_err() {
        crate::backend::limit(format!(
            "pg_pinecone: a native index holds at most {} rows, the table has {total}",
            u32::MAX
        ))
        .hint("partition the table, or use engine => 'remote'")
        .raise();
    }
    let is_flat = total == 0 || total < opts.small_n_threshold as usize;
    let (filter_kind, filter_heap_attnum) = match &filter {
        Some(f) => (f.kind, f.heap_attnum),
        None => (FilterKind::None, 0),
    };

    if is_flat {
        if opts.calibration_queries.is_some() && !rebuild {
            notice!(
                "pg_pinecone: calibration_queries is not used: the index is flat ({total} rows, \
                 fewer than small_n_threshold = {})",
                opts.small_n_threshold
            );
        }
        // A flat (small-N bootstrap) index stores no per-record pages at all
        // — filtered or not — so it needs no stats page either: its scan
        // path reads the filter column straight off live heap tuples
        // (`scan.rs`'s flat path), exact by construction.
        unsafe {
            metapage::write(
                index,
                &MetaPage {
                    mode: Mode::Local,
                    metric,
                    is_flat: true,
                    heap_attnum,
                    dim,
                    n_lists: 0,
                    format: metapage::FORMAT_VERSION,
                    layout: metapage::LAYOUT_VERSION,
                    rotation_rounds,
                    bq_bits,
                    code_bits,
                    rescore_multiplier: opts.rescore_multiplier,
                    small_n_threshold: opts.small_n_threshold,
                    calib_nprobe: 0,
                    calib_pool: 0,
                    calib_samples: 0,
                    calib_reached: false,
                    calib_recall: 0.0,
                    calib_queries: QueriesSource::Rows,
                    target_recall: 0.0,
                    total_vectors: total as u32,
                    seed: 0,
                    centroid_dir_start: INVALID_BLOCK,
                    filter_kind,
                    filter_heap_attnum,
                    stats_start: INVALID_BLOCK,
                    inserted_since_build: 0,
                },
            );
        }
        phases.end("write");
        phases.report();
        return (total as f64, total as f64);
    }

    let seed = if opts.seed == 0 {
        derive_seed(unsafe { (*index).rd_id })
    } else {
        opts.seed as u64
    };
    // Before k-means, so a table of queries that cannot be used fails a CREATE INDEX early.
    let (drawn, queries_source) = if total < calibrate::MIN_ROWS {
        if opts.calibration_queries.is_some() && !rebuild {
            notice!(
                "pg_pinecone: calibration_queries is not used: calibrating needs at least {} rows, \
                 the table has {total}",
                calibrate::MIN_ROWS
            );
        }
        (None, QueriesSource::Rows)
    } else {
        match queries::draw(
            opts.calibration_queries.as_deref(),
            heap,
            heap_attnum,
            dim,
            seed,
            calibrate::query_sample_size(total),
            rebuild,
        ) {
            Draw::Unset => (None, QueriesSource::Rows),
            Draw::Fallback => (None, QueriesSource::Fallback),
            Draw::Drawn(drawn) => (Some(drawn), QueriesSource::Table),
        }
    };
    let n_lists_requested = if opts.n_lists == 0 {
        kmeans::default_n_lists(total)
    } else {
        opts.n_lists
    };
    // C7 parbuild: worker-thread budget for the two O(N * n_lists * dim)-ish
    // phases below (k-means training + the final per-row assign/encode
    // pass) — a pure CPU-budget knob, resolved once per build; see
    // `options::build_parallelism`'s own rustdoc for the default/bounds and
    // why it's a session GUC, not a persisted reloption.
    let parallelism = crate::local::options::build_parallelism();

    let (sample, rng) = kmeans::draw_sample(total, seed);
    let sample: Vec<&[f32]> = sample.iter().map(|&row| vectors.row(row)).collect();
    let km = KMeans::train_sample(
        &sample,
        dim as usize,
        n_lists_requested,
        metric,
        rng,
        parallelism,
    );
    drop(sample);
    let n_lists = km.centroids.len();
    phases.end("kmeans");

    let rotation = Rotation::new(seed, dim as usize);
    let code_bytes = pages::code_bytes(dim as usize);
    let has_filter = filter.is_some();

    // Assign every collected vector (not just the k-means sample) to its
    // nearest final centroid and encode it against that centroid, in parallel
    // (`assign_rows_parallel`) — each row's (cluster, code, rnorm, dot, rc) is
    // a pure function of that row's own vector plus the now-fixed
    // `km`/`rotation` state, so this needs none of `local::kmeans::update_step`'s
    // fixed-chunk-order care: computing it out of order is fine, since nothing
    // is summed across rows here. What DOES have to stay in order is which row
    // lands at which OFFSET within its list's page chain — `scan.rs`'s rescore
    // and `vacuum.rs`'s sweep don't care about intra-list order, but two builds
    // of the same data must still land identical bytes on disk (this module's
    // own determinism contract) — so the per-list row lists below are filled by
    // a single, ordinary sequential pass over `collected` in its original order.
    let mut assigned = Assigned::with_capacity(total, pages::code_bytes(rotation.dim()));
    vectors.for_each_batch(ASSIGN_BATCH_ROWS, &mut |batch| {
        assigned.append(assign_rows_parallel(
            batch,
            &km,
            &rotation,
            metric,
            parallelism,
        ));
    });
    let mut lists: Vec<Vec<u32>> = (0..n_lists).map(|_| Vec::new()).collect();
    for (row, &cluster) in assigned.cluster.iter().enumerate() {
        lists[cluster as usize].push(row as u32);
    }
    let list_counts: Vec<usize> = lists.iter().map(Vec::len).collect();
    phases.end("assign");

    // Plan the block layout up front (see module docstring): the optional
    // stats page sits at block 1, before the directory, so the directory's
    // start (and every list head) shifts by exactly `stats_pages`.
    let stats_pages = has_filter as usize;
    let dir_start = 1 + stats_pages as u32;
    let d_pages = pages::dir_page_count(n_lists, dim as usize);
    let mut list_heads = vec![INVALID_BLOCK; n_lists];
    let mut next_block: u32 = dir_start + d_pages as u32;
    for (i, &count) in list_counts.iter().enumerate() {
        let pc = pages::list_page_count(count, code_bytes, has_filter);
        if pc > 0 {
            list_heads[i] = next_block;
            next_block += pc as u32;
        }
    }

    let calibration = calibrate_defaults(
        opts,
        metric,
        seed,
        &vectors,
        &km,
        &lists,
        &assigned,
        parallelism,
        drawn.as_ref(),
    );
    let (calib_nprobe, calib_pool, calib_samples, calib_reached, calib_recall, calib_queries) =
        match &calibration {
            Some(c) => (
                c.nprobe,
                c.pool,
                c.samples,
                c.reached,
                c.recall as f32,
                queries_source,
            ),
            None => (0, 0, 0, false, 0.0, QueriesSource::Rows),
        };
    phases.end("calibrate");

    unsafe {
        metapage::write(
            index,
            &MetaPage {
                mode: Mode::Local,
                metric,
                is_flat: false,
                heap_attnum,
                dim,
                n_lists: n_lists as u32,
                format: metapage::FORMAT_VERSION,
                layout: metapage::LAYOUT_VERSION,
                rotation_rounds,
                bq_bits,
                code_bits,
                rescore_multiplier: opts.rescore_multiplier,
                small_n_threshold: opts.small_n_threshold,
                calib_nprobe,
                calib_pool,
                calib_samples,
                calib_reached,
                calib_recall,
                calib_queries,
                target_recall: opts.target_recall as f32,
                total_vectors: total as u32,
                seed,
                centroid_dir_start: dir_start,
                filter_kind,
                filter_heap_attnum,
                stats_start: if has_filter { 1 } else { INVALID_BLOCK },
                inserted_since_build: 0,
            },
        );

        if has_filter {
            let stats = FilterStats::compute(collected.iter().map(|r| (r.fval, r.fnull)));
            write_page(index, &stats.page_body());
        }

        write_dir_pages(
            index,
            dim as usize,
            &km.centroids,
            &list_heads,
            &list_counts,
            d_pages,
            dir_start,
        );

        let source = ListSource {
            collected: &collected,
            assigned: &assigned,
            code_bytes,
            has_filter,
        };
        for (i, rows) in lists.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            write_list_pages(index, &source, list_heads[i], rows);
        }
    }
    phases.end("write");
    phases.report();

    (total as f64, total as f64)
}

/// The sample the defaults are calibrated on (the `drawn` queries, else table rows), and what it
/// found: `None` when the table is too small to calibrate (`calibrate::MIN_ROWS`). Says what it chose
/// in a NOTICE.
#[allow(clippy::too_many_arguments)] // one arg per build-resolved input
fn calibrate_defaults(
    opts: &Options,
    metric: Metric,
    seed: u64,
    vectors: &dyn Rows,
    km: &KMeans,
    lists: &[Vec<u32>],
    assigned: &Assigned,
    parallelism: usize,
    drawn: Option<&Drawn>,
) -> Option<calibrate::Outcome> {
    let started = std::time::Instant::now();
    let built = calibrate::Built {
        metric,
        seed,
        kernel: super::scan::kernel_for_scan(),
        centroids: &km.centroids,
        lists,
        codes: &assigned.codes,
        rnorm: &assigned.rnorm,
        dot: &assigned.dot,
        rc: &assigned.rc,
    };
    let pinned_pool =
        (opts.rescore_multiplier > 0).then(|| opts.rescore_multiplier * ASSUMED_TOP_K as u32);
    let settings = calibrate::Settings {
        target: opts.target_recall,
        pinned_pool,
        workers: parallelism,
    };
    let interrupt = || {
        pg_sys::check_for_interrupts!();
    };
    let outcome = match drawn {
        Some(drawn) => {
            let queries: Vec<&[f32]> = drawn.vectors.iter().map(Vec::as_slice).collect();
            calibrate::calibrate_on(&built, vectors, &settings, &queries, &interrupt)
        }
        None => calibrate::calibrate(&built, vectors, &settings, &interrupt),
    }?;
    let seconds = started.elapsed().as_secs_f64();
    let (target, n_lists) = (opts.target_recall, km.centroids.len());
    let sample = match drawn {
        Some(drawn) => format!("{} queries of {}", outcome.samples, drawn.table),
        None => format!("{} sample queries", outcome.samples),
    };
    if outcome.reached {
        notice!(
            "pg_pinecone: calibrated for recall@10 {target}: probing {} of {n_lists} lists and rescoring \
             {} rows reached {:.3} on {sample} ({seconds:.2} s)",
            outcome.nprobe,
            outcome.pool,
            outcome.recall
        );
    } else {
        let hint = if pinned_pool.is_some() {
            "rescore_multiplier pins the pool: unset it to let the build raise the pool, or lower \
             target_recall"
        } else {
            "lower target_recall, or set pinecone.scan_fraction and pinecone.rescore_multiplier \
             by hand"
        };
        pgrx::pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "pg_pinecone: recall@10 {target} not reached on {sample}: the best pair, probing {} of \
                 {n_lists} lists and rescoring {} rows, reached {:.3} ({seconds:.2} s)",
                outcome.nprobe, outcome.pool, outcome.recall
            ),
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    }
    Some(outcome)
}

/// Every collected row's final-centroid assignment and RaBitQ code, in `collected`'s order.
struct Assigned {
    cluster: Vec<u32>,
    /// `code_bytes` per row: the code's words, little-endian (the on-disk form).
    codes: Vec<u8>,
    rnorm: Vec<f32>,
    dot: Vec<f32>,
    rc: Vec<f32>,
}

impl Assigned {
    fn with_capacity(rows: usize, code_bytes: usize) -> Assigned {
        Assigned {
            cluster: Vec::with_capacity(rows),
            codes: Vec::with_capacity(rows * code_bytes),
            rnorm: Vec::with_capacity(rows),
            dot: Vec::with_capacity(rows),
            rc: Vec::with_capacity(rows),
        }
    }

    fn append(&mut self, mut other: Assigned) {
        self.cluster.append(&mut other.cluster);
        self.codes.append(&mut other.codes);
        self.rnorm.append(&mut other.rnorm);
        self.dot.append(&mut other.dot);
        self.rc.append(&mut other.rc);
    }
}

/// One worker's share: `rows` assigned to their nearest centroid and encoded against it, with
/// one [`EncodeScratch`] and one [`Code`] for the whole chunk. A cosine index encodes the unit
/// vector (`x / |x|`); the assignment itself uses the stored vector, by [`Metric::partition`].
fn assign_chunk(rows: &[&[f32]], km: &KMeans, rotation: &Rotation, metric: Metric) -> Assigned {
    let mut out = Assigned::with_capacity(rows.len(), pages::code_bytes(rotation.dim()));
    let mut scratch = EncodeScratch::default();
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    let mut unit = Vec::new();
    for &row in rows {
        let cluster = km.assign(row, metric);
        let x: &[f32] = if metric == Metric::Cosine {
            normalise_into(row, &mut unit);
            &unit
        } else {
            row
        };
        rabitq::encode_into(rotation, x, &km.centroids[cluster], &mut scratch, &mut code);
        out.cluster.push(cluster as u32);
        for word in &code.bits {
            out.codes.extend_from_slice(&word.to_le_bytes());
        }
        out.rnorm.push(code.rnorm);
        out.dot.push(code.dot);
        out.rc.push(code.rc);
    }
    out
}

/// Assigns and encodes every collected row — the O(N * n_lists * dim)-ish pass that (at
/// production scale) dominates alongside k-means training itself, per the C7 build-time gate
/// this module exists to close. Embarrassingly parallel with NO reduction
/// and hence none of `kmeans::update_step`'s fixed-chunk-order machinery:
/// each row's result depends ONLY on that row's own vector plus `km`/
/// `rotation`, which are both already-finalized, read-only snapshots by
/// this point — so however rows are chunked or scheduled across threads,
/// row `i`'s computed value is identical to what a single-threaded pass
/// would have produced for it. Returned in the SAME order as `collected`
/// (`.chunks(..)` + a same-order append below) purely so the
/// caller's own list-population loop can zip the two positionally;
/// this function only computes each row's assignment; it never itself
/// influences which physical page offset a row lands on (that's the
/// caller's sequential pass over the rows, which is what actually
/// has to run in a fixed order for the on-disk bytes to be
/// parallelism-invariant — see the call site's own comment).
fn assign_rows_parallel(
    collected: &[&[f32]],
    km: &KMeans,
    rotation: &Rotation,
    metric: Metric,
    parallelism: usize,
) -> Assigned {
    if parallelism <= 1 || collected.is_empty() {
        return assign_chunk(collected, km, rotation, metric);
    }

    let workers = parallelism.min(collected.len()).max(1);
    let chunk_len = collected.len().div_ceil(workers).max(1);
    thread::scope(|scope| {
        let handles: Vec<_> = collected
            .chunks(chunk_len)
            .map(|chunk| scope.spawn(move || assign_chunk(chunk, km, rotation, metric)))
            .collect();
        // Ascending chunk order (`.chunks` + a same-order `.map` above) —
        // reproduces `collected`'s own row order exactly, regardless of
        // `parallelism`/thread scheduling.
        let mut all = Assigned::with_capacity(collected.len(), pages::code_bytes(rotation.dim()));
        for handle in handles {
            all.append(
                handle
                    .join()
                    .expect("pg_pinecone: build-assign worker thread panicked"),
            );
        }
        all
    })
}

/// What the page writer reads a list's records from.
struct ListSource<'a> {
    collected: &'a [CollectedRow],
    assigned: &'a Assigned,
    code_bytes: usize,
    has_filter: bool,
}

impl ListSource<'_> {
    fn record(&self, row: usize) -> ListRecord<'_> {
        let a = self.assigned;
        let r = &self.collected[row];
        ListRecord {
            code: Cow::Borrowed(&a.codes[row * self.code_bytes..(row + 1) * self.code_bytes]),
            rnorm: a.rnorm[row],
            dot: a.dot[row],
            rc: a.rc[row],
            tid: pgrx::itemptr::item_pointer_get_both(r.tid),
            fval: r.fval,
            fnull: r.fnull,
        }
    }
}

/// Writes the `d_pages`-page centroid directory (blocks
/// `dir_start..dir_start + d_pages`).
unsafe fn write_dir_pages(
    index: pg_sys::Relation,
    dim: usize,
    centroids: &[Vec<f32>],
    list_heads: &[u32],
    list_counts: &[usize],
    d_pages: usize,
    dir_start: u32,
) {
    let capacity = pages::dir_entries_per_page(dim);
    let n_lists = centroids.len();

    for page_idx in 0..d_pages {
        let start = page_idx * capacity;
        let end = (start + capacity).min(n_lists);
        let next = if page_idx + 1 < d_pages {
            dir_start + page_idx as u32 + 1
        } else {
            INVALID_BLOCK
        };

        let mut body =
            Vec::with_capacity(pages::DIR_HEADER_SIZE + (end - start) * pages::dir_entry_size(dim));
        body.extend_from_slice(&next.to_le_bytes());
        body.extend_from_slice(&((end - start) as u32).to_le_bytes());
        for i in start..end {
            for &f in &centroids[i] {
                body.extend_from_slice(&f.to_le_bytes());
            }
            body.extend_from_slice(&list_heads[i].to_le_bytes());
            body.extend_from_slice(&(list_counts[i] as u32).to_le_bytes());
        }

        unsafe {
            write_page(index, &body);
        }
    }
}

/// Writes one list's page chain (`rows` are its records' indexes into `source`, in build order;
/// columnar codes/scalars/tids — plus fvals/fnulls for a filtered index — per page; see
/// `pages.rs`'s documented layout).
unsafe fn write_list_pages(
    index: pg_sys::Relation,
    source: &ListSource<'_>,
    head_block: pg_sys::BlockNumber,
    rows: &[u32],
) {
    let capacity = pages::list_entries_per_page(source.code_bytes, source.has_filter);
    let n_pages = pages::list_page_count(rows.len(), source.code_bytes, source.has_filter);

    for page_idx in 0..n_pages {
        let start = page_idx * capacity;
        let end = (start + capacity).min(rows.len());
        // This list's own pages are allocated sequentially starting at
        // `head_block` (guaranteed by `ambuild_local`'s block-layout plan
        // and P_NEW's sequential allocation — see module docstring), so the
        // next page's block number is pure arithmetic, computed before
        // either page is actually written.
        let next = if page_idx + 1 < n_pages {
            head_block + page_idx as u32 + 1
        } else {
            INVALID_BLOCK
        };

        let mut body = ListBody::with_capacity(source.has_filter, source.code_bytes, end - start);
        for &row in &rows[start..end] {
            body.push(&source.record(row as usize));
        }
        unsafe {
            write_page(index, &body.finish(next));
        }
    }
}

/// Allocates a fresh page (`P_NEW`) and writes `body` starting at
/// `PageGetContents` — the same `ReadBufferExtended -> GenericXLogStart ->
/// RegisterBuffer -> PageInit -> memcpy -> Finish -> UnlockReleaseBuffer`
/// sequence `metapage::write` uses. Chained-page `next_block` fields are
/// baked directly into `body` from the up-front block plan (blocks are
/// handed out sequentially, so a page's true "next" block is known before
/// writing it) — no page is ever written twice.
unsafe fn write_page(index: pg_sys::Relation, body: &[u8]) {
    unsafe {
        let buffer = pg_sys::ReadBufferExtended(
            index,
            pg_sys::ForkNumber::MAIN_FORKNUM,
            P_NEW,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            std::ptr::null_mut(),
        );
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);

        let state = pg_sys::GenericXLogStart(index);
        let page = pg_sys::GenericXLogRegisterBuffer(
            state,
            buffer,
            pg_sys::GENERIC_XLOG_FULL_IMAGE as i32,
        );
        pg_sys::PageInit(page, pg_sys::BLCKSZ as usize, 0);

        let dest = pg_sys::PageGetContents(page).cast::<u8>();
        std::ptr::copy_nonoverlapping(body.as_ptr(), dest, body.len());
        let header = page as *mut pg_sys::PageHeaderData;
        (*header).pd_lower += body.len() as u16;

        pg_sys::GenericXLogFinish(state);
        pg_sys::UnlockReleaseBuffer(buffer);
    }
}

/// TEST-ONLY directory surgery (`#[cfg(feature = "pg_test")]` — never in a
/// release build): overwrites directory entry `entry_idx`'s centroid and
/// list head in place, then queues a relcache invalidation so no backend
/// serves a stale `rd_amcache` copy of the old entry. Exists to synthesize
/// the one directory state a black-box fixture can't deterministically
/// produce: an EMPTY list (`list_head == INVALID_BLOCK`) whose centroid is
/// STRICTLY nearest to a chosen query — k-means only leaves a centroid
/// memberless on degenerate/tie-heavy inputs, and ties rank the non-empty
/// twin first, which never exercises the empty-slot path. Setting `head =
/// INVALID_BLOCK` orphans the entry's former records (unreachable, not
/// corrupt) — callers must not assert on rows that lived in that list.
#[cfg(feature = "pg_test")]
pub(crate) unsafe fn test_overwrite_directory_entry(
    index: pg_sys::Relation,
    meta: &MetaPage,
    entry_idx: usize,
    centroid: &[f32],
    list_head: u32,
) {
    unsafe {
        assert!(!meta.is_flat, "directory surgery needs a clustered index");
        assert_eq!(centroid.len(), meta.dim as usize, "centroid dim mismatch");
        let dim = meta.dim as usize;
        let capacity = pages::dir_entries_per_page(dim);
        let block = meta.centroid_dir_start + (entry_idx / capacity) as u32;
        let offset = pages::DIR_HEADER_SIZE + (entry_idx % capacity) * pages::dir_entry_size(dim);

        let buffer = pg_sys::ReadBufferExtended(
            index,
            pg_sys::ForkNumber::MAIN_FORKNUM,
            block,
            pg_sys::ReadBufferMode::RBM_NORMAL,
            std::ptr::null_mut(),
        );
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as i32);
        let state = pg_sys::GenericXLogStart(index);
        let page = pg_sys::GenericXLogRegisterBuffer(state, buffer, 0);
        let contents = pg_sys::PageGetContents(page).cast::<u8>();
        for (i, &f) in centroid.iter().enumerate() {
            std::ptr::copy_nonoverlapping(
                f.to_le_bytes().as_ptr(),
                contents.add(offset + i * 4),
                4,
            );
        }
        std::ptr::copy_nonoverlapping(
            list_head.to_le_bytes().as_ptr(),
            contents.add(offset + dim * 4),
            4,
        );
        pg_sys::GenericXLogFinish(state);
        pg_sys::UnlockReleaseBuffer(buffer);

        pg_sys::CacheInvalidateRelcacheByRelid((*index).rd_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_is_half_of_memory_or_maintenance_work_mem_if_larger() {
        assert_eq!(budget_bytes(Some(128 << 30), 64 << 20), Some(64 << 30));
        assert_eq!(budget_bytes(Some(8 << 30), 16 << 30), Some(16 << 30));
        assert_eq!(budget_bytes(None, 16 << 30), None);
    }

    #[test]
    fn hold_reports_crossing_the_limit_once() {
        let mut b = MemoryBudget {
            limit: Some(100),
            held: 0,
            noticed: false,
        };
        assert!(!b.hold(60));
        assert!(!b.hold(40));
        assert!(b.hold(1));
        assert!(!b.hold(1_000));
        let mut unknown = MemoryBudget {
            limit: None,
            held: 0,
            noticed: false,
        };
        assert!(!unknown.hold(u64::MAX / 2));
    }

    #[test]
    fn reads_memtotal_and_the_cgroup_v2_limit() {
        let meminfo = "MemTotal:       131072000 kB\nMemFree:         1000 kB\n";
        assert_eq!(meminfo_total(meminfo), Some(131_072_000 * 1024));
        assert_eq!(meminfo_total("MemFree: 1 kB\n"), None);

        assert_eq!(
            cgroup_v2_path("0::/system.slice/postgresql.service\n"),
            Some("/system.slice/postgresql.service")
        );
        assert_eq!(cgroup_v2_path("12:memory:/docker/abc\n"), None);

        assert_eq!(cgroup_limit("2147483648\n"), Some(2_147_483_648));
        assert_eq!(
            cgroup_and_ancestors("/system.slice/postgresql.service").collect::<Vec<_>>(),
            ["/system.slice/postgresql.service", "/system.slice", ""]
        );
        assert_eq!(cgroup_and_ancestors("/").collect::<Vec<_>>(), [""]);
        assert_eq!(cgroup_limit("max\n"), None);
    }
}
