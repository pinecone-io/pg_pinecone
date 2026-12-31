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
use std::collections::HashSet;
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
    rng::{SplitMix64, domain},
    rotation::Rotation,
    rows::{CHUNK_ROWS, ChunkedRows, Rows},
    sample::{self, BottomK},
    scan::ASSUMED_TOP_K,
    spill::{self, Spill, TempFile},
    stats::{FilterCounts, FilterStats},
};

const P_NEW: pg_sys::BlockNumber = 0xFFFFFFFF;

const ASSIGN_BATCH_ROWS: usize = 65_536;

/// A build's phases, in the order a build can enter them: the `pg_stat_progress_create_index`
/// subphase is the position plus 2 (1 is core's "initializing").
const PHASES: [(&str, &std::ffi::CStr); 6] = [
    ("scan", c"scanning table"),
    ("sample", c"sampling table"),
    ("kmeans", c"training k-means"),
    ("assign", c"assigning and encoding rows"),
    ("calibrate", c"calibrating defaults"),
    ("write", c"writing index pages"),
];

fn subphase(name: &str) -> i64 {
    2 + PHASES
        .iter()
        .position(|&(n, _)| n == name)
        .expect("a build phase is in PHASES") as i64
}

/// `ambuildphasename`: the name `pg_stat_progress_create_index` shows for a subphase.
pub(crate) fn subphase_name(subphase: i64) -> Option<&'static std::ffi::CStr> {
    if subphase == pg_sys::PROGRESS_CREATEIDX_SUBPHASE_INITIALIZE as i64 {
        return Some(c"initializing");
    }
    subphase
        .checked_sub(2)
        .and_then(|i| usize::try_from(i).ok())
        .and_then(|i| PHASES.get(i))
        .map(|&(_, label)| label)
}

/// A remote build only scans the table: name that phase, not core's initializing.
pub(crate) fn report_remote_scan() {
    report_progress(pg_sys::PROGRESS_CREATEIDX_SUBPHASE, subphase("scan"));
}

fn report_progress(param: u32, value: i64) {
    unsafe { pg_sys::pgstat_progress_update_param(param as i32, value) };
    #[cfg(feature = "pg_test")]
    if param == pg_sys::PROGRESS_CREATEIDX_SUBPHASE {
        PROGRESS_SUBPHASES
            .lock()
            .expect("progress log lock poisoned")
            .push(value);
    }
}

#[cfg(feature = "pg_test")]
pub(crate) static PROGRESS_SUBPHASES: std::sync::Mutex<Vec<i64>> =
    std::sync::Mutex::new(Vec::new());

/// `total` can be an estimate (the bounded scan's), so it never reads below `done`.
fn report_tuples(done: usize, total: usize) {
    report_progress(
        pg_sys::PROGRESS_CREATEIDX_TUPLES_TOTAL,
        total.max(done) as i64,
    );
    report_progress(pg_sys::PROGRESS_CREATEIDX_TUPLES_DONE, done as i64);
}

/// The build's current phase, shown in `pg_stat_progress_create_index` while it runs, and each
/// finished phase's wall time and `RssAnon`, logged at `DEBUG1` when the build is done. `kmeans`
/// includes drawing the `calibration_queries` sample.
struct Phases {
    current: &'static str,
    last: std::time::Instant,
    done: Vec<(&'static str, f64, Option<u64>)>,
}

impl Phases {
    fn start(first: &'static str) -> Self {
        report_progress(pg_sys::PROGRESS_CREATEIDX_SUBPHASE, subphase(first));
        Self {
            current: first,
            last: std::time::Instant::now(),
            done: Vec::new(),
        }
    }

    fn close(&mut self) {
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        self.done.push((self.current, seconds, rss_anon_bytes()));
        self.last = now;
    }

    fn next(&mut self, name: &'static str) {
        self.close();
        self.current = name;
        report_progress(pg_sys::PROGRESS_CREATEIDX_SUBPHASE, subphase(name));
        report_tuples(0, 0);
    }

    fn finish(mut self) {
        self.close();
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
/// not raise the limit to all of it. Under a session cap (`maintenance_work_mem` set by the session)
/// the limit is that cap, and the notice says so.
struct MemoryBudget {
    limit: Option<u64>,
    capped: bool,
    held: u64,
    noticed: bool,
}

impl MemoryBudget {
    fn new() -> Self {
        let mwm = unsafe { pg_sys::maintenance_work_mem } as u64 * 1024;
        let cap = session_memory_cap();
        Self {
            limit: budget_bytes(usable_memory_bytes(), mwm, cap),
            capped: cap.is_some(),
            held: 0,
            noticed: false,
        }
    }

    fn unlimited() -> Self {
        Self {
            limit: None,
            capped: false,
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

fn budget_bytes(usable: Option<u64>, maintenance_work_mem: u64, cap: Option<u64>) -> Option<u64> {
    cap.or_else(|| usable.map(|bytes| (bytes / 2).max(maintenance_work_mem)))
}

/// `maintenance_work_mem` when the session set it (`SET`, `PGOPTIONS`, `ALTER ROLE` or `DATABASE`):
/// a cap on the build, as pgvector reads it, so concurrent builds can be fitted to the machine. A
/// server-wide value only raises the budget: hosts tune it in postgresql.conf for other work.
fn session_memory_cap() -> Option<u64> {
    let source = unsafe {
        let option = pg_sys::find_option(c"maintenance_work_mem".as_ptr(), false, true, 0);
        if option.is_null() {
            return None;
        }
        (*option).source
    };
    set_by_session(source).then(|| unsafe { pg_sys::maintenance_work_mem } as u64 * 1024)
}

fn set_by_session(source: pg_sys::GucSource::Type) -> bool {
    source >= pg_sys::GucSource::PGC_S_DATABASE && source != pg_sys::GucSource::PGC_S_TEST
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
#[derive(Clone, Copy)]
struct CollectedRow {
    tid: pg_sys::ItemPointerData,
    fval: i64,
    fnull: bool,
}

struct CollectState<'s, 'a> {
    rows: Vec<CollectedRow>,
    vectors: ChunkedRows,
    filter_kind: Option<FilterKind>,
    /// Reset after every row: the scan calls back in the build's context, so a detoasted
    /// copy would otherwise live until the statement ends.
    per_row: PgMemoryContexts,
    budget: MemoryBudget,
    /// Set on the bounded path: rows are encoded a batch at a time and dropped.
    stream: Option<&'s mut Stream<'a>>,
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
        if state.stream.is_none()
            && state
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
        if let Some(stream) = state.stream.as_deref_mut() {
            // Here, not after the scan: the row numbers below are u32.
            check_row_limit(stream.seen + 1);
            let row = stream.seen as u32;
            stream.seen += 1;
            if let Some(&query) = stream.query_at.get(&tid_key(*tid)) {
                stream.pass.leave_out(query, row);
            }
            if state.vectors.len() == stream.batch_rows {
                stream.flush(&state.vectors, &state.rows);
                state.vectors = ChunkedRows::new(state.vectors.dim());
                state.rows.clear();
            }
        }
    }
}

fn notice_over_budget(rows: usize, budget: &MemoryBudget) {
    let limit = budget.limit.unwrap_or(0) as f64;
    let (message, hint) = if budget.capped {
        (
            format!(
                "pg_pinecone: the build's vectors passed its memory budget of {:.0} MB at {rows} rows \
                 (this session's maintenance_work_mem)",
                limit / 1e6,
            ),
            "the row estimate was low, so the build runs in memory past the cap; ANALYZE the table \
             before building, or raise maintenance_work_mem",
        )
    } else {
        (
            format!(
                "pg_pinecone: the build's vectors passed its memory budget of {:.2} GB at {rows} rows \
                 (half the memory available to Postgres, or maintenance_work_mem if larger)",
                limit / 1e9,
            ),
            "a native build that runs out of memory is killed; build on a machine with more memory, \
             or use engine => 'remote' for a table this size",
        )
    };
    pgrx::pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
        message,
        pgrx::function_name!(),
    )
    .set_hint(hint)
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

    let (filter_kind, filter_heap_attnum) = match &filter {
        Some(f) => (f.kind, f.heap_attnum),
        None => (FilterKind::None, 0),
    };
    let shape = Shape {
        index,
        metric,
        heap_attnum,
        dim,
        opts,
        rotation_rounds,
        bq_bits,
        code_bits,
        filter_kind,
        filter_heap_attnum,
    };
    let budget = MemoryBudget::new();
    let estimated_bytes =
        unsafe { estimated_vector_bytes(heap, dim, crate::am::index_element_bytes(index)) };
    if (bounded_forced() || budget.limit.is_some_and(|limit| estimated_bytes > limit))
        && let Some(built) =
            unsafe { ambuild_bounded(heap, index_info, &shape, rebuild, budget.limit) }
    {
        return built;
    }

    let mut phases = Phases::start("scan");
    let mut state = CollectState {
        rows: Vec::new(),
        vectors: ChunkedRows::new(dim as usize),
        filter_kind: filter.as_ref().map(|f| f.kind),
        per_row: PgMemoryContexts::new("pg_pinecone build row"),
        budget,
        stream: None,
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

    let total = collected.len();
    check_row_limit(total);
    if total == 0 || total < opts.small_n_threshold as usize {
        phases.next("write");
        unsafe { write_flat(&shape, total, rebuild) };
        phases.finish();
        return (total as f64, total as f64);
    }
    phases.next("kmeans");

    let seed = build_seed(opts, index);
    let (drawn, queries_source) = draw_calibration_queries(heap, &shape, seed, total, rebuild);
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
    phases.next("assign");

    let rotation = Rotation::new(seed, dim as usize);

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
        report_tuples(assigned.cluster.len(), total);
    });
    let lists = lists_of(&assigned, km.centroids.len());
    phases.next("calibrate");

    let arrays = calibrate::RowArrays {
        lists: &lists,
        codes: &assigned.codes,
        rnorm: &assigned.rnorm,
        dot: &assigned.dot,
        rc: &assigned.rc,
    };
    let calibration = calibrate_defaults(
        opts,
        metric,
        seed,
        &km,
        &arrays,
        parallelism,
        drawn.as_ref(),
        |built, settings, interrupt| match &drawn {
            Some(drawn) => {
                let queries: Vec<&[f32]> = drawn.vectors.iter().map(Vec::as_slice).collect();
                calibrate::calibrate_on(built, &vectors, settings, &queries, interrupt)
            }
            None => calibrate::calibrate(built, &vectors, settings, interrupt),
        },
    );
    phases.next("write");

    let source = ListSource {
        lists: &lists,
        collected: &collected,
        assigned: &assigned,
        code_bytes: pages::code_bytes(dim as usize),
    };
    unsafe {
        write_clustered(
            &shape,
            seed,
            &km,
            &source,
            calibration.as_ref(),
            queries_source,
        )
    };
    phases.finish();

    (total as f64, total as f64)
}

/// What every page of the index describes, fixed before the scan.
struct Shape<'a> {
    index: pg_sys::Relation,
    metric: Metric,
    heap_attnum: i16,
    dim: u32,
    opts: &'a Options,
    rotation_rounds: u32,
    bq_bits: u32,
    code_bits: u32,
    filter_kind: FilterKind,
    filter_heap_attnum: i16,
}

fn check_row_limit(total: usize) {
    if u32::try_from(total).is_err() {
        crate::backend::limit(format!(
            "pg_pinecone: a native index holds at most {} rows, the table has {total}",
            u32::MAX
        ))
        .hint("partition the table, or use engine => 'remote'")
        .raise();
    }
}

fn build_seed(opts: &Options, index: pg_sys::Relation) -> u64 {
    if opts.seed == 0 {
        derive_seed(unsafe { (*index).rd_id })
    } else {
        opts.seed as u64
    }
}

/// Before k-means, so a table of queries that cannot be used fails a CREATE INDEX early.
fn draw_calibration_queries(
    heap: pg_sys::Relation,
    shape: &Shape,
    seed: u64,
    total: usize,
    rebuild: bool,
) -> (Option<Drawn>, QueriesSource) {
    let opts = shape.opts;
    if total < calibrate::MIN_ROWS {
        if opts.calibration_queries.is_some() && !rebuild {
            notice!(
                "pg_pinecone: calibration_queries is not used: calibrating needs at least {} rows, \
                 the table has {total}",
                calibrate::MIN_ROWS
            );
        }
        return (None, QueriesSource::Rows);
    }
    match queries::draw(
        opts.calibration_queries.as_deref(),
        heap,
        shape.heap_attnum,
        shape.dim,
        seed,
        calibrate::query_sample_size(total),
        rebuild,
    ) {
        Draw::Unset => (None, QueriesSource::Rows),
        Draw::Fallback => (None, QueriesSource::Fallback),
        Draw::Drawn(drawn) => (Some(drawn), QueriesSource::Table),
    }
}

fn lists_of(assigned: &Assigned, n_lists: usize) -> Vec<Vec<u32>> {
    let mut lists: Vec<Vec<u32>> = (0..n_lists).map(|_| Vec::new()).collect();
    for (row, &cluster) in assigned.cluster.iter().enumerate() {
        lists[cluster as usize].push(row as u32);
    }
    lists
}

unsafe fn write_flat(shape: &Shape, total: usize, rebuild: bool) {
    let opts = shape.opts;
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
            shape.index,
            &MetaPage {
                mode: Mode::Local,
                metric: shape.metric,
                is_flat: true,
                heap_attnum: shape.heap_attnum,
                dim: shape.dim,
                n_lists: 0,
                format: build_format().format,
                layout: build_format().layout,
                rotation_rounds: shape.rotation_rounds,
                bq_bits: shape.bq_bits,
                code_bits: shape.code_bits,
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
                filter_kind: shape.filter_kind,
                filter_heap_attnum: shape.filter_heap_attnum,
                stats_start: INVALID_BLOCK,
                inserted_since_build: 0,
            },
        );
    }
}

unsafe fn write_clustered(
    shape: &Shape,
    seed: u64,
    km: &KMeans,
    source: &dyn Records,
    calibration: Option<&calibrate::Outcome>,
    queries_source: QueriesSource,
) {
    let (index, dim, opts) = (shape.index, shape.dim, shape.opts);
    let n_lists = km.centroids.len();
    let code_bytes = pages::code_bytes(dim as usize);
    let has_filter = shape.filter_kind != FilterKind::None;
    let list_counts: Vec<usize> = (0..n_lists).map(|l| source.list_len(l)).collect();
    let total = source.total();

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

    let (calib_nprobe, calib_pool, calib_samples, calib_reached, calib_recall, calib_queries) =
        match calibration {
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

    unsafe {
        metapage::write(
            index,
            &MetaPage {
                mode: Mode::Local,
                metric: shape.metric,
                is_flat: false,
                heap_attnum: shape.heap_attnum,
                dim,
                n_lists: n_lists as u32,
                format: build_format().format,
                layout: build_format().layout,
                rotation_rounds: shape.rotation_rounds,
                bq_bits: shape.bq_bits,
                code_bits: shape.code_bits,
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
                filter_kind: shape.filter_kind,
                filter_heap_attnum: shape.filter_heap_attnum,
                stats_start: if has_filter { 1 } else { INVALID_BLOCK },
                inserted_since_build: 0,
            },
        );

        if has_filter {
            let mut counts = FilterCounts::default();
            source.filter_values(&mut |value, is_null| counts.add(value, is_null));
            write_page(index, &FilterStats::from_counts(counts).page_body());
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

        let mut written = 0;
        for (i, &count) in list_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            write_list_pages(index, code_bytes, has_filter, list_heads[i], source, i);
            written += count;
            report_tuples(written, total);
        }
    }
}

/// The planner's row estimate times `4 x dim`, capped by the heap and TOAST bytes the vectors live in:
/// on a table never analyzed (`reltuples = -1`) the planner takes a vector to be 32 bytes wide, so an
/// inline vector's rows come out many times too many (20k x 384-d: 480k). A `halfvec` heap holds 2
/// bytes an element against the build's 4, so its cap doubles.
pub(crate) unsafe fn estimated_vector_bytes(
    heap: pg_sys::Relation,
    dim: u32,
    element_bytes: u32,
) -> u64 {
    let (mut pages, mut tuples, mut allvisfrac) = (0, 0.0, 0.0);
    unsafe {
        pg_sys::estimate_rel_size(
            heap,
            std::ptr::null_mut(),
            &mut pages,
            &mut tuples,
            &mut allvisfrac,
        )
    };
    let planner = tuples.max(0.0) as u64 * dim as u64 * 4;
    planner.min(unsafe { heap_and_toast_bytes(heap) } * 4 / element_bytes as u64)
}

unsafe fn heap_and_toast_bytes(heap: pg_sys::Relation) -> u64 {
    let blocks = |rel: pg_sys::Relation| unsafe {
        pg_sys::RelationGetNumberOfBlocksInFork(rel, pg_sys::ForkNumber::MAIN_FORKNUM) as u64
    };
    let mut total = blocks(heap);
    let toast = unsafe { (*(*heap).rd_rel).reltoastrelid };
    if toast != pg_sys::InvalidOid {
        unsafe {
            let rel = pg_sys::relation_open(toast, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
            total += blocks(rel);
            pg_sys::relation_close(rel, pg_sys::AccessShareLock as pg_sys::LOCKMODE);
        }
    }
    total * pg_sys::BLCKSZ as u64
}

/// Rows of a table of `nblocks`, from the rows seen in `blocks_read` sampled blocks, as `ANALYZE`
/// scales its sample.
fn scaled_rows(rows_seen: usize, blocks_read: usize, nblocks: u32) -> usize {
    if blocks_read == 0 {
        return 0;
    }
    (rows_seen as f64 / blocks_read as f64 * nblocks as f64).round() as usize
}

/// The format a build writes: the current one, or format 3 in a test of the indexes 0.15 built.
fn build_format() -> metapage::Stored {
    #[cfg(feature = "pg_test")]
    if FORCE_FORMAT_3.load(std::sync::atomic::Ordering::Relaxed) {
        return metapage::PACKED_FORMAT;
    }
    metapage::Stored::CURRENT
}

#[cfg(feature = "pg_test")]
pub(crate) static FORCE_FORMAT_3: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "pg_test")]
pub(crate) static FORCE_BOUNDED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "pg_test")]
pub(crate) static FORCE_BATCH_ROWS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn batch_rows(budget: Option<u64>, dim: usize) -> usize {
    #[cfg(feature = "pg_test")]
    {
        let forced = FORCE_BATCH_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        if forced > 0 {
            return forced;
        }
    }
    stream_batch_rows(budget, dim)
}

fn bounded_forced() -> bool {
    #[cfg(feature = "pg_test")]
    {
        FORCE_BOUNDED.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "pg_test"))]
    {
        false
    }
}

fn tid_key(tid: pg_sys::ItemPointerData) -> u64 {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
    ((block as u64) << 16) | offset as u64
}

/// The bounded path's scan state: each full batch is encoded and offered to the calibration
/// queries, then dropped.
struct Stream<'a> {
    km: &'a KMeans,
    rotation: &'a Rotation,
    metric: Metric,
    parallelism: usize,
    held: Held,
    /// Rows the scan has passed to the callback: the next row's number.
    seen: usize,
    pass: calibrate::ExactPass<'a>,
    query_at: std::collections::HashMap<u64, usize>,
    /// The sample's row count, the progress view's total while the scan runs.
    expected_rows: usize,
    /// Rows buffered before a batch is encoded: [`stream_batch_rows`].
    batch_rows: usize,
}

impl Stream<'_> {
    /// Encodes `batch` and holds each row's record; `collected` holds the batch's rows.
    fn flush(&mut self, batch: &ChunkedRows, collected: &[CollectedRow]) {
        let mut at = 0;
        batch.for_each_batch(self.batch_rows, &mut |rows| {
            let a =
                assign_rows_parallel(rows, self.km, self.rotation, self.metric, self.parallelism);
            self.held.add(a, &collected[at..at + rows.len()]);
            at += rows.len();
            self.pass.feed(rows);
        });
        report_tuples(self.held.rows(), self.expected_rows);
        pgrx::check_for_interrupts();
    }
}

/// The bounded scan's per-row records: the first rows in memory while they fit `allowance`, every
/// row after them in a temp file. Rows already held stay held: moving them would write them in one
/// burst, and on a small container that burst's dirty page cache can't be reclaimed before the OOM
/// killer acts. Every held row precedes every spilled one, so a list read as its held rows, then its
/// spilled ones, is in scan order.
struct Held {
    assigned: Assigned,
    collected: Vec<CollectedRow>,
    spill: Option<Spill<TempFile>>,
    n_lists: usize,
    code_bytes: usize,
    /// Rows the vectors were reserved for; a batch that would pass it spills instead, so they never
    /// reallocate (growth would hold up to twice the rows, and both buffers while it copies). `None`
    /// where the memory limit is unknown: no cap.
    capacity: Option<usize>,
}

impl Held {
    /// Spills from the first row when the sample's row count says the rows will pass `allowance`.
    fn new(n_lists: usize, code_bytes: usize, allowance: Option<u64>, rows: usize) -> Held {
        let mut held = Held {
            assigned: Assigned::with_capacity(0, code_bytes),
            collected: Vec::new(),
            spill: None,
            n_lists,
            code_bytes,
            capacity: None,
        };
        if allowance.is_some_and(|limit| rows as u64 * held_row_bytes(code_bytes) > limit) {
            notice!(
                "pg_pinecone: the build's rows (about {:.2} GB) exceed its memory allowance, so it \
                 holds them in a temp file of about {:.2} GB",
                rows as f64 * held_row_bytes(code_bytes) as f64 / 1e9,
                rows as f64 * spill::record_bytes(code_bytes) as f64 / 1e9
            );
            // Every row spills, so nothing is reserved.
            held.spill = Some(Spill::new(TempFile::new(), n_lists, code_bytes));
        } else if let Some(fits) = held_capacity(allowance, code_bytes) {
            // Untouched reserved pages cost nothing under a cgroup limit or heuristic overcommit, so
            // try the whole allowance. Strict overcommit charges them in full: reserve the estimate.
            let fallback = fits.min(
                rows.saturating_add(rows / 4)
                    .saturating_add(ASSIGN_BATCH_ROWS),
            );
            let first = first_reservation(strict_overcommit(), fits, fallback);
            if !held.try_reserve(first) {
                held.try_reserve(fallback);
            }
            held.capacity = Some(held.reserved());
        }
        held
    }

    fn rows(&self) -> usize {
        self.collected.len() + self.spill.as_ref().map_or(0, Spill::rows)
    }

    /// Reserves room for `rows` held rows in every vector; false if any reservation is refused.
    fn try_reserve(&mut self, rows: usize) -> bool {
        let a = &mut self.assigned;
        a.cluster.try_reserve_exact(rows).is_ok()
            && rows
                .checked_mul(self.code_bytes)
                .is_some_and(|bytes| a.codes.try_reserve_exact(bytes).is_ok())
            && a.rnorm.try_reserve_exact(rows).is_ok()
            && a.dot.try_reserve_exact(rows).is_ok()
            && a.rc.try_reserve_exact(rows).is_ok()
            && self.collected.try_reserve_exact(rows).is_ok()
    }

    /// Rows every vector has room for without reallocating.
    fn reserved(&self) -> usize {
        let a = &self.assigned;
        [
            a.cluster.capacity(),
            a.codes.capacity() / self.code_bytes.max(1),
            a.rnorm.capacity(),
            a.dot.capacity(),
            a.rc.capacity(),
            self.collected.capacity(),
        ]
        .into_iter()
        .min()
        .unwrap_or(0)
    }

    fn add(&mut self, a: Assigned, collected_rows: &[CollectedRow]) {
        if let Some(spill) = &mut self.spill {
            let first = (self.collected.len() + spill.rows()) as u32;
            spill_rows(spill, first, &a, collected_rows, self.code_bytes);
            return;
        }
        let held = self.collected.len();
        if let Some(cap) = self
            .capacity
            .filter(|&cap| held + collected_rows.len() > cap)
        {
            notice!(
                "pg_pinecone: the build's rows would pass the {cap} it reserved memory for, so it \
                 holds {held} and writes the rest to a temp file"
            );
            let mut spill = Spill::new(TempFile::new(), self.n_lists, self.code_bytes);
            spill_rows(&mut spill, held as u32, &a, collected_rows, self.code_bytes);
            self.spill = Some(spill);
            return;
        }
        self.assigned.append(a);
        self.collected.extend_from_slice(collected_rows);
    }
}

/// [`Held`] read list by list: its held rows through `lists`, then its spilled ones.
struct HeldLists<'a> {
    held: &'a Held,
    lists: Vec<Vec<u32>>,
}

impl HeldLists<'_> {
    fn memory(&self) -> ListSource<'_> {
        ListSource {
            lists: &self.lists,
            collected: &self.held.collected,
            assigned: &self.held.assigned,
            code_bytes: self.held.code_bytes,
        }
    }

    fn arrays(&self) -> calibrate::RowArrays<'_> {
        let a = &self.held.assigned;
        calibrate::RowArrays {
            lists: &self.lists,
            codes: &a.codes,
            rnorm: &a.rnorm,
            dot: &a.dot,
            rc: &a.rc,
        }
    }
}

impl calibrate::Lists for HeldLists<'_> {
    fn count(&self) -> usize {
        self.lists.len()
    }

    fn len(&self, list: usize) -> usize {
        self.lists[list].len()
            + self
                .held
                .spill
                .as_ref()
                .map_or(0, |s| calibrate::Lists::len(s, list))
    }

    fn load(&self, list: usize, from: usize, max: usize, out: &mut calibrate::ListData) {
        let held = self.lists[list].len();
        let before = out.rows.len();
        self.arrays().load(list, from, max, out);
        let taken = out.rows.len() - before;
        if let Some(spill) = &self.held.spill
            && taken < max
        {
            spill.load(list, from.saturating_sub(held), max - taken, out);
        }
    }
}

impl Records for HeldLists<'_> {
    fn list_len(&self, list: usize) -> usize {
        calibrate::Lists::len(self, list)
    }

    fn total(&self) -> usize {
        self.held.rows()
    }

    fn each_record(&self, list: usize, each: &mut dyn FnMut(&ListRecord<'_>)) {
        self.memory().each_record(list, each);
        if let Some(spill) = &self.held.spill {
            spill.each_record(list, 0, usize::MAX, &mut |s| each(&s.record));
        }
    }

    fn filter_values(&self, each: &mut dyn FnMut(i64, bool)) {
        self.memory().filter_values(each);
        if let Some(spill) = &self.held.spill {
            for list in 0..self.lists.len() {
                spill.each_record(list, 0, usize::MAX, &mut |s| {
                    each(s.record.fval, s.record.fnull)
                });
            }
        }
    }
}

/// Rows to try reserving first: the estimate under strict overcommit, else the whole allowance.
fn first_reservation(strict: bool, fits: usize, fallback: usize) -> usize {
    if strict { fallback } else { fits }
}

/// Linux `vm.overcommit_memory = 2`; any read failure, or another OS, is not strict.
fn strict_overcommit() -> bool {
    std::fs::read_to_string("/proc/sys/vm/overcommit_memory").is_ok_and(|v| v.trim() == "2")
}

/// Rows `allowance` covers, what [`Held`] reserves; `None` when the limit is unknown.
fn held_capacity(allowance: Option<u64>, code_bytes: usize) -> Option<usize> {
    allowance.map(|limit| usize::try_from(limit / held_row_bytes(code_bytes)).unwrap_or(usize::MAX))
}

/// A held row's bytes in memory: its code and four scalars, and its `CollectedRow`.
fn held_row_bytes(code_bytes: usize) -> u64 {
    (code_bytes + 16 + std::mem::size_of::<CollectedRow>()) as u64
}

fn spill_rows(
    spill: &mut Spill<TempFile>,
    first: u32,
    a: &Assigned,
    collected: &[CollectedRow],
    code_bytes: usize,
) {
    for (i, (&cluster, r)) in a.cluster.iter().zip(collected).enumerate() {
        spill.push(
            cluster as usize,
            first + i as u32,
            &ListRecord {
                code: Cow::Borrowed(&a.codes[i * code_bytes..(i + 1) * code_bytes]),
                rnorm: a.rnorm[i],
                dot: a.dot[i],
                rc: a.rc[i],
                tid: pgrx::itemptr::item_pointer_get_both(r.tid),
                fval: r.fval,
                fnull: r.fnull,
            },
        );
    }
}

/// What the build may hold per row before it spills: the memory limit less shared buffers, `working`
/// (the scan batch, and a centroid and the spill's block per list) and a margin for the backend and
/// the samples' leftovers, and at most a session cap less `working`. `None` (never spill) where
/// neither is known.
fn row_allowance(
    usable: Option<u64>,
    shared_buffers: u64,
    working: u64,
    cap: Option<u64>,
) -> Option<u64> {
    let machine = usable.map(|u| {
        u.saturating_sub(shared_buffers)
            .saturating_sub(working)
            .saturating_sub(ROW_ALLOWANCE_MARGIN)
    });
    let capped = cap.map(|c| c.saturating_sub(working));
    machine.into_iter().chain(capped).min()
}

/// Backend, page cache the scan needs, kernel and allocator slack. On a 0.5 GB container with 128 MB
/// of shared buffers a build holding its rows was OOM-killed at 1.25M x 1024-d rows (backend 255 MB);
/// this margin spills it at ~1.0M.
const ROW_ALLOWANCE_MARGIN: u64 = 168 << 20;

#[cfg(feature = "pg_test")]
pub(crate) static FORCE_ALLOWANCE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

#[cfg(feature = "pg_test")]
pub(crate) static FORCE_ROWS_ESTIMATE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

fn rows_estimate(rows: usize) -> usize {
    #[cfg(feature = "pg_test")]
    {
        let forced = FORCE_ROWS_ESTIMATE.load(std::sync::atomic::Ordering::Relaxed);
        if forced != usize::MAX {
            return forced;
        }
    }
    rows
}

fn allowance_for(dim: usize, batch_rows: usize, n_lists: usize) -> Option<u64> {
    #[cfg(feature = "pg_test")]
    {
        let forced = FORCE_ALLOWANCE.load(std::sync::atomic::Ordering::Relaxed);
        if forced != u64::MAX {
            return Some(forced);
        }
    }
    let shared_buffers = unsafe { pg_sys::NBuffers } as u64 * pg_sys::BLCKSZ as u64;
    row_allowance(
        usable_memory_bytes(),
        shared_buffers,
        (batch_rows * dim * 4 + n_lists * (spill::BLOCK + dim * 4)) as u64,
        session_memory_cap(),
    )
}

struct SampleState {
    tids: Vec<u64>,
    vectors: ChunkedRows,
    per_row: PgMemoryContexts,
    seed: u64,
    domain: u64,
    block: BottomK<Vec<f32>>,
    rows_seen: usize,
    blocks_read: usize,
    nblocks: u32,
}

impl SampleState {
    fn end_block(&mut self, keep: usize) {
        let block = std::mem::replace(&mut self.block, BottomK::new(keep));
        for (tid, vector) in block.into_sorted() {
            self.tids.push(tid);
            self.vectors.push(&vector);
        }
        self.blocks_read += 1;
    }

    /// Rows of the table, scaled from the sample as `ANALYZE` does.
    fn rows(&self) -> usize {
        scaled_rows(self.rows_seen, self.blocks_read, self.nblocks)
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn sample_callback(
    _index: pg_sys::Relation,
    tid: pg_sys::ItemPointer,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    _tuple_is_alive: bool,
    state: *mut c_void,
) {
    unsafe {
        if *isnull {
            return;
        }
        let state = &mut *(state as *mut SampleState);
        state.rows_seen += 1;
        let tid_key = tid_key(*tid);
        let key = sample::key(state.seed, state.domain, tid_key);
        let per_row = &mut state.per_row;
        state.block.offer(key, tid_key, || {
            let vector = per_row.switch_to(|_| crate::am::parse_vector(*values));
            per_row.reset();
            reject_non_finite(&vector, *tid);
            vector
        });
    }
}

/// About `rows` rows chosen as `ANALYZE` and pgvector's IVFFlat build choose them: Postgres's block
/// sampler picks up to `rows` blocks and each keeps the rows with the smallest keys of `domain`, one a
/// block once the table has `rows` blocks. Whole blocks would be far less varied than their size
/// suggests on rows stored in a correlated order (wiki_dpr: consecutive passages of one article).
/// Only the chosen blocks are read, with the build scan's own visibility rules, and only a row that
/// enters its block's sample is detoasted.
unsafe fn sample_blocks(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    dim: usize,
    seed: u64,
    domain: u64,
    rows: usize,
) -> SampleState {
    let nblocks =
        unsafe { pg_sys::RelationGetNumberOfBlocksInFork(heap, pg_sys::ForkNumber::MAIN_FORKNUM) };
    let want = (rows.max(1) as u64).min(nblocks as u64) as u32;
    let keep = rows.div_ceil(want.max(1) as usize).max(1);
    let mut state = SampleState {
        tids: Vec::new(),
        vectors: ChunkedRows::new(dim),
        per_row: PgMemoryContexts::new("pg_pinecone build sample row"),
        seed,
        domain,
        block: BottomK::new(keep),
        rows_seen: 0,
        blocks_read: 0,
        nblocks,
    };
    if nblocks == 0 {
        return state;
    }
    let mut sampler: pg_sys::BlockSamplerData = unsafe { std::mem::zeroed() };
    unsafe {
        pg_sys::BlockSampler_Init(&mut sampler, nblocks, want as i32, (seed ^ domain) as u32);
        while pg_sys::BlockSampler_HasMore(&mut sampler) {
            let block = pg_sys::BlockSampler_Next(&mut sampler);
            pg_sys::table_index_build_range_scan(
                heap,
                index,
                index_info,
                false,
                false,
                false,
                block,
                1,
                Some(sample_callback),
                &mut state as *mut SampleState as *mut c_void,
                std::ptr::null_mut(),
            );
            state.end_block(keep);
            pgrx::check_for_interrupts();
        }
    }
    state
}

/// The positions in `tids` of the `k` rows with the smallest keys in `domain`, by ascending key.
fn bottom_k(tids: &[u64], seed: u64, domain: u64, k: usize) -> Vec<usize> {
    let mut chosen = BottomK::new(k);
    for (at, &tid) in tids.iter().enumerate() {
        chosen.offer(sample::key(seed, domain, tid), tid, || at);
    }
    chosen.into_sorted().into_iter().map(|(_, at)| at).collect()
}

/// Rows k-means trains on in a bounded build: up to `kmeans::MAX_SAMPLE_SIZE`, their vectors at most
/// half the budget, and never fewer than `MIN_BOUNDED_SAMPLE`.
fn kmeans_sample_rows(budget: Option<u64>, dim: usize) -> usize {
    budget.map_or(kmeans::MAX_SAMPLE_SIZE, |b| {
        ((b / 2 / (dim as u64 * 4)) as usize).clamp(MIN_BOUNDED_SAMPLE, kmeans::MAX_SAMPLE_SIZE)
    })
}

const MIN_BOUNDED_SAMPLE: usize = 10_000;

/// Rows the bounded scan buffers before it encodes them: their vectors at most a sixteenth of the
/// budget, which the per-row state needs (a fixed 65,536 rows was 268 MB at 1024-d, past a 500 MB
/// container's whole budget), at least `MIN_STREAM_BATCH` so the encoding threads still get work.
/// Whole chunks, as `ChunkedRows` allocates.
fn stream_batch_rows(budget: Option<u64>, dim: usize) -> usize {
    budget.map_or(ASSIGN_BATCH_ROWS, |b| {
        let rows = (b / 16 / (dim as u64 * 4)) as usize;
        (rows / CHUNK_ROWS * CHUNK_ROWS).clamp(MIN_STREAM_BATCH, ASSIGN_BATCH_ROWS)
    })
}

const MIN_STREAM_BATCH: usize = CHUNK_ROWS;

/// The build for a table whose vectors exceed the memory budget: k-means trains on a block sample,
/// and one scan encodes every row and finds the calibration queries' exact neighbours, keeping
/// only the codes. The samples differ from an in-memory build's, so its pages do too. `None` when the
/// sample holds no rows (its blocks all dead or empty): the build then runs in memory, as clustering on
/// nothing would leave every row in a flat index.
unsafe fn ambuild_bounded(
    heap: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    shape: &Shape,
    rebuild: bool,
    budget: Option<u64>,
) -> Option<(f64, f64)> {
    let (opts, metric, dim) = (shape.opts, shape.metric, shape.dim as usize);
    let mut phases = Phases::start("sample");
    let seed = build_seed(opts, shape.index);
    let sampled = unsafe {
        sample_blocks(
            heap,
            shape.index,
            index_info,
            dim,
            seed,
            domain::SAMPLE_KMEANS,
            kmeans_sample_rows(budget, dim),
        )
    };
    // The sample counts the table better than the planner can before ANALYZE: if the vectors fit after
    // all, the build runs in memory.
    let rows = sampled.rows();
    let vector_bytes = rows as u64 * dim as u64 * 4;
    if sampled.tids.is_empty() || (!bounded_forced() && budget.is_some_and(|b| vector_bytes <= b)) {
        return None;
    }
    notice!(
        "pg_pinecone: the table's vectors (about {:.1} GB) exceed the build's memory budget, so it \
         trains on a sample and encodes the rows in one pass",
        vector_bytes as f64 / 1e9
    );
    // Drawn whatever the sample estimates: the scan's count decides flat or clustered, and a flat
    // index says the table went unused.
    let (drawn, queries_source) = draw_calibration_queries(heap, shape, seed, rows, rebuild);
    // The calibration queries come from blocks k-means did not read where it can: drawn from the k-means
    // sample, they and their block neighbours are training rows, the centroids fit them, and calibration
    // then picks far fewer lists than unseen queries need (wiki_dpr 10M: 8 against 68, recall 0.888).
    let query_rows = calibrate::sample_size(rows);
    let for_queries = match &drawn {
        Some(_) => None,
        None => Some(unsafe {
            sample_blocks(
                heap,
                shape.index,
                index_info,
                dim,
                seed,
                domain::SAMPLE_CALIBRATION,
                4 * query_rows,
            )
        }),
    };
    phases.next("kmeans");

    let parallelism = crate::local::options::build_parallelism();
    let n_lists_requested = if opts.n_lists == 0 {
        kmeans::default_n_lists(rows.max(1))
    } else {
        opts.n_lists
    };
    // By key, not block order: the first rows seed the centroids.
    let train_at = bottom_k(
        &sampled.tids,
        seed,
        domain::SAMPLE_KMEANS,
        kmeans_sample_rows(budget, dim),
    );
    let training: Option<(HashSet<u64>, HashSet<u64>)> = drawn.is_none().then(|| {
        (
            train_at.iter().map(|&at| sampled.tids[at]).collect(),
            train_at.iter().map(|&at| sampled.tids[at] >> 16).collect(),
        )
    });
    let train_on: Vec<&[f32]> = train_at
        .into_iter()
        .map(|at| sampled.vectors.row(at))
        .collect();
    let km = KMeans::train_sample(
        &train_on,
        dim,
        n_lists_requested,
        metric,
        SplitMix64::for_domain(seed, domain::KMEANS),
        parallelism,
    );
    drop(train_on);

    drop(sampled);
    let (query_vectors, query_tids): (Vec<Vec<f32>>, Vec<Option<u64>>) =
        match (&drawn, &for_queries) {
            (Some(drawn), _) => (drawn.vectors.clone(), vec![None; drawn.vectors.len()]),
            (None, Some(sample)) => {
                // Rows of blocks k-means read rank after every other, and its training rows last: on a
                // small table the k-means sample reads every block.
                let (trained_rows, trained_blocks) = training.as_ref().expect("no drawn queries");
                let mut chosen = BottomK::new(query_rows);
                for (at, &tid) in sample.tids.iter().enumerate() {
                    let tier = if trained_rows.contains(&tid) {
                        2
                    } else {
                        u64::from(trained_blocks.contains(&(tid >> 16)))
                    };
                    let key =
                        (sample::key(seed, domain::SAMPLE_CALIBRATION, tid) >> 2) | (tier << 62);
                    chosen.offer(key, tid, || at);
                }
                chosen
                    .into_sorted()
                    .into_iter()
                    .map(|(_, at)| (sample.vectors.row(at).to_vec(), Some(sample.tids[at])))
                    .unzip()
            }
            (None, None) => (Vec::new(), Vec::new()),
        };
    drop(for_queries);
    release_freed_memory();
    phases.next("scan");

    let rotation = Rotation::new(seed, dim);
    let queries: Vec<calibrate::Query> = query_vectors
        .iter()
        .map(|vector| calibrate::Query {
            vector,
            leave_out: None,
        })
        .collect();
    let query_at = query_tids
        .iter()
        .enumerate()
        .filter_map(|(at, tid)| tid.map(|tid| (tid, at)))
        .collect();

    let mut stream = Stream {
        km: &km,
        rotation: &rotation,
        metric,
        parallelism,
        held: Held::new(
            km.centroids.len(),
            pages::code_bytes(dim),
            allowance_for(dim, batch_rows(budget, dim), km.centroids.len()),
            rows_estimate(rows),
        ),
        seen: 0,
        pass: calibrate::ExactPass::new(metric, queries, parallelism),
        query_at,
        expected_rows: rows,
        batch_rows: batch_rows(budget, dim),
    };
    {
        let mut state = CollectState {
            rows: Vec::new(),
            vectors: ChunkedRows::new(dim),
            filter_kind: (shape.filter_kind != FilterKind::None).then_some(shape.filter_kind),
            per_row: PgMemoryContexts::new("pg_pinecone build row"),
            budget: MemoryBudget::unlimited(),
            stream: None,
        };
        state.stream = Some(&mut stream);
        unsafe {
            pg_sys::table_index_build_scan(
                heap,
                shape.index,
                index_info,
                true,
                true,
                Some(collect_build_callback),
                &mut state as *mut CollectState as *mut c_void,
                std::ptr::null_mut(),
            );
        }
        if let Some(stream) = state.stream.take() {
            stream.flush(&state.vectors, &state.rows);
        }
    };
    let Stream { held, pass, .. } = stream;
    let total = held.rows();
    if total == 0 || total < opts.small_n_threshold as usize {
        phases.next("write");
        unsafe { write_flat(shape, total, rebuild) };
        phases.finish();
        return Some((total as f64, total as f64));
    }
    phases.next("calibrate");

    let (queries, truth) = pass.finish();
    let calibrate_with = |lists: &dyn calibrate::Lists| {
        calibrate_defaults(
            opts,
            metric,
            seed,
            &km,
            lists,
            parallelism,
            drawn.as_ref(),
            |built, settings, interrupt| {
                if total < calibrate::MIN_ROWS {
                    return None;
                }
                calibrate::calibrate_with(built, settings, &queries, truth, interrupt)
            },
        )
    };
    let source = HeldLists {
        lists: lists_of(&held.assigned, km.centroids.len()),
        held: &held,
    };
    let calibration = calibrate_with(&source);
    phases.next("write");
    unsafe {
        write_clustered(
            shape,
            seed,
            &km,
            &source,
            calibration.as_ref(),
            queries_source,
        )
    };
    phases.finish();

    Some((total as f64, total as f64))
}

/// Returns the samples' freed pages to the OS: glibc keeps freed heap memory, and the scan's per-row
/// state lands in fresh allocations, so the samples would otherwise stay resident through the scan
/// (1.5M x 1024-d under 1 GB: ~175 MB).
fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        malloc_trim(0);
    }
}

/// The sample the defaults are calibrated on (the `drawn` queries, else table rows), and what it
/// found: `None` when the table is too small to calibrate (`calibrate::MIN_ROWS`). Says what it chose
/// in a NOTICE.
#[allow(clippy::too_many_arguments)] // one arg per build-resolved input
fn calibrate_defaults(
    opts: &Options,
    metric: Metric,
    seed: u64,
    km: &KMeans,
    lists: &dyn calibrate::Lists,
    parallelism: usize,
    drawn: Option<&Drawn>,
    run: impl FnOnce(&calibrate::Built, &calibrate::Settings, &dyn Fn()) -> Option<calibrate::Outcome>,
) -> Option<calibrate::Outcome> {
    let started = std::time::Instant::now();
    let built = calibrate::Built {
        metric,
        seed,
        kernel: super::scan::kernel_for_scan(),
        centroids: &km.centroids,
        lists,
    };
    let pinned_pool =
        (opts.rescore_multiplier > 0).then(|| opts.rescore_multiplier * ASSUMED_TOP_K as u32);
    let settings = calibrate::Settings {
        target: opts.target_recall,
        pinned_pool,
        workers: parallelism,
    };
    let interrupt = || {
        pgrx::check_for_interrupts();
    };
    let outcome = run(&built, &settings, &interrupt)?;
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

/// What the page writer reads, list by list, a record at a time.
trait Records {
    fn list_len(&self, list: usize) -> usize;
    fn total(&self) -> usize;
    /// `list`'s records in build order.
    fn each_record(&self, list: usize, each: &mut dyn FnMut(&ListRecord<'_>));
    fn filter_values(&self, each: &mut dyn FnMut(i64, bool));
}

/// The in-memory build's rows, by their row-id lists.
struct ListSource<'a> {
    lists: &'a [Vec<u32>],
    collected: &'a [CollectedRow],
    assigned: &'a Assigned,
    code_bytes: usize,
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

impl Records for ListSource<'_> {
    fn list_len(&self, list: usize) -> usize {
        self.lists[list].len()
    }

    fn total(&self) -> usize {
        self.collected.len()
    }

    fn each_record(&self, list: usize, each: &mut dyn FnMut(&ListRecord<'_>)) {
        for &row in &self.lists[list] {
            each(&self.record(row as usize));
        }
    }

    fn filter_values(&self, each: &mut dyn FnMut(i64, bool)) {
        for r in self.collected {
            each(r.fval, r.fnull);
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

/// Writes `list`'s page chain from its records, as `source` yields them in build order
/// (columnar codes/scalars/tids, plus fvals/fnulls for a filtered index, per page; see `pages.rs`'s
/// documented layout). One page's records are held at a time.
unsafe fn write_list_pages(
    index: pg_sys::Relation,
    code_bytes: usize,
    has_filter: bool,
    head_block: pg_sys::BlockNumber,
    source: &dyn Records,
    list: usize,
) {
    let count = source.list_len(list);
    let capacity = pages::list_entries_per_page(code_bytes, has_filter);
    let n_pages = pages::list_page_count(count, code_bytes, has_filter);
    let geo = pages::Geometry::new(code_bytes, has_filter)
        .with_fixed_slots(build_format() == metapage::Stored::CURRENT);
    let (mut page_idx, mut on_page) = (0usize, 0usize);
    let page_len = |page_idx: usize| capacity.min(count - page_idx * capacity);
    let mut body = ListBody::for_geometry(geo, page_len(0));
    source.each_record(list, &mut |record| {
        body.push(record);
        on_page += 1;
        if on_page == page_len(page_idx) {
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
            let full = std::mem::replace(
                &mut body,
                ListBody::for_geometry(geo, page_len((page_idx + 1).min(n_pages - 1))),
            );
            unsafe { write_page(index, &full.finish(next)) };
            page_idx += 1;
            on_page = 0;
        }
    });
    assert_eq!(
        page_idx, n_pages,
        "pg_pinecone: a list's records differ from its count"
    ); // internal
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
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as _);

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
        pg_sys::LockBuffer(buffer, pg_sys::BUFFER_LOCK_EXCLUSIVE as _);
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
        assert_eq!(
            budget_bytes(Some(128 << 30), 64 << 20, None),
            Some(64 << 30)
        );
        assert_eq!(budget_bytes(Some(8 << 30), 16 << 30, None), Some(16 << 30));
        assert_eq!(budget_bytes(None, 16 << 30, None), None);
    }

    #[test]
    fn a_session_maintenance_work_mem_caps_the_budget_either_way() {
        assert_eq!(
            budget_bytes(Some(8 << 30), 64 << 20, Some(64 << 20)),
            Some(64 << 20)
        );
        assert_eq!(
            budget_bytes(Some(8 << 30), 16 << 30, Some(16 << 30)),
            Some(16 << 30)
        );
        assert_eq!(budget_bytes(None, 64 << 20, Some(64 << 20)), Some(64 << 20));
    }

    #[test]
    fn only_a_session_role_or_database_setting_is_a_cap() {
        use pg_sys::GucSource::*;
        for source in [
            PGC_S_DEFAULT,
            PGC_S_DYNAMIC_DEFAULT,
            PGC_S_ENV_VAR,
            PGC_S_FILE,
            PGC_S_ARGV,
            PGC_S_GLOBAL,
            PGC_S_TEST,
        ] {
            assert!(!set_by_session(source), "{source}");
        }
        for source in [
            PGC_S_DATABASE,
            PGC_S_USER,
            PGC_S_DATABASE_USER,
            PGC_S_CLIENT,
            PGC_S_OVERRIDE,
            PGC_S_INTERACTIVE,
            PGC_S_SESSION,
        ] {
            assert!(set_by_session(source), "{source}");
        }
    }

    #[test]
    fn the_bounded_scan_buffers_at_most_a_sixteenth_of_the_budget() {
        assert_eq!(stream_batch_rows(None, 768), ASSIGN_BATCH_ROWS);
        assert_eq!(stream_batch_rows(Some(64 << 30), 768), ASSIGN_BATCH_ROWS);
        let budget = 1_000_000_000;
        let rows = stream_batch_rows(Some(budget), 1024);
        assert!(rows * 1024 * 4 <= budget as usize / 16, "{rows} rows");
        assert!(rows > MIN_STREAM_BATCH);
        assert_eq!(rows % CHUNK_ROWS, 0);
        assert_eq!(stream_batch_rows(Some(250_000_000), 1024), MIN_STREAM_BATCH);
        assert_eq!(stream_batch_rows(Some(1 << 20), 2048), MIN_STREAM_BATCH);
    }

    #[test]
    fn held_rows_are_capped_at_what_the_allowance_covers_and_reserved_up_front() {
        let row = held_row_bytes(128);
        assert_eq!(first_reservation(false, 100, 10), 100);
        assert_eq!(first_reservation(true, 100, 10), 10);
        assert_eq!(held_capacity(None, 128), None, "no limit, no cap");
        assert_eq!(held_capacity(Some(0), 128), Some(0));
        assert_eq!(held_capacity(Some(row * 1_000), 128), Some(1_000));
        assert_eq!(
            held_capacity(Some(row * 1_000 + row - 1), 128),
            Some(1_000),
            "whole rows only"
        );
    }

    #[test]
    fn the_row_allowance_is_memory_less_shared_buffers_the_batch_and_a_margin() {
        let mb = 1u64 << 20;
        assert_eq!(
            (held_row_bytes(96), held_row_bytes(128)),
            (128, 160),
            "reference.md's bytes a row at 768 and 1,024 dimensions"
        );
        assert_eq!(row_allowance(None, 128 * mb, 16 * mb, None), None);
        assert_eq!(
            row_allowance(Some(500 * mb), 32 * mb, 16 * mb, None),
            Some((500 - 32 - 16) * mb - ROW_ALLOWANCE_MARGIN)
        );
        assert_eq!(
            row_allowance(Some(100 * mb), 128 * mb, 16 * mb, None),
            Some(0)
        );
        // 1.5M x 1024-d on a 0.5 GB container: held with 32 MB of shared buffers, spilled with 128 MB.
        let rows = 1_500_000 * held_row_bytes(128);
        assert!(rows <= row_allowance(Some(500_000_000), 32 * mb, 16 * mb, None).unwrap());
        assert!(rows > row_allowance(Some(500_000_000), 128 * mb, 16 * mb, None).unwrap());
        let blocks = 1_225 * (spill::BLOCK + 1024 * 4) as u64;
        assert!(rows <= row_allowance(Some(500_000_000), 32 * mb, 16 * mb + blocks, None).unwrap());
        // A session cap less the batch, when it is the smaller; alone where memory is unknown.
        assert_eq!(
            row_allowance(Some(500 * mb), 32 * mb, 16 * mb, Some(64 * mb)),
            Some(48 * mb)
        );
        assert_eq!(
            row_allowance(None, 128 * mb, 16 * mb, Some(64 * mb)),
            Some(48 * mb)
        );
        assert_eq!(
            row_allowance(Some(500 * mb), 32 * mb, 16 * mb, Some(mb)),
            Some(0)
        );
        assert_eq!(
            row_allowance(Some(500 * mb), 32 * mb, 16 * mb, Some(4096 * mb)),
            row_allowance(Some(500 * mb), 32 * mb, 16 * mb, None)
        );
    }

    #[test]
    fn the_kmeans_sample_holds_at_most_half_the_budget() {
        assert_eq!(kmeans_sample_rows(None, 768), kmeans::MAX_SAMPLE_SIZE);
        assert_eq!(
            kmeans_sample_rows(Some(64 << 30), 768),
            kmeans::MAX_SAMPLE_SIZE
        );
        assert_eq!(
            kmeans_sample_rows(Some(1 << 30), 3072),
            (1 << 30) / 2 / (3072 * 4)
        );
        assert_eq!(kmeans_sample_rows(Some(64 << 20), 3072), MIN_BOUNDED_SAMPLE);
    }

    #[test]
    fn rows_scale_from_the_sampled_blocks_to_the_table() {
        assert_eq!(scaled_rows(500, 100, 4_000), 20_000);
        assert_eq!(scaled_rows(0, 100, 4_000), 0);
        assert_eq!(scaled_rows(10, 0, 4_000), 0);
    }

    #[test]
    fn every_phase_has_a_subphase_and_a_name() {
        for (name, label) in PHASES {
            assert_eq!(subphase_name(subphase(name)), Some(label), "{name}");
        }
        assert_eq!(subphase(PHASES[0].0), 2, "1 is core's initializing");
        assert_eq!(subphase_name(1), Some(c"initializing"), "as btree and GIN");
        assert_eq!(subphase_name(0), None);
        assert_eq!(subphase_name(i64::MIN), None);
        assert_eq!(subphase_name(2 + PHASES.len() as i64), None);
    }

    #[test]
    fn hold_reports_crossing_the_limit_once() {
        let mut b = MemoryBudget {
            limit: Some(100),
            capped: false,
            held: 0,
            noticed: false,
        };
        assert!(!b.hold(60));
        assert!(!b.hold(40));
        assert!(b.hold(1));
        assert!(!b.hold(1_000));
        let mut unknown = MemoryBudget {
            limit: None,
            capped: false,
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
