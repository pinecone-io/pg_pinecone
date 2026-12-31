//! The bounded build's per-row state on disk. Each encoded row is appended to its list's chain of
//! blocks in one temp file, so the build holds one partly filled block per list instead of every
//! row's code. A list's records come back in push order: the scan's, which is the order the
//! in-memory build writes them in.

use pgrx::pg_sys;

use super::calibrate::{ListData, Lists};
use super::pages::ListRecord;

pub(crate) const BLOCK: usize = pg_sys::BLCKSZ as usize;

pub(crate) trait Blocks {
    fn append(&mut self, block: &[u8]) -> u32;
    fn read(&self, at: u32, out: &mut [u8]);
}

/// A transaction-scoped temp file: in `temp_tablespaces`, counted by `temp_file_limit`, removed on
/// close, on error and at transaction end.
pub(crate) struct TempFile {
    file: *mut pg_sys::BufFile,
    next: u32,
}

impl TempFile {
    pub(crate) fn new() -> TempFile {
        // BufFileCreateTemp reads temp_tablespaces only once this has run in the transaction.
        unsafe { pg_sys::PrepareTempTablespaces() };
        TempFile {
            file: unsafe { pg_sys::BufFileCreateTemp(false) },
            next: 0,
        }
    }

    fn seek(&self, at: u32) {
        let failed = unsafe { pg_sys::BufFileSeekBlock(self.file, i64::from(at)) } != 0;
        assert!(
            !failed,
            "pg_pinecone: could not seek to block {at} of the build's temp file"
        ); // internal
    }
}

impl Blocks for TempFile {
    fn append(&mut self, block: &[u8]) -> u32 {
        assert_eq!(block.len(), BLOCK); // internal
        self.seek(self.next);
        unsafe { pg_sys::BufFileWrite(self.file, block.as_ptr().cast(), BLOCK) };
        self.next += 1;
        self.next - 1
    }

    fn read(&self, at: u32, out: &mut [u8]) {
        assert!(out.len() >= BLOCK); // internal
        self.seek(at);
        unsafe { pg_sys::BufFileReadExact(self.file, out.as_mut_ptr().cast(), BLOCK) };
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        // Unwinding from an error: the resource owner closes and deletes the file at abort, without
        // flushing the buffer a failed write left dirty, which would raise again and abort.
        if std::thread::panicking() {
            return;
        }
        unsafe { pg_sys::BufFileClose(self.file) };
    }
}

#[derive(Default)]
struct ListBlocks {
    written: Vec<u32>,
    tail: Vec<u8>,
    count: u32,
}

/// A spilled row: its row number (the calibration truth's id) and what the page writer stores.
pub(crate) struct Spilled<'a> {
    pub(crate) row: u32,
    pub(crate) record: ListRecord<'a>,
}

pub(crate) struct Spill<B: Blocks> {
    blocks: B,
    code_bytes: usize,
    per_block: usize,
    lists: Vec<ListBlocks>,
}

impl<B: Blocks> Spill<B> {
    pub(crate) fn new(blocks: B, n_lists: usize, code_bytes: usize) -> Spill<B> {
        Spill {
            blocks,
            code_bytes,
            per_block: BLOCK / record_bytes(code_bytes),
            lists: (0..n_lists).map(|_| ListBlocks::default()).collect(),
        }
    }

    pub(crate) fn push(&mut self, list: usize, row: u32, r: &ListRecord<'_>) {
        let full = self.per_block * record_bytes(self.code_bytes);
        let l = &mut self.lists[list];
        if l.tail.capacity() == 0 {
            l.tail.reserve_exact(BLOCK);
        }
        l.tail.extend_from_slice(&row.to_le_bytes());
        l.tail.extend_from_slice(&r.code);
        for v in [r.rnorm, r.dot, r.rc] {
            l.tail.extend_from_slice(&v.to_le_bytes());
        }
        l.tail.extend_from_slice(&r.tid.0.to_le_bytes());
        l.tail.extend_from_slice(&r.tid.1.to_le_bytes());
        l.tail.extend_from_slice(&r.fval.to_le_bytes());
        l.tail.push(u8::from(r.fnull));
        l.count += 1;
        if l.tail.len() == full {
            l.tail.resize(BLOCK, 0);
            let at = self.blocks.append(&l.tail);
            l.written.push(at);
            l.tail.clear();
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.lists.iter().map(|l| l.count as usize).sum()
    }

    /// `list`'s records `from..from + max` in push order, one block resident at a time.
    pub(crate) fn each_record(
        &self,
        list: usize,
        from: usize,
        max: usize,
        each: &mut dyn FnMut(&Spilled<'_>),
    ) {
        let l = &self.lists[list];
        let (rec, per_block) = (record_bytes(self.code_bytes), self.per_block);
        let end = from.saturating_add(max).min(l.count as usize);
        let mut block = vec![0u8; BLOCK];
        let mut at = from;
        while at < end {
            let (b, within) = (at / per_block, at % per_block);
            let take = (per_block - within).min(end - at);
            let bytes: &[u8] = if b < l.written.len() {
                self.blocks.read(l.written[b], &mut block);
                &block[within * rec..(within + take) * rec]
            } else {
                &l.tail[within * rec..(within + take) * rec]
            };
            for s in self.records(bytes) {
                each(&s);
            }
            at += take;
        }
    }

    pub(crate) fn records<'a>(&self, raw: &'a [u8]) -> impl Iterator<Item = Spilled<'a>> {
        let cb = self.code_bytes;
        raw.chunks_exact(record_bytes(cb)).map(move |r| {
            let f32_at = |at: usize| f32::from_le_bytes(r[at..at + 4].try_into().unwrap());
            let at = 4 + cb;
            Spilled {
                row: u32::from_le_bytes(r[..4].try_into().unwrap()),
                record: ListRecord {
                    code: std::borrow::Cow::Borrowed(&r[4..at]),
                    rnorm: f32_at(at),
                    dot: f32_at(at + 4),
                    rc: f32_at(at + 8),
                    tid: (
                        u32::from_le_bytes(r[at + 12..at + 16].try_into().unwrap()),
                        u16::from_le_bytes(r[at + 16..at + 18].try_into().unwrap()),
                    ),
                    fval: i64::from_le_bytes(r[at + 18..at + 26].try_into().unwrap()),
                    fnull: r[at + 26] != 0,
                },
            }
        })
    }
}

/// Row `u32`, the code, `rnorm`, `dot`, `rc` `f32`, heap block `u32` and offset `u16`, the filter
/// value `i64` and its null flag `u8`.
pub(crate) fn record_bytes(code_bytes: usize) -> usize {
    4 + code_bytes + 12 + 4 + 2 + 8 + 1
}

impl<B: Blocks> Lists for Spill<B> {
    fn count(&self) -> usize {
        self.lists.len()
    }

    fn len(&self, list: usize) -> usize {
        self.lists[list].count as usize
    }

    fn load(&self, list: usize, from: usize, max: usize, out: &mut ListData) {
        self.each_record(list, from, max, &mut |s| {
            out.rows.push(s.row);
            out.words.extend(
                s.record
                    .code
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|w| u64::from_le_bytes(*w)),
            );
            out.dot.push(s.record.dot);
            out.rnorm.push(s.record.rnorm);
            out.rc.push(s.record.rc);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Memory(RefCell<Vec<Vec<u8>>>);

    impl Blocks for Memory {
        fn append(&mut self, block: &[u8]) -> u32 {
            assert_eq!(block.len(), BLOCK);
            let mut blocks = self.0.borrow_mut();
            blocks.push(block.to_vec());
            (blocks.len() - 1) as u32
        }

        fn read(&self, at: u32, out: &mut [u8]) {
            out.copy_from_slice(&self.0.borrow()[at as usize]);
        }
    }

    fn record(row: u32, code_bytes: usize) -> ListRecord<'static> {
        ListRecord {
            code: Cow::Owned(
                (0..code_bytes)
                    .map(|i| (row as usize * 7 + i) as u8)
                    .collect(),
            ),
            rnorm: row as f32 * 0.5,
            dot: -(row as f32),
            rc: row as f32 + 0.25,
            tid: (row * 3, (row % 291) as u16 + 1),
            fval: i64::from(row) - 1_000,
            fnull: row.is_multiple_of(5),
        }
    }

    #[test]
    fn records_come_back_per_list_in_push_order_across_blocks() {
        let code_bytes = 128;
        let mut spill = Spill::new(Memory::default(), 3, code_bytes);
        let lists_of = |row: u32| (row * 7 % 3) as usize;
        let n = 3 * spill.per_block as u32 * 2 + 11;
        for row in 0..n {
            spill.push(lists_of(row), row, &record(row, code_bytes));
        }
        assert_eq!(spill.rows(), n as usize);
        assert!(
            !spill.blocks.0.borrow().is_empty(),
            "premise: full blocks were written"
        );
        for list in 0..3 {
            let mut rows = Vec::new();
            spill.each_record(list, 0, usize::MAX, &mut |s| {
                let want = record(s.row, code_bytes);
                let got = &s.record;
                assert_eq!(got.code, want.code);
                assert_eq!(
                    (got.rnorm, got.dot, got.rc, got.tid, got.fval, got.fnull),
                    (
                        want.rnorm, want.dot, want.rc, want.tid, want.fval, want.fnull
                    )
                );
                rows.push(s.row);
            });
            let expected: Vec<u32> = (0..n).filter(|&r| lists_of(r) == list).collect();
            assert_eq!(rows, expected, "list {list}");
            assert_eq!(spill.len(list), expected.len());
            for (from, max) in [(0, 1), (3, 50), (49, 2), (50, 51), (expected.len() - 1, 9)] {
                let mut part = Vec::new();
                spill.each_record(list, from, max, &mut |s| part.push(s.row));
                let want: Vec<u32> = expected.iter().copied().skip(from).take(max).collect();
                assert_eq!(part, want, "list {list} from {from} max {max}");
            }
        }
    }

    #[test]
    fn a_loaded_list_holds_the_records_words() {
        let code_bytes = 16;
        let mut spill = Spill::new(Memory::default(), 1, code_bytes);
        for row in 0..5 {
            spill.push(0, row, &record(row, code_bytes));
        }
        let mut data = ListData::default();
        spill.load(0, 0, usize::MAX, &mut data);
        assert_eq!(data.rows, vec![0, 1, 2, 3, 4]);
        let mut part = ListData::default();
        spill.load(0, 3, 10, &mut part);
        assert_eq!(part.rows, vec![3, 4]);
        assert_eq!(data.words.len(), 5 * 2);
        let first = record(0, code_bytes);
        assert_eq!(
            data.words[0],
            u64::from_le_bytes(first.code[..8].try_into().unwrap())
        );
        assert_eq!(data.rc[4], record(4, code_bytes).rc);
    }

    #[test]
    fn a_block_holds_whole_records() {
        assert_eq!(record_bytes(128), 159);
        assert_eq!(BLOCK / record_bytes(128), 51);
        assert_eq!(BLOCK / record_bytes(96), 64);
    }
}
