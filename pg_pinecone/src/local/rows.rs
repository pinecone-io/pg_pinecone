//! The build's vectors by row number, so k-means, assignment and calibration need not hold them all.

/// `Sync`: calibration's workers share the build they score.
pub(crate) trait Rows: Sync {
    fn len(&self) -> usize;

    fn dim(&self) -> usize;

    fn read(&self, row: usize, out: &mut Vec<f32>);

    /// Consecutive batches of at most `batch` rows, in row order.
    fn for_each_batch(&self, batch: usize, f: &mut dyn FnMut(&[&[f32]]));
}

impl Rows for Vec<&[f32]> {
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn dim(&self) -> usize {
        self.first().map_or(0, |v| v.len())
    }

    fn read(&self, row: usize, out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(self[row]);
    }

    fn for_each_batch(&self, batch: usize, f: &mut dyn FnMut(&[&[f32]])) {
        for chunk in self.chunks(batch.max(1)) {
            f(chunk);
        }
    }
}

/// Rows in fixed-size chunks: growing never copies what is already stored, unlike one `Vec`.
pub(crate) struct ChunkedRows {
    dim: usize,
    rows: usize,
    chunks: Vec<Vec<f32>>,
}

const CHUNK_ROWS: usize = 4096;

impl ChunkedRows {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            rows: 0,
            chunks: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, vector: &[f32]) {
        debug_assert_eq!(vector.len(), self.dim);
        if self.rows.is_multiple_of(CHUNK_ROWS) {
            self.chunks.push(Vec::with_capacity(CHUNK_ROWS * self.dim));
        }
        self.chunks
            .last_mut()
            .expect("a chunk was just pushed")
            .extend_from_slice(vector);
        self.rows += 1;
    }

    pub(crate) fn row(&self, row: usize) -> &[f32] {
        let at = (row % CHUNK_ROWS) * self.dim;
        &self.chunks[row / CHUNK_ROWS][at..at + self.dim]
    }
}

impl Rows for ChunkedRows {
    fn len(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read(&self, row: usize, out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(self.row(row));
    }

    fn for_each_batch(&self, batch: usize, f: &mut dyn FnMut(&[&[f32]])) {
        let batch = batch.max(1);
        let mut refs: Vec<&[f32]> = Vec::with_capacity(batch.min(self.rows));
        for row in 0..self.rows {
            refs.push(self.row(row));
            if refs.len() == batch {
                f(&refs);
                refs.clear();
            }
        }
        if !refs.is_empty() {
            f(&refs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_rows_read_back_what_was_pushed_across_chunks() {
        let dim = 3;
        let n = CHUNK_ROWS * 2 + 5;
        let mut rows = ChunkedRows::new(dim);
        for i in 0..n {
            rows.push(&[i as f32, -(i as f32), 0.5]);
        }
        assert_eq!(rows.len(), n);
        assert_eq!(
            rows.row(CHUNK_ROWS),
            &[CHUNK_ROWS as f32, -(CHUNK_ROWS as f32), 0.5]
        );
        let mut out = Vec::new();
        rows.read(n - 1, &mut out);
        assert_eq!(out, [(n - 1) as f32, -((n - 1) as f32), 0.5]);

        for batch in [1, 7, CHUNK_ROWS, n + 1] {
            let mut seen = 0;
            rows.for_each_batch(batch, &mut |b| {
                for v in b {
                    assert_eq!(v[0], seen as f32);
                    seen += 1;
                }
                assert!(b.len() <= batch);
            });
            assert_eq!(seen, n, "batch {batch}");
        }
    }
}
