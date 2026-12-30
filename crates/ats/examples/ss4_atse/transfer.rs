//! The same binary32 copy implementation runs in the device kernel and in CPU layout tests.
pub struct Banks {
    pub terms: *mut u32,
    pub best_terms: *mut u32,
    pub rank: *mut i32,
    pub best_rank: *mut i32,
    pub best_nnz: *mut i32,
    pub since: *mut u64,
    pub words: u32,
}

impl Banks {
    /// # Safety
    /// All six arrays must be non-overlapping, initialized and aligned for the whole grid.
    /// Each walk owns 'words' consecutive entries in each term array, one entry elsewhere.
    /// The plan must be generated for these groups and have mutually disjoint endpoints.
    /// The caller processes each block and lane exactly once, with lane < width.
    #[inline(always)]
    pub unsafe fn copy_lane(&self, plans: *const u32, block: usize, lane: usize, width: usize) {
        let Self {
            terms,
            best_terms,
            rank,
            best_rank,
            best_nnz,
            since,
            words,
        } = *self;
        let group = block / 2;
        unsafe {
            let pair = (plans.add(group).read() >> (8 * (block % 2))) & 255;
            if pair == 0 {
                return;
            }
            let (a, b) = crate::policy::endpoints(pair);
            let src = group * 8 + a;
            let dst = group * 8 + b;
            let len = words as usize;
            let mut i = lane;
            while i < len {
                let v = best_terms.add(src * len + i).read();
                terms.add(dst * len + i).write(v);
                best_terms.add(dst * len + i).write(v);
                i += width;
            }
            if lane == 0 {
                let r = best_rank.add(src).read();
                rank.add(dst).write(r);
                best_rank.add(dst).write(r);
                best_nnz.add(dst).write(best_nnz.add(src).read());
                since.add(dst).write(0);
            }
        }
    }
}
