use fmm::scheme::{Format, Scheme};

// For i<j the shared product X_ij (Y_ik + Y_jk) updates rows i,j.
// The initial product of the X row sum with Y_ik cancels the extra term.
pub fn edge_start(fmt: Format) -> Scheme {
    use fmm::scheme::ut_idx;
    let mut s = Scheme::naive(fmt);
    s.terms.clear();
    let a = |i: usize, j: usize| 1u128 << ut_idx(4, i.min(j), i.max(j));
    let c = |i: usize, k: usize| 1u128 << (4 * i + k);
    for i in 0..4 {
        let h = (0..4).fold(0, |sum, j| sum ^ a(i, j));
        for k in 0..4 {
            s.terms.push([h, a(i, k), c(i, k)]);
            for j in i + 1..4 {
                s.terms
                    .push([a(i, j), a(i, k) ^ a(j, k), c(i, k) ^ c(j, k)]);
            }
        }
    }
    s.verify().unwrap();
    s
}
