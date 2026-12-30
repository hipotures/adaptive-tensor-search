use super::*;
include!("../shared/starts.rs");
pub fn snapshot(st: &Study) -> Vec<Guide> {
    st.cases
        .iter()
        .filter(|x| x.open())
        .map(|x| {
            let pivots = x
                .pivot
                .iter()
                .cycle()
                .skip(x.head)
                .take(x.pivot.len())
                .filter(|p| !p.closed())
                .take(64)
                .map(|p| p.p)
                .collect();
            Guide {
                code: x.code.clone(),
                prefix: x.cells.last().unwrap().clone(),
                pivots,
                revision: st.seq,
            }
        })
        .collect()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_guidance_changes_valid_starts() {
        let mut s = Study::default();
        s.level(7);
        let a = snapshot(&s).remove(0);
        let t = Problem::new(&a.code);
        let mut b = a.clone();
        b.prefix = s.cases[0].cells[0].clone();
        let mut c = a.clone();
        c.pivots = (0..64).collect();
        let mut seen = BTreeSet::new();
        let (_, a1) = starts(&t, &a, 141, &mut seen);
        let (_, b1) = starts(&t, &b, 141, &mut BTreeSet::new());
        let (_, c1) = starts(&t, &c, 141, &mut BTreeSet::new());
        assert_ne!(a1["starts"][0], b1["starts"][0]);
        assert_ne!(a1["starts"][16], c1["starts"][16]);
        let (next, _) = starts(&t, &a, 141, &mut seen);
        assert_eq!(next.len(), 32);
        assert_eq!(seen.len(), 64);
    }
}
