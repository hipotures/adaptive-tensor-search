// For seven released terms the remaining horizontal factors must be
// compatible under every pivot choice. See the v8 derivation in the
// driver. Here a pivot basis has n = 2 or 3 generators. For n = 3
// its dual is one of 28 unordered bases. Exchange in direction d
// along a dual basis vector h changes the projection by d times h.
// For each typed candidate all such exchanges with h(s)=1 are required.
// Enumerate from the least indexed forced projection to avoid duplication.
// Incomplete branches retain their entire projection for the SAT fallback.

// Shift tensor by images of up to three released diagonal axes.
// A third zero axis is not counted as a pivot.
fn sub_line(m: u64, d: usize) -> u64 {
    m ^ scatter6(d) * ((m >> (10 * d.trailing_zeros())) & 1023)
}
fn slice_at(sl: &[Shift], idx: usize) -> [u64; 16] {
    let a = scatter6(idx >> 12);
    let b = scatter6((idx >> 6) & 63);
    let c = scatter6(idx & 63);
    let mut t = [0; 16];
    for (j, s) in sl.iter().enumerate() {
        t[j] = s.m ^ a * s.b[0] ^ b * s.b[1] ^ c * s.b[2];
    }
    t
}
// Output span of dimension 15, after annihilating the prospective direction.
fn cap3(sl: &[Shift], idx: usize, low: &[u64]) -> u8 {
    if low.contains(&0) {
        return 19;
    }
    if low.len() < 11 {
        return 0;
    }
    let mut span = Echelon::default();
    for &v in low {
        span.add(v)
    }
    if span.n < 11 {
        return 0;
    }
    let mut k = Echelon::default();
    let mut pairs = Vec::new();
    for &m in low {
        if low6(m).unwrap().1 == 0 {
            k.add(m)
        } else {
            pairs.push(m)
        }
    }
    let l = sl7(slice_at(sl, idx));
    assert_eq!(l.n, 15);
    if !bound7(&l, &k, &pairs, 11) {
        return 0;
    }
    if k.n == 15 {
        4
    } else if bound7(&l, &k, &pairs, 15) {
        3
    } else if bound7(&l, &k, &pairs, 14) {
        2
    } else {
        1
    }
}
fn direction3(sl: &[Shift], d: usize) -> Vec<u8> {
    let line: Vec<Shift> = sl
        .iter()
        .map(|t| Shift {
            m: sub_line(t.m, d),
            b: t.b,
        })
        .collect();
    let pool = prepare6(&line);
    let mut buf = vec![vec![]; 4096];
    let mut caps = vec![0; 1 << 18];
    let bit = d & d.wrapping_neg();
    for x in 0..64 {
        if x & bit != 0 {
            continue;
        }
        bucket(&pool, x, &mut buf);
        for (i, p) in buf.iter().enumerate() {
            if i & (65 * bit) != 0 {
                continue;
            }
            let idx = x * 4096 + i;
            let c = cap3(&line, idx, p);
            if c > 0 {
                for q in [0, 1, 64, 65, 4096, 4097, 4160, 4161] {
                    caps[idx ^ (q * d)] = c;
                }
            }
        }
    }
    caps
}
fn line_data(sl: &[Shift]) -> Vec<[u8; 64]> {
    let mut data = vec![[0u8; 64]; 1 << 18];
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    (1 + t..64)
                        .step_by(16)
                        .map(|d| (d, direction3(sl, d)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in hs {
            for (d, caps) in h.join().unwrap() {
                for (a, c) in data.iter_mut().zip(caps) {
                    a[d] = c;
                }
            }
        }
    });
    data
}

fn cap9(l: &Echelon, base: usize, min: usize) -> u8 {
    // A screen for length m only relies on a necessary condition when
    // q=m-dim L lies in 0..4. For q=4 use the total low span only.
    let (k, p) = lo7(l);
    let mut all = k.clone();
    for &v in &p {
        all.add(v);
    }
    let mut bound = l.n;
    while bound + min <= base {
        let q = bound - l.n;
        if q > 4 {
            break;
        }
        let need = bound.saturating_sub((1usize << q) - 1);
        if need <= all.n && (q == 4 || bound7(l, &k, &p, need)) {
            break;
        }
        bound += 1;
    }
    base.saturating_sub(bound) as u8
}
fn ranks9(t: &[u64; 16]) -> [usize; 64] {
    std::array::from_fn(|h: usize| {
        let mut m = Echelon::default();
        for &v in t {
            let mut b = 0;
            for j in 0..6 {
                if h & (1 << j) != 0 {
                    b ^= (v >> (10 * j)) & 1023;
                }
            }
            m.add(b)
        }
        m.n
    })
}
fn fast9(a: &[u8; 64], r: &[usize; 64]) -> bool {
    for h in 1usize..64 {
        if r[h]
            > a.iter()
                .enumerate()
                .filter(|(k, _)| (k & h).count_ones() % 2 == 1)
                .map(|(_, x)| *x as usize)
                .sum::<usize>()
        {
            return false;
        }
    }
    true
}

fn as_shift(ids: &[usize], n: usize) -> Vec<Shift> {
    if n == 2 {
        let (m, v) = inputs7(ids);
        return (0..16)
            .map(|i| Shift {
                m: m[i],
                b: [v[0][i], v[1][i], 0],
            })
            .collect();
    }
    shifts(ids)
}
fn point(sl: &[Shift], n: usize, i: usize) -> [u64; 16] {
    slice_at(sl, i << (6 * (3 - n)))
}
fn without(d: usize, x: usize) -> usize {
    if x & (d & d.wrapping_neg()) != 0 {
        x ^ d
    } else {
        x
    }
}
fn lines2(sl: &[Shift]) -> Vec<[u8; 64]> {
    let mut data = vec![[0u8; 64]; 4096];
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    let mut r = vec![];
                    for d in (1 + t..64).step_by(16) {
                        let mut z = vec![0; 4096];
                        for x in 0..64 {
                            if without(d, x) != x {
                                continue;
                            }
                            for y in 0..64 {
                                if without(d, y) != y {
                                    continue;
                                }
                                let v = point(sl, 2, x * 64 + y).map(|m| sub_line(m, d));
                                let c = cap9(&sl7(v), 20, 1);
                                for u in [x, x ^ d] {
                                    for w in [y, y ^ d] {
                                        z[u * 64 + w] = c;
                                    }
                                }
                            }
                        }
                        r.push((d, z));
                    }
                    r
                })
            })
            .collect();
        for h in hs {
            for (d, z) in h.join().unwrap() {
                for (a, c) in data.iter_mut().zip(z) {
                    a[d] = c
                }
            }
        }
    });
    data
}
fn plane_cache(sl: &[Shift], n: usize, set: &[(usize, [u8; 64])]) -> Vec<Graph7> {
    let mut graphs: Vec<_> = set
        .iter()
        .map(|&(_, cap)| {
            let mut g = Graph7::new();
            g.cap = cap;
            g
        })
        .collect();
    let planes = planes7();
    let base = 22 - n;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                let planes = &planes;
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    let mut results = vec![];
                    for &(a, b) in planes.iter().skip(t).step_by(16) {
                        let mut cache = HashMap::new();
                        let mut caps = Vec::new();
                        for (i, c) in set {
                            // A plane with at most one possible direction needs no pair test.
                            if [a, b, a ^ b].into_iter().filter(|&v| c[v] > 0).count() < 2 {
                                caps.push(base as u8);
                                continue;
                            }
                            let mut j = 0;
                            for k in 0..n {
                                j |= without(b, without(a, (i >> (6 * k)) & 63)) << (6 * k);
                            }
                            let u = *cache.entry(j).or_insert_with(|| {
                                let m = point(sl, n, j).map(|x| sub_line(sub_line(x, a), b));
                                cap9(&sl7(m), base, 2)
                            });
                            caps.push(u);
                        }
                        results.push((a, b, caps));
                    }
                    results
                })
            })
            .collect();
        for h in hs {
            for (a, b, v) in h.join().unwrap() {
                for (g, c) in graphs.iter_mut().zip(v) {
                    g.add(a, b, c);
                    g.add(a, a ^ b, c);
                    g.add(b, a ^ b, c);
                }
            }
        }
    });
    for g in &mut graphs {
        tighten(g);
    }
    graphs
}
fn small9(t: &[u64; 16], r: &[usize; 64], base: usize) -> Spare {
    let caps = local_caps(t, r)
        .into_iter()
        .map(|(x, y, c)| (x, y, c + base - 19))
        .collect::<Vec<_>>();
    Spare::from_caps(&caps)
}
fn projected9(sl: &[Shift], n: usize, budget: usize) -> (usize, usize, BTreeMap<usize, Graph7>) {
    let base = 22 - n;
    let data = if n == 2 { lines2(sl) } else { line_data(sl) };
    let mut set = vec![];
    for (i, caps) in data.into_iter().enumerate() {
        if caps.iter().map(|&x| x as usize).sum::<usize>() < base {
            continue;
        }
        if fast9(&caps, &ranks9(&point(sl, n, i))) {
            set.push((i, caps))
        }
    }
    let graphs = plane_cache(sl, n, &set);
    let mut limits = 0;
    let mut live = BTreeMap::new();
    let index = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                let set = &set;
                let graphs = &graphs;
                let index = &index;
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    let mut v = vec![];
                    loop {
                        let j = index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if j >= set.len() {
                            break;
                        }
                        let i = set[j].0;
                        let g = &graphs[j];
                        if g.upper(!1) < base {
                            continue;
                        }
                        let u = point(sl, n, i);
                        let r = ranks9(&u);
                        if !fast9(&g.cap, &r) {
                            continue;
                        }
                        let mut fuel = budget;
                        if !small9(&u, &r, base).test(g, base, &mut fuel) {
                            v.push((i, g.clone(), fuel == 0));
                        }
                    }
                    v
                })
            })
            .collect();
        for h in hs {
            for (i, g, limited) in h.join().unwrap() {
                live.insert(i, g);
                limits += limited as usize
            }
        }
    });
    (set.len(), limits, live)
}

type Live9 = BTreeMap<usize, Graph7>;
fn dot9(a: usize, b: usize) -> bool {
    (a & b).count_ones() % 2 == 1
}
fn image9(p: usize, s: usize, n: usize) -> usize {
    let mut a = 0;
    for j in 0..n {
        if s & (1 << j) != 0 {
            a ^= (p >> (6 * (n - 1 - j))) & 63
        }
    }
    a
}
fn add9(h: usize, d: usize, n: usize) -> usize {
    (0..n)
        .filter(|&j| h & (1 << j) != 0)
        .map(|j| d << (6 * (n - 1 - j)))
        .sum()
}
fn frames9(n: usize) -> Vec<Vec<usize>> {
    let mut f = vec![];
    for i in 1usize..(1 << (1 << n)) {
        if i.count_ones() as usize != n || i & 1 != 0 {
            continue;
        }
        let mut span = Echelon::default();
        let mut v = vec![];
        for j in 1..(1 << n) {
            if i & (1 << j) != 0 {
                v.push(j);
                span.add(j as u64)
            }
        }
        if span.n == n {
            f.push(v);
        }
    }
    f
}
fn diag9(sl: &[Shift], n: usize) -> [usize; 8] {
    let mut v = Echelon::default();
    for q in sl {
        v.add(q.b[0] + (q.b[1] << 10) + (q.b[2] << 20))
    }
    let mut r = [0; 8];
    r[0] = v.n;
    for h in 1..(1 << n) {
        let mut e = Echelon::default();
        for x in sl {
            let mut b = 0;
            for i in 0..n {
                if h & (1 << i) != 0 {
                    b ^= x.b[i]
                }
            }
            e.add(b);
        }
        r[h] = e.n;
        assert!(r[h] > 0);
    }
    r
}
// Return the projections forced by independent subsets of the given terms.
fn forced9(n: usize, m: &Model, ps: &mut Vec<usize>) {
    ps.clear();
    for (i, &(s, x)) in m.iter().enumerate() {
        for (j, &(t, y)) in m[..i].iter().enumerate() {
            if s == t {
                continue;
            }
            let mut res = [0; 8];
            res[s] = x;
            res[t] = y;
            res[s ^ t] = x ^ y;
            if n == 2 {
                ps.push(res[1] * 64 + res[2]);
                continue;
            }
            for &(u, z) in &m[..j] {
                if u == s || u == t || u == s ^ t {
                    continue;
                }
                for a in [0, s, t, s ^ t] {
                    res[a ^ u] = res[a] ^ z;
                }
                ps.push(res[1] * 4096 + res[2] * 64 + res[4]);
            }
        }
    }
    ps.sort_unstable();
    ps.dedup();
}
struct Pivot9<'a> {
    n: usize,
    r: [usize; 8],
    gs: &'a Live9,
    extra: &'a [u8],
}
impl Pivot9<'_> {
    fn fits(&self, m: &Model, p: usize) -> bool {
        let Some(g) = self.gs.get(&p) else {
            return false;
        };
        let mut k = [0u8; 64];
        let mut used = 0;
        let mut can = !1u64;
        for &(s, x) in m {
            let d = x ^ image9(p, s, self.n);
            k[d] += 1;
            if d != 0 {
                used |= 1u64 << d;
                can &= g.adj[d] | (1u64 << d);
            }
        }
        let cost = k[0] - self.n as u8;
        if cost > self.extra[p] || used & !can != 0 {
            return false;
        }
        while used != 0 {
            let i = used.trailing_zeros() as usize;
            used &= used - 1;
            if k[i] + cost > g.cap[i] {
                return false;
            }
            let mut nxt = used;
            while nxt != 0 {
                let j = nxt.trailing_zeros() as usize;
                nxt &= nxt - 1;
                if k[i] + k[j] + k[i ^ j] + cost > g.edges[i][j] {
                    return false;
                }
            }
        }
        g.upper(can) >= 22 - self.n - self.extra[p] as usize
    }
    fn visit(&self, m: &mut Model, opts: [u64; 8], fuel: &mut usize, p: usize) -> bool {
        if *fuel == 0 {
            return true;
        }
        *fuel -= 1;
        let mut cnt = [0usize; 8];
        for &(s, _) in m.iter() {
            cnt[0] += 1;
            for h in 1..1 << self.n {
                cnt[h] += dot9(s, h) as usize;
            }
        }
        let mut deficit = None;
        let mut min = usize::MAX;
        for h in 0..(1 << self.n) {
            if cnt[h] >= self.r[h] {
                continue;
            }
            let count = (1..(1 << self.n))
                .filter(|&s| h == 0 || dot9(s, h))
                .map(|s| opts[s].count_ones() as usize)
                .sum::<usize>();
            if count == 0 {
                return false;
            }
            if count < min {
                min = count;
                deficit = Some(h);
            }
        }
        let Some(h) = deficit else { return true };
        if m.len() == 22 {
            return false;
        }
        let mut ps = Vec::new();
        for s in 1..(1 << self.n) {
            if h != 0 && !dot9(s, h) {
                continue;
            }
            let mut next = opts;
            while next[s] != 0 {
                let d = next[s].trailing_zeros() as usize;
                m.push((s, image9(p, s, self.n) ^ d));
                forced9(self.n, m, &mut ps);
                let ok = ps.iter().all(|&q| self.fits(m, q));
                if ok && self.visit(m, next, fuel, p) {
                    return true;
                }
                m.pop();
                if *fuel == 0 {
                    return true;
                }
                next[s] &= next[s] - 1;
            }
        }
        false
    }
    fn possible(&self, p: usize, frames: &[Vec<usize>], budget: usize) -> (bool, bool) {
        let g = &self.gs[&p];
        let mut mask = [0u64; 8];
        let n = self.n;
        let mut fuel = budget;
        for h in 1..1 << n {
            if self.extra[p] > 0 {
                mask[h] = 1;
            }
            for d in 1..64 {
                if g.cap[d] > 0 {
                    let j = p ^ add9(h, d, n);
                    if self.gs.get(&j).is_some_and(|gg| gg.cap[d] > 0) {
                        mask[h] |= 1u64 << d;
                    }
                }
            }
        }
        for f in frames {
            let mut opts = [0; 8];
            let mut m = vec![];
            for s in 1..(1 << n) {
                let mut v = !0u64;
                let mut w = 0;
                for &h in f {
                    if dot9(h, s) {
                        v &= mask[h];
                        w += 1;
                    }
                }
                if w == 1 {
                    m.push((s, image9(p, s, n)));
                }
                opts[s] = v;
            }
            if self.visit(&mut m, opts, &mut fuel, p) {
                return (true, fuel == 0);
            }
        }
        (false, false)
    }
}
fn exchange9(
    n: usize,
    sl: &[Shift],
    gs: &mut Live9,
    extra: &[u8],
    budget: usize,
) -> (usize, usize) {
    let frames = frames9(n);
    let r = diag9(sl, n);
    let mut rounds = 0;
    let mut limited = 0;
    loop {
        let j = Pivot9 { n, r, gs, extra };
        let keys: Vec<_> = gs.keys().copied().collect();
        let index = std::sync::atomic::AtomicUsize::new(0);
        let mut bad = vec![];
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..16)
                .map(|_| {
                    s.spawn(|| {
                        let mut dels = vec![];
                        let mut limit = 0;
                        loop {
                            let i = index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= keys.len() {
                                break;
                            }
                            let (ok, b) = j.possible(keys[i], &frames, budget);
                            if !ok {
                                dels.push(keys[i])
                            }
                            limit += b as usize;
                        }
                        (dels, limit)
                    })
                })
                .collect();
            for h in hs {
                let (d, l) = h.join().unwrap();
                bad.extend(d);
                limited += l;
            }
        });
        rounds += 1;
        if bad.is_empty() {
            break;
        }
        for p in bad {
            gs.remove(&p);
        }
        if gs.is_empty() || rounds == 12 {
            break;
        }
    }
    (rounds, limited)
}
fn extra9(n: usize, sl: &[Shift], gs: &Live9) -> Vec<u8> {
    let mut c = vec![0; 1 << (6 * n)];
    for &p in gs.keys() {
        c[p] = cap9(&sl7(point(sl, n, p)), 22 - n, 0);
    }
    c
}

// Enumerate typed multisets once their forced projections form a small set.
// Assign each full multiset to its least projection. One anchor basis
// at that projection suffices. Overlap between frames is removed by a set.
impl Pivot9<'_> {
    fn list(
        &self,
        p: usize,
        frames: &[Vec<usize>],
        budget: usize,
        max: usize,
    ) -> Option<BTreeSet<Model>> {
        let n = self.n;
        let g = &self.gs[&p];
        let mut answers = BTreeSet::new();
        let mut fuel = budget;
        for f in frames {
            let mut opts = vec![];
            let mut m = vec![];
            for s in 1..1 << n {
                let hs: Vec<_> = f.iter().copied().filter(|&h| dot9(h, s)).collect();
                let x = image9(p, s, n);
                if hs.len() == 1 {
                    m.push((s, x));
                }
                for d in 0..64 {
                    if d == 0 {
                        if self.extra[p] == 0 {
                            continue;
                        }
                    } else if g.cap[d] == 0
                        || !hs.iter().all(|&h| {
                            let j = p ^ add9(h, d, n);
                            j >= p && self.gs.get(&j).is_some_and(|gg| gg.cap[d] > 0)
                        })
                    {
                        continue;
                    }
                    opts.push((s, d ^ x));
                }
            }
            if !self.enumerate9(p, &mut m, &opts, &mut fuel, max, &mut answers) {
                return None;
            }
        }
        Some(answers)
    }
    fn enumerate9(
        &self,
        p: usize,
        m: &mut Model,
        opts: &[(usize, usize)],
        fuel: &mut usize,
        max: usize,
        ans: &mut BTreeSet<Model>,
    ) -> bool {
        let mut ok = true;
        for h in 0..1 << self.n {
            let active = |s| h == 0 || dot9(s, h);
            let hit = m.iter().filter(|&&(s, _)| active(s)).count();
            if hit < self.r[h] {
                if !opts.iter().any(|&(s, _)| active(s)) {
                    return true;
                }
                ok = false;
            }
        }
        if ok {
            let mut a = m.clone();
            a.sort_unstable();
            ans.insert(a);
            if ans.len() > max {
                return false;
            }
        }
        if m.len() == 22 {
            return true;
        }
        let mut ps = Vec::new();
        for (i, &z) in opts.iter().enumerate() {
            if *fuel == 0 {
                return false;
            }
            *fuel -= 1;
            m.push(z);
            forced9(self.n, m, &mut ps);
            if ps[0] == p
                && ps.iter().all(|&q| self.fits(m, q))
                && !self.enumerate9(p, m, &opts[i..], fuel, max, ans)
            {
                return false;
            }
            m.pop();
        }
        true
    }
}

fn rest9(gs: &Live9, n: usize, terms: &Model) -> Option<Graph7> {
    // Every forced pivot projection kills at least two typed terms.
    // For each extra killed term, all capacities drop by one. Subtract
    // the remaining typed terms on each line and plane. The untyped
    // terms must satisfy the intersection across *all* these projections.
    let mut graph = Graph7::new();
    graph.cap = [22; 64];
    graph.cap[0] = 0;
    let mut mat = [[22u8; 64]; 64];
    let mut ps = Vec::new();
    forced9(n, terms, &mut ps);
    assert!(!ps.is_empty());
    for p in ps {
        let g = &gs[&p];
        let mut k = [0u8; 64];
        for &(s, x) in terms {
            k[x ^ image9(p, s, n)] += 1
        }
        let cost = k[0] - n as u8;
        for d in 1..64 {
            graph.cap[d] = graph.cap[d].min(g.cap[d].checked_sub(k[d] + cost)?);
            for e in d + 1..64 {
                mat[d][e] = mat[d][e].min(
                    g.edges[d][e]
                        .max(1)
                        .checked_sub(k[d] + k[e] + k[d ^ e] + cost)?,
                );
            }
        }
    }
    for d in 1..64 {
        for e in d + 1..64 {
            let cap = mat[d][e];
            graph.add(d, e, cap);
            graph.cap[d] = graph.cap[d].min(cap);
            graph.cap[e] = graph.cap[e].min(cap);
        }
    }
    Some(graph)
}
fn filters9(sl: &[Shift], n: usize) -> Filters8 {
    let mut slices = [[0u64; 16]; 512];
    let mut rs = vec![0; 512];
    for a in 1..(64 << n) {
        let mut e = Echelon::default();
        for (j, q) in sl.iter().enumerate() {
            let mut x = 0;
            for h in 0..6 {
                if a & (1 << h) != 0 {
                    x ^= (q.m >> (10 * h)) & 1023;
                }
            }
            for l in 0..n {
                if a & (64 << l) != 0 {
                    x ^= q.b[l];
                }
            }
            slices[a][j] = x;
            e.add(x);
        }
        rs[a] = e.n;
    }
    let mut ps = vec![];
    for (d, e) in planes7() {
        let mut lifts = vec![];
        for i in 0..1 << n {
            for j in 0..1 << n {
                let a = d + 64 * i;
                let b = e + 64 * j;
                let mut l = Echelon::default();
                for k in 0..16 {
                    l.add(slices[a][k] ^ (slices[b][k] << 10));
                }
                let r = pair_floor(&l);
                lifts.push((a + 512 * b, r));
            }
        }
        ps.push((d, e, 0, lifts));
    }
    Filters8 { rs, ps }
}
fn support9(
    n: usize,
    terms: &Model,
    graph: &Graph7,
    f: &Filters8,
    budget: usize,
) -> (usize, usize) {
    let rem = 22 - terms.len();
    if graph.upper(!1) < rem {
        return (0, 0);
    }
    // For every pair of horizontal functionals, consider all possible
    // lifts. A typed term active on the pair is active on two of a,b,a+b.
    // The free terms have the same activity in every lift.
    let mut active = [0usize; 512];
    for h in 1..(64 << n) {
        active[h] = terms
            .iter()
            .filter(|&&(s, x)| ((x + 64 * s) & h).count_ones() % 2 != 0)
            .count()
    }
    let mut caps = vec![];
    for (d, e, _, lifts) in &f.ps {
        let mut lower = 0;
        for &(pair, r) in lifts {
            let a = pair % 512;
            let b = pair / 512;
            let hit = (active[a] + active[b] + active[a ^ b]) / 2;
            lower = lower.max(r.saturating_sub(hit));
        }
        if lower > rem {
            return (0, 0);
        }
        caps.push((*d, *e, rem - lower));
    }
    for a in 1..64 {
        let lower = (0..1 << n)
            .map(|s| a + 64 * s)
            .map(|u| f.rs[u].saturating_sub(active[u]))
            .max()
            .unwrap();
        if lower > rem {
            return (0, 0);
        }
        caps.push((a, 0, rem - lower));
    }
    caps.sort_by_key(|x| x.2);
    let data = Spare::from_caps(&caps);
    let mut fuel = budget;
    let done = data.test(graph, rem, &mut fuel);
    (
        if done {
            0
        } else if fuel == 0 {
            1
        } else {
            2
        },
        budget - fuel,
    )
}

// Preserve known 22-term completions. Remove one horizontal term from
// the reference itself. Rebuild exact support caps at every true pivot.
fn positive9(ids: &[usize], n: usize) {
    let (fixed, res) = inputs();
    let axes = check_release(&fixed, &res, ids);
    assert_eq!(axes.len(), n);
    let mut q = [Shift::default(); 16];
    let mut m = vec![];
    let mut free = vec![];
    for &(a, b, c) in ids.iter().map(|&i| &fixed[i]).chain(res.iter().skip(1)) {
        let d = a & DIAGONAL;
        let x = gather6(pack(outer(a ^ d, 1)));
        let ty = if d == 0 {
            free.push(x);
            0
        } else {
            let s = 1usize << axes.iter().position(|&e| e == d).unwrap();
            m.push((s, x));
            s
        };
        for k in 0..16 {
            if c & (1 << k) != 0 {
                q[k].m ^= scatter6(x) * b as u64;
                if ty != 0 {
                    q[k].b[ty.trailing_zeros() as usize] ^= b as u64
                }
            }
        }
    }
    m.sort_unstable();
    let mut ps = Vec::new();
    forced9(n, &m, &mut ps);
    let mut gs = Live9::new();
    for &p in &ps {
        let mut g = Graph7::new();
        for &d in &free {
            g.cap[d] += 1
        }
        for &(s, x) in &m {
            g.cap[x ^ image9(p, s, n)] += 1;
        }
        assert_eq!(g.cap[0] as usize, n);
        g.cap[0] = 0;
        for i in 1..64 {
            for j in i + 1..64 {
                g.add(i, j, g.cap[i] + g.cap[j] + g.cap[i ^ j]);
            }
        }
        let u = point(&q, n, p);
        for a in 1..64 {
            if g.cap[a] > 0 {
                assert!(cap9(&sl7(u.map(|v| sub_line(v, a))), 22 - n, 1) >= g.cap[a]);
            }
        }
        let mut fuel = 10000;
        assert!(!small9(&u, &ranks9(&u), 22 - n).test(&g, 22 - n, &mut fuel) && fuel > 0);
        gs.insert(p, g);
    }
    let e = vec![0; 1 << (6 * n)];
    let f = frames9(n);
    assert_eq!(f.len(), if n == 2 { 3 } else { 28 });
    let check = Pivot9 {
        n,
        r: diag9(&q, n),
        gs: &gs,
        extra: &e,
    };
    for &p in &ps {
        assert_eq!(check.possible(p, &f, 100000), (true, false));
    }
    assert!(check.list(ps[0], &f, 200000, 1000).unwrap().contains(&m));
    assert!(check.list(ps[0], &f, 0, 1000).is_none());
    let h = rest9(&gs, n, &m).unwrap();
    assert_eq!(support9(n, &m, &h, &filters9(&q, n), 10000).0, 2);
    println!(
        "PASS planted 22-term common support, {n} axes and {} true projections.",
        ps.len()
    );
}
fn controls9() {
    let reference: Vec<_> = CANON_C32_TERMS
        .iter()
        .map(|&(a, b, c)| [a as u32, b as u32, c as u32])
        .collect();
    assert!(tensor_f2::TensorF2::symmetric(4).verified(&reference));
    positive9(&[0, 1, 2, 3, 4, 5, 6], 2);
    positive9(&[0, 1, 2, 4, 5, 8, 9], 3);
    let ss = shifts(&[0, 1, 2, 4, 5, 8, 9]);
    // Independent enumeration at random-looking samples checks the line
    // bucket algorithm and its replication across equivalent projections.
    for d in [1, 11, 45, 63] {
        let line = direction3(&ss, d);
        for j in 0..18 {
            let i = (j * 13009 + 3157 * d) % 262144;
            let u = sl7(point(&ss, 3, i).map(|v| sub_line(v, d)));
            let brute = cap9(&u, 19, 1);
            if u.n == 15 {
                assert_eq!(line[i], brute);
            } else {
                assert_eq!(line[i], 19);
            }
        }
    }
}

// Seven releases leave at most 22 terms. Every pivot projection has
// 22-n available terms. The least feasible projection of any putative
// solution must appear in this screen. A budget exit is always open.
#[derive(Default, Debug)]
struct Counts9 {
    lines: usize,
    local: usize,
    cut: usize,
    live: usize,
    frames_cut: usize,
    model_cut: usize,
    models: usize,
    rejected: usize,
    exhausted: usize,
    open: usize,
    rest_cut: usize,
}
fn validate_witness9(ids: &[usize], terms: &[tensor_f2::Triple]) {
    let (fixed, _) = inputs();
    let mut t = [0; 16];
    assert!(terms.len() <= 22);
    for (i, &(a, b, c)) in fixed.iter().enumerate() {
        if !ids.contains(&i) {
            xor_term(&mut t, a, b, c)
        }
    }
    for &[a, b, c] in terms {
        assert!(a < 1024 && b < 1024 && c < 65536);
        xor_term(&mut t, a as u16, b as u16, c as u16)
    }
    assert_eq!(t, product());
}
fn exact9(ids: &[usize], ms: u64) -> &'static str {
    let mut t = tensor_f2::TensorF2::symmetric(4);
    let mut witness = String::new();
    for (i, &(a, b, c)) in inputs().0.iter().enumerate() {
        if !ids.contains(&i) {
            t.toggle([a as u32, b as u32, c as u32]);
            witness += &format!("{a} {b} {c}\n");
        }
    }
    match t.complete(22, ms, 16) {
        tensor_f2::Answer::Verified(v) => {
            validate_witness9(ids, &v);
            for [a, b, c] in v {
                witness += &format!("{a} {b} {c}\n");
            }
            let file = format!("witness-{}.txt", code8(ids));
            std::fs::write(&file, witness).unwrap();
            println!("WITNESS {file}");
            "witness"
        }
        // Keep a bare UNSAT report separate until independently checked.
        tensor_f2::Answer::Unsat => "unsat_review",
        tensor_f2::Answer::Unknown => "timeout",
    }
}
fn check9(ids: &[usize], n: usize, progress: [usize; 4], fixture: bool) -> Counts9 {
    let sl = as_shift(ids, n);
    assert_eq!(diag9(&sl, n)[0], 7);
    let mut counts = Counts9::default();
    let code = code8(ids);
    dashboard::stage(&format!("Projections {code}"), progress);
    let budget = if fixture {
        3000
    } else if n == 3 {
        80000
    } else {
        12000
    };
    let (lines, cut, mut gs) = projected9(&sl, n, budget);
    counts.lines = lines;
    counts.cut = cut;
    counts.local = gs.len();
    dashboard::stage(&format!("Pivot exchange {code}"), progress);
    let extra = extra9(n, &sl, &gs);
    let (_, limited) = exchange9(n, &sl, &mut gs, &extra, 50000);
    counts.live = gs.len();
    counts.frames_cut = limited;
    if gs.is_empty() {
        return counts;
    }
    let frames = frames9(n);
    let f = filters9(&sl, n);
    let check = Pivot9 {
        n,
        r: diag9(&sl, n),
        gs: &gs,
        extra: &extra,
    };
    let keys: Vec<_> = gs.keys().copied().collect();
    let index = std::sync::atomic::AtomicUsize::new(0);
    let dense = gs.len() > 512;
    dashboard::stage(&format!("Common support {code}"), progress);
    let mut jobs = std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                let check = &check;
                let frames = &frames;
                let keys = &keys;
                let index = &index;
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    let mut rows = vec![];
                    loop {
                        let k = index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= keys.len() {
                            break;
                        }
                        let p = keys[k];
                        let answer = if fixture && dense {
                            check.list(p, frames, 12, 4)
                        } else if dense {
                            check.list(p, frames, 4000, 48)
                        } else {
                            check.list(p, frames, 400_000, 2048)
                        };
                        rows.push((p, answer));
                    }
                    rows
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    jobs.sort_unstable_by_key(|x| x.0);
    let mut models = vec![];
    let mut incomplete = vec![];
    for (p, ans) in jobs {
        if let Some(set) = ans {
            if models.len() + set.len() <= 8192 {
                models.extend(set);
                continue;
            }
        }
        incomplete.push(p);
    }
    counts.model_cut = incomplete.len();
    if !incomplete.is_empty() {
        println!("RETAINED {code} incomplete pivot lists {incomplete:?}");
    }
    counts.models = models.len();
    let index = std::sync::atomic::AtomicUsize::new(0);
    let work = if models.len() > 1500 {
        150000
    } else if models.len() > 100 {
        1000000
    } else {
        6000000
    };
    let mut results = std::thread::scope(|s| {
        let hs: Vec<_> = (0..16)
            .map(|t| {
                let models = &models;
                let index = &index;
                let f = &f;
                let gs = &gs;
                s.spawn(move || {
                    nodus::sat_parallel::pin_current_thread(t);
                    let mut rows = vec![];
                    loop {
                        let i = index.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= models.len() {
                            break;
                        }
                        let m = &models[i];
                        let status = match rest9(gs, n, m) {
                            None => 3,
                            Some(g) => support9(n, m, &g, f, work).0,
                        };
                        rows.push((i, status));
                    }
                    rows
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    results.sort_unstable();
    for (i, status) in results {
        match status {
            0 => counts.exhausted += 1,
            1 | 2 => {
                counts.open += 1;
                counts.rest_cut += (status == 1) as usize;
                println!(
                    "RETAINED {code} {} {:?}",
                    if status == 1 { "budget" } else { "candidate" },
                    models[i]
                );
            }
            3 => counts.rejected += 1,
            _ => unreachable!(),
        }
    }
    assert_eq!(
        counts.models,
        counts.exhausted + counts.rejected + counts.open
    );
    counts
}
fn frontier9(progress: &mut [usize; 4], fixture: bool, only: Option<&str>) {
    let fixed = inputs().0;
    let mut total = 0;
    let mut excluded = 0;
    let mut orbits = 0;
    let mut closed = 0;
    let mut points = 0;
    let begin = std::time::Instant::now();
    println!("FAMILY\tcase\tprofile\tmasks\tprojections\tlines\tlocal\tlocal_cut\tlive\texchange_cut\tincomplete\tmodels\trejected\texhausted\topen\trest_cut\tstatus\tseconds");
    for shape in [vec![3, 4], vec![2, 2, 3]] {
        let n = shape.len();
        let cases = patterns(&fixed, &shape);
        let tag = if n == 2 { "3+4" } else { "2+2+3" };
        for (ids, w) in cases {
            let code = code8(&ids);
            if fixture && code != "0139bdf" && code != "0123456" {
                continue;
            }
            if only.is_some_and(|s| s != code) {
                continue;
            }
            let start = std::time::Instant::now();
            let c = check9(&ids, n, *progress, fixture);
            let pending = c.model_cut + c.open;
            let status = if pending == 0 {
                closed += 1;
                excluded += w;
                "excluded"
            } else {
                dashboard::stage(&format!("Nodus {code}"), *progress);
                exact9(&ids, if fixture { 200 } else { 20_000 })
            };
            orbits += 1;
            total += w;
            let amount = 1usize << (6 * n);
            points += amount;
            let line=format!("{code}\t{tag}\t{w}\t{amount}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{status}\t{:.3}",c.lines,c.local,c.cut,c.live,c.frames_cut,c.model_cut,c.models,c.rejected,c.exhausted,c.open,c.rest_cut,start.elapsed().as_secs_f64());
            println!("FAMILY\t{line}");
            if std::env::var_os("A2_RUN_ID").is_some() {
                let file = format!("results/{code}.tsv");
                let tmp = format!("{file}.tmp");
                std::fs::write(&tmp, format!("{line}\n")).unwrap();
                std::fs::rename(tmp, file).unwrap();
            }
            progress[0] += 1;
            progress[1] += if pending == 0 { w } else { 0 };
            progress[2] += c.models;
            progress[3] += if pending > 0 { w } else { 0 };
            dashboard::row(
                &format!("Checked {code}"),
                "running",
                *progress,
                Some((
                    &code,
                    [
                        w,
                        c.lines,
                        c.cut,
                        c.live,
                        c.models,
                        c.rejected,
                        c.exhausted,
                        c.open,
                        c.model_cut,
                    ],
                )),
            );
            if status == "witness" {
                println!("STOP verified length at most 31 at {code}");
                return;
            }
        }
    }
    assert!(orbits > 0);
    println!("FRONTIER CHECKED orbits={orbits} masks={total} projections={points} excluded_orbits={closed} excluded_masks={excluded} pending_orbits={} pending_masks={} seconds={:.2}",orbits-closed,total-excluded,begin.elapsed().as_secs_f64());
    if only.is_none() && !fixture {
        assert_eq!((orbits, total, points), (81, 1776, 20459520));
        if excluded == total {
            println!("LOCAL RESULT: fixing any nine designated triples requires length >=32.")
        } else {
            println!(
                "SEVEN excluded={} of 11440, unresolved={}. No unrestricted lower bound follows.",
                9664 + excluded,
                total - excluded
            );
        }
    }
}
