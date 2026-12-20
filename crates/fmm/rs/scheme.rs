//! Matrix multiplication formats and F2 schemes.
//!
//! Convention (identical to the ALENEX 2027 artifact of Medley et al., generalised to
//! rectangular formats): for `<m,n,p>` (A is m x n, B is n x p, C = AB is m x p) a scheme is a
//! list of rank-one terms `(a, b, c)` of bitmasks, with bit `i*n+j` of `a` the coefficient of
//! `A[i,j]`, bit `j*p+k` of `b` that of `B[j,k]`, and bit `i*p+k` of `c` that of `C[i,k]`.
//! The scheme is valid over F2 iff `sum_t a_t (x) b_t (x) c_t` equals the tensor with ones at
//! `(i*n+j, j*p+k, i*p+k)` for all i, j, k. (No transposition of C.)
//!
//! Each factor uses one `u128` per sign plane, for up to 128 coordinates per mode.
//! ZT validity is the exact integer Brent check. Text uses one hexadecimal mask per F2 factor
//! or one character per coordinate for signed rings.

use std::fmt;

/// Sign table of Cayley-Dickson octonion multiplication:
/// `e_i * e_j = OCTO_SIGN[i][j] * e_{i ^ j}` for `0 <= i, j < 8`
/// (matches Jain, arXiv:2608.16649, `OctoRank/Oct18Table.lean`).
pub const OCTO_SIGN: [[i32; 8]; 8] = [
    [1,  1,  1,  1,  1,  1,  1,  1],
    [1, -1,  1, -1,  1, -1, -1,  1],
    [1, -1, -1,  1,  1,  1, -1, -1],
    [1,  1, -1, -1,  1, -1,  1, -1],
    [1, -1, -1, -1, -1,  1,  1,  1],
    [1,  1, -1,  1, -1, -1, -1,  1],
    [1,  1,  1, -1, -1,  1, -1, -1],
    [1, -1,  1,  1, -1, -1,  1, -1],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    MatMul { m: usize, n: usize, p: usize },
    /// Cayley-Dickson octonion multiplication tensor `T_O` in `R^8 x R^8 x R^8`.
    Octonion,
    /// Upper-triangular `n x n` matrix product `U * V -> W` (`2 <= n <= 10`, dims `n(n+1)/2`).
    UpperTri(usize),
    /// Structured `n x n` product (`ug6`, `ul6`, `us6`, ...) or `X X^T` (`gt6`, `ut6`, ...), see `StructOp`.
    Struct(StructOp, usize),
    /// Rectangular structured sub-blocks (`ug4x8`, `ugl4x4`, `ggl4x4x4`, `pair3x3`, `kg6x3`, `sg6x3`, `wg6x3`), see `RectOp`.
    Rect(RectOp),
    /// Lie bracket `[K, K'] = K K' - K' K` on skew-symmetric `n x n` matrices `so_n` (`3 <= n <= 8`, dims `n(n-1)/2 <= 28`).
    LieBracket(usize),
}

/// Rectangular structured sub-tensors used for Serendipitous / coupled block constructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RectOp {
    /// `ug<m>x<p>`: `U_{m x m} * G_{m x p}` (dims: `m(m+1)/2`, `m*p`, `m*p`).
    UG { m: usize, p: usize },
    /// `ugl<m>x<p1>`: `U_{m x m} * [G_{m x p1} | L_{m x m}]` (dims: `m(m+1)/2`, `m*p1 + m(m+1)/2`, `m*(p1+m)`).
    UGL { m: usize, p1: usize },
    /// `ggl<m>x<k>x<p1>`: `G_{m x k} * [G_{k x p1} | L_{k x k}]` (dims: `m*k`, `k*p1 + k(k+1)/2`, `m*(p1+k)`).
    GGL { m: usize, k: usize, p1: usize },
    /// `ug<x><m>x<p1>` (`x` in `s, w, k`): `U_{m x m} * [G_{m x p1} | X_{m x m}]`.
    UGX { kind: Kind, m: usize, p1: usize },
    /// `gg<x><m>x<k>x<p1>` (`x` in `s, w, k`): `G_{m x k} * [G_{k x p1} | X_{k x k}]`.
    GGX { kind: Kind, m: usize, k: usize, p1: usize },
    /// `pair<m>x<p>`: `(A, [G1 | G2]) -> [A*G2 | A^T*G1]` where `A` is `m x m` and `G1, G2` are `m x p`.
    PairT { m: usize, p: usize },
    /// `kg<n>x<p>`, `sg<n>x<p>`, `wg<n>x<p>`: structured `n x n` matrix `X` (`K`, `S`, or `W`) times `n x p` general panel `G`.
    Panel { kind: Kind, n: usize, p: usize },
}

impl RectOp {
    pub fn dims(self) -> [usize; 3] {
        match self {
            RectOp::UG { m, p } => [m * (m + 1) / 2, m * p, m * p],
            RectOp::UGL { m, p1 } => [m * (m + 1) / 2, m * p1 + m * (m + 1) / 2, m * (p1 + m)],
            RectOp::GGL { m, k, p1 } => [m * k, k * p1 + k * (k + 1) / 2, m * (p1 + k)],
            RectOp::UGX { kind, m, p1 } => [m * (m + 1) / 2, m * p1 + kind.params(m), m * (p1 + m)],
            RectOp::GGX { kind, m, k, p1 } => [m * k, k * p1 + kind.params(k), m * (p1 + k)],
            RectOp::PairT { m, p } => [m * m, 2 * m * p, 2 * m * p],
            RectOp::Panel { kind, n, p } => [kind.params(n), n * p, n * p],
        }
    }

    pub fn entries(self) -> Vec<(usize, usize, usize, i32)> {
        let mut v = Vec::new();
        match self {
            RectOp::UG { m, p } => {
                for i in 0..m {
                    for j in i..m {
                        let a = ut_idx(m, i, j);
                        for k in 0..p {
                            v.push((a, j * p + k, i * p + k, 1));
                        }
                    }
                }
            }
            RectOp::UGL { m, p1 } => {
                let p_tot = p1 + m;
                let g_off = m * p1;
                for i in 0..m {
                    for j in i..m {
                        let a = ut_idx(m, i, j);
                        for col in 0..p1 {
                            v.push((a, j * p1 + col, i * p_tot + col, 1));
                        }
                        for col in 0..=j {
                            let b = g_off + ut_idx(m, col, j);
                            v.push((a, b, i * p_tot + p1 + col, 1));
                        }
                    }
                }
            }
            RectOp::GGL { m, k, p1 } => {
                let p_tot = p1 + k;
                let g_off = k * p1;
                for i in 0..m {
                    for j in 0..k {
                        let a = i * k + j;
                        for col in 0..p1 {
                            v.push((a, j * p1 + col, i * p_tot + col, 1));
                        }
                        for col in 0..=j {
                            let b = g_off + ut_idx(k, col, j);
                            v.push((a, b, i * p_tot + p1 + col, 1));
                        }
                    }
                }
            }
            RectOp::UGX { kind, m, p1 } => {
                let p_tot = p1 + m;
                let g_off = m * p1;
                for i in 0..m {
                    for j in i..m {
                        let a = ut_idx(m, i, j);
                        for col in 0..p1 {
                            v.push((a, j * p1 + col, i * p_tot + col, 1));
                        }
                        for col in 0..m {
                            if let Some((bx, sg)) = kind.pol(m, j, col) {
                                v.push((a, g_off + bx, i * p_tot + p1 + col, sg));
                            }
                        }
                    }
                }
            }
            RectOp::GGX { kind, m, k, p1 } => {
                let p_tot = p1 + k;
                let g_off = k * p1;
                for i in 0..m {
                    for j in 0..k {
                        let a = i * k + j;
                        for col in 0..p1 {
                            v.push((a, j * p1 + col, i * p_tot + col, 1));
                        }
                        for col in 0..k {
                            if let Some((bx, sg)) = kind.pol(k, j, col) {
                                v.push((a, g_off + bx, i * p_tot + p1 + col, sg));
                            }
                        }
                    }
                }
            }
            RectOp::PairT { m, p } => {
                let mp = m * p;
                for i in 0..m {
                    for j in 0..m {
                        let a = i * m + j;
                        for k in 0..p {
                            // First output block: (A * G2)[i, k] = sum_j A[i, j] * G2[j, k]
                            v.push((a, mp + j * p + k, i * p + k, 1));
                            // Second output block: (A^T * G1)[j, k] = sum_i A[i, j] * G1[i, k]
                            v.push((a, i * p + k, mp + j * p + k, 1));
                        }
                    }
                }
            }
            RectOp::Panel { kind, n, p } => {
                for i in 0..n {
                    for j in 0..n {
                        if let Some((a, sa)) = kind.pol(n, i, j) {
                            for k in 0..p {
                                v.push((a, j * p + k, i * p + k, sa));
                            }
                        }
                    }
                }
            }
        }
        v
    }

    pub fn entry(self, a: usize, b: usize, c: usize) -> i32 {
        let mut tot = 0;
        for (ea, eb, ec, sg) in self.entries() {
            if ea == a && eb == b && ec == c {
                tot += sg;
            }
        }
        tot
    }
}

/// Matrix structure codes of the ISSAC 2026 structured catalog (`khoruzhii/flip-cpd`, `generators.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// General matrix.
    G,
    /// Upper triangular (with diagonal).
    U,
    /// Lower triangular (with diagonal).
    L,
    /// Symmetric.
    S,
    /// Skew-symmetric (zero diagonal).
    K,
    /// Skew off the diagonal, independent diagonal.
    W,
}

impl Kind {
    fn from_char(c: char) -> Option<Kind> {
        Some(match c.to_ascii_lowercase() {
            'g' => Kind::G,
            'u' => Kind::U,
            'l' => Kind::L,
            's' => Kind::S,
            'k' => Kind::K,
            'w' => Kind::W,
            _ => return None,
        })
    }
    fn to_char(self) -> char {
        match self {
            Kind::G => 'g',
            Kind::U => 'u',
            Kind::L => 'l',
            Kind::S => 's',
            Kind::K => 'k',
            Kind::W => 'w',
        }
    }
    /// Number of parameters of an `n x n` matrix of this structure.
    pub fn params(self, n: usize) -> usize {
        match self {
            Kind::G => n * n,
            Kind::K => n * (n - 1) / 2,
            _ => n * (n + 1) / 2,
        }
    }
    /// Parameter index and sign of matrix entry `(r, c)` (`None` when the entry is structurally zero).
    pub fn pol(self, n: usize, r: usize, c: usize) -> Option<(usize, i32)> {
        let (lo, hi) = (r.min(c), r.max(c));
        match self {
            Kind::G => Some((r * n + c, 1)),
            Kind::U => (c >= r).then(|| (ut_idx(n, r, c), 1)),
            Kind::L => (c <= r).then(|| (ut_idx(n, lo, hi), 1)),
            Kind::S => Some((ut_idx(n, lo, hi), 1)),
            Kind::K => (r != c).then(|| (lo * (2 * n - lo - 1) / 2 + (hi - lo - 1), if r < c { 1 } else { -1 })),
            Kind::W => Some((ut_idx(n, lo, hi), if r <= c { 1 } else { -1 })),
        }
    }
}

/// Product operation: `Mul(a, b)` is `C = A B` with a general `n x n` result, `T(x)` is the packed
/// symmetric `C = X X^T` (upper triangle, `n(n+1)/2` outputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StructOp {
    Mul(Kind, Kind),
    T(Kind),
}

impl StructOp {
    fn name(self) -> String {
        match self {
            StructOp::Mul(a, b) => format!("{}{}", a.to_char(), b.to_char()),
            StructOp::T(x) => format!("{}t", x.to_char()),
        }
    }

    pub fn dims(self, n: usize) -> [usize; 3] {
        match self {
            StructOp::Mul(a, b) => [a.params(n), b.params(n), n * n],
            StructOp::T(x) => [x.params(n), x.params(n), n * (n + 1) / 2],
        }
    }

    /// All nonzero tensor entries `(alpha, beta, gamma, sign)`; every entry occurs exactly once.
    pub fn entries(self, n: usize) -> Vec<(usize, usize, usize, i32)> {
        let mut v = Vec::new();
        match self {
            StructOp::Mul(ka, kb) => {
                for i in 0..n {
                    for j in 0..n {
                        let Some((a, sa)) = ka.pol(n, i, j) else { continue };
                        for k in 0..n {
                            if let Some((b, sb)) = kb.pol(n, j, k) {
                                v.push((a, b, i * n + k, sa * sb));
                            }
                        }
                    }
                }
            }
            StructOp::T(kx) => {
                for i in 0..n {
                    for k in i..n {
                        for j in 0..n {
                            if let (Some((a, sa)), Some((b, sb))) = (kx.pol(n, i, j), kx.pol(n, k, j)) {
                                v.push((a, b, ut_idx(n, i, k), sa * sb));
                            }
                        }
                    }
                }
            }
        }
        v
    }

    fn entry(self, n: usize, a: usize, b: usize, c: usize) -> i32 {
        let mut tot = 0;
        match self {
            StructOp::Mul(ka, kb) => {
                let (i, k) = (c / n, c % n);
                for j in 0..n {
                    if let (Some((x, sx)), Some((y, sy))) = (ka.pol(n, i, j), kb.pol(n, j, k)) {
                        if x == a && y == b {
                            tot += sx * sy;
                        }
                    }
                }
            }
            StructOp::T(kx) => {
                let (i, k) = ut_pair(n, c);
                for j in 0..n {
                    if let (Some((x, sx)), Some((y, sy))) = (kx.pol(n, i, j), kx.pol(n, k, j)) {
                        if x == a && y == b {
                            tot += sx * sy;
                        }
                    }
                }
            }
        }
        tot
    }
}

/// Row-major index of `(i, j)` (`0 <= i <= j < n`) in the upper triangle of an `n x n` matrix.
#[inline]
pub fn ut_idx(n: usize, i: usize, j: usize) -> usize {
    debug_assert!(i <= j && j < n);
    i * n - i * (i.saturating_sub(1)) / 2 + (j - i)
}

/// Inverse of `ut_idx`: returns `(i, j)` with `0 <= i <= j < n`.
#[inline]
pub fn ut_pair(n: usize, mut idx: usize) -> (usize, usize) {
    for i in 0..n {
        let len = n - i;
        if idx < len {
            return (i, i + idx);
        }
        idx -= len;
    }
    unreachable!("upper-triangular index out of range")
}

/// Nonzero tensor entries `(a, b, c, sign)` for the Lie bracket `[K, K'] = K K' - K' K` on `so_n`.
pub fn lie_entries(n: usize) -> Vec<(usize, usize, usize, i32)> {
    let mut v = Vec::new();
    for i in 0..n {
        for k in (i + 1)..n {
            let (c, _) = Kind::K.pol(n, i, k).unwrap();
            for j in 0..n {
                if j == i || j == k {
                    continue;
                }
                let (a1, sa1) = Kind::K.pol(n, i, j).unwrap();
                let (b1, sb1) = Kind::K.pol(n, j, k).unwrap();
                // (K K')_{i,k} term: K_{i,j} K'_{j,k}
                v.push((a1, b1, c, sa1 * sb1));
                // -(K' K)_{i,k} term: -K'_{i,j} K_{j,k} = -(K_{j,k} K'_{i,j})
                v.push((b1, a1, c, -(sa1 * sb1)));
            }
        }
    }
    v
}

/// Inverse of `Kind::K` parameter index: returns `(i, j)` with `0 <= i < j < n`.
#[inline]
pub fn skew_pair(n: usize, mut idx: usize) -> (usize, usize) {
    for i in 0..n {
        let len = n - 1 - i;
        if idx < len {
            return (i, i + 1 + idx);
        }
        idx -= len;
    }
    unreachable!("skew-symmetric index out of range")
}

impl Format {
    pub fn new(m: usize, n: usize, p: usize) -> Result<Self, String> {
        let f = Format::MatMul { m, n, p };
        if m == 0 || n == 0 || p == 0 {
            return Err(format!("format {f} has a zero dimension"));
        }
        if [(m, n), (n, p), (m, p)].iter().any(|&(a, b)| a > 128 / b) {
            return Err(format!("format {f}: each matrix must have at most 128 entries (u128 masks)"));
        }
        Ok(f)
    }

    /// Parses `MxNxP` (also accepts `M,N,P` and `<M,N,P>`), `oct`/`octonion`, `uuN`, `lieN`, or rect/struct formats.
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim().trim_start_matches('<').trim_end_matches('>');
        if t.eq_ignore_ascii_case("oct") || t.eq_ignore_ascii_case("octonion") {
            return Ok(Format::Octonion);
        }
        if let Some(rest) = t.strip_prefix("lie").or_else(|| t.strip_prefix("LIE")) {
            let n: usize = rest.parse().map_err(|e| format!("bad format {s:?}: {e}"))?;
            if !(3..=11).contains(&n) {
                return Err(format!("bad format {s:?}: lieN requires 3 <= N <= 11 (<= 55 entries)"));
            }
            return Ok(Format::LieBracket(n));
        }
        if let Some(rest) = t.strip_prefix("uu").or_else(|| t.strip_prefix("UU")) {
            let n: usize = rest.parse().map_err(|e| format!("bad format {s:?}: {e}"))?;
            if !(2..=10).contains(&n) {
                return Err(format!("bad format {s:?}: uuN requires 2 <= N <= 10 (<= 55 entries)"));
            }
            return Ok(Format::UpperTri(n));
        }
        if let Some(f) = Self::parse_rect(t) {
            return f;
        }
        if let Some(f) = Self::parse_struct(t) {
            return f;
        }
        let v: Vec<usize> = t
            .split(['x', ','])
            .map(|x| x.trim().parse::<usize>().map_err(|e| format!("bad format {s:?}: {e}")))
            .collect::<Result<_, _>>()?;
        if v.len() != 3 {
            return Err(format!("bad format {s:?}: expected MxNxP, oct, lieN or uuN"));
        }
        Format::new(v[0], v[1], v[2])
    }

    /// Rectangular structured formats: `ug<m>x<p>`, `ugl<m>x<p1>`, `ggl<m>x<k>x<p1>`,
    /// `ug(s|w|k)<m>x<p1>`, `gg(s|w|k)<m>x<k>x<p1>`, `pair<m>x<p>`, `kg<n>x<p>`, `sg<n>x<p>`, `wg<n>x<p>`.
    fn parse_rect(t: &str) -> Option<Result<Self, String>> {
        let low = t.to_ascii_lowercase();
        let op = if let Some(rest) = low.strip_prefix("ugl") {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 2 {
                return None;
            }
            let (m, p1) = (parts[0].parse::<usize>().ok()?, parts[1].parse::<usize>().ok()?);
            if m == 0 || p1 == 0 {
                return Some(Err(format!("bad format {t:?}: dimensions must be > 0")));
            }
            RectOp::UGL { m, p1 }
        } else if let Some((kind, rest)) = low
            .strip_prefix("ugs")
            .map(|r| (Kind::S, r))
            .or_else(|| low.strip_prefix("ugw").map(|r| (Kind::W, r)))
            .or_else(|| low.strip_prefix("ugk").map(|r| (Kind::K, r)))
        {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 2 {
                return None;
            }
            let (m, p1) = (parts[0].parse::<usize>().ok()?, parts[1].parse::<usize>().ok()?);
            if m == 0 || p1 == 0 || (kind == Kind::K && m < 2) {
                return Some(Err(format!("bad format {t:?}: invalid dimensions")));
            }
            RectOp::UGX { kind, m, p1 }
        } else if let Some(rest) = low.strip_prefix("ggl") {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 3 {
                return None;
            }
            let (m, k, p1) = (
                parts[0].parse::<usize>().ok()?,
                parts[1].parse::<usize>().ok()?,
                parts[2].parse::<usize>().ok()?,
            );
            if m == 0 || k == 0 || p1 == 0 {
                return Some(Err(format!("bad format {t:?}: dimensions must be > 0")));
            }
            RectOp::GGL { m, k, p1 }
        } else if let Some((kind, rest)) = low
            .strip_prefix("ggs")
            .map(|r| (Kind::S, r))
            .or_else(|| low.strip_prefix("ggw").map(|r| (Kind::W, r)))
            .or_else(|| low.strip_prefix("ggk").map(|r| (Kind::K, r)))
        {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 3 {
                return None;
            }
            let (m, k, p1) = (
                parts[0].parse::<usize>().ok()?,
                parts[1].parse::<usize>().ok()?,
                parts[2].parse::<usize>().ok()?,
            );
            if m == 0 || k == 0 || p1 == 0 || (kind == Kind::K && k < 2) {
                return Some(Err(format!("bad format {t:?}: invalid dimensions")));
            }
            RectOp::GGX { kind, m, k, p1 }
        } else if let Some(rest) = low.strip_prefix("ug") {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 2 {
                return None;
            }
            let (m, p) = (parts[0].parse::<usize>().ok()?, parts[1].parse::<usize>().ok()?);
            if m == 0 || p == 0 {
                return Some(Err(format!("bad format {t:?}: dimensions must be > 0")));
            }
            RectOp::UG { m, p }
        } else if let Some(rest) = low.strip_prefix("pair") {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 2 {
                return None;
            }
            let (m, p) = (parts[0].parse::<usize>().ok()?, parts[1].parse::<usize>().ok()?);
            if m == 0 || p == 0 {
                return Some(Err(format!("bad format {t:?}: dimensions must be > 0")));
            }
            RectOp::PairT { m, p }
        } else if let Some((kind, rest)) = low
            .strip_prefix("kg")
            .map(|r| (Kind::K, r))
            .or_else(|| low.strip_prefix("sg").map(|r| (Kind::S, r)))
            .or_else(|| low.strip_prefix("wg").map(|r| (Kind::W, r)))
        {
            let parts: Vec<&str> = rest.split('x').collect();
            if parts.len() != 2 {
                return None;
            }
            let (n, p) = (parts[0].parse::<usize>().ok()?, parts[1].parse::<usize>().ok()?);
            if n < 2 || p == 0 {
                return Some(Err(format!("bad format {t:?}: requires n >= 2 and p >= 1")));
            }
            RectOp::Panel { kind, n, p }
        } else {
            return None;
        };
        if op.dims().iter().any(|&d| d > 128) {
            return Some(Err(format!("bad format {t:?}: a mode has more than 128 entries (u128 masks)")));
        }
        Some(Ok(Format::Rect(op)))
    }

    /// `<op><n>` with a two-letter op (`ug`, `ul`, `us`, `sg`, `ss`, `gt`, `ut`, ...) and `2 <= n <= 8`.
    /// Returns `None` when the text is not of this form (`uu`/`gg` map to `UpperTri`/`MatMul`).
    fn parse_struct(t: &str) -> Option<Result<Self, String>> {
        let mut ch = t.chars();
        let (c0, c1) = (ch.next()?, ch.next()?);
        let rest = ch.as_str();
        let n: usize = rest.parse().ok()?;
        let k0 = Kind::from_char(c0)?;
        let op = if c1.eq_ignore_ascii_case(&'t') {
            StructOp::T(k0)
        } else {
            StructOp::Mul(k0, Kind::from_char(c1)?)
        };
        if !(2..=10).contains(&n) {
            return Some(Err(format!("bad format {t:?}: structured formats require 2 <= n <= 10")));
        }
        match op {
            StructOp::Mul(Kind::U, Kind::U) => return Some(Ok(Format::UpperTri(n))),
            StructOp::Mul(Kind::G, Kind::G) => return Some(Format::new(n, n, n)),
            _ => {}
        }
        if op.dims(n).iter().any(|&d| d > 128) {
            return Some(Err(format!("bad format {t:?}: a mode has more than 128 entries (u128 masks)")));
        }
        Some(Ok(Format::Struct(op, n)))
    }

    /// Number of entries in each of the three modes.
    pub fn dims(&self) -> [usize; 3] {
        match *self {
            Format::MatMul { m, n, p } => [m * n, n * p, m * p],
            Format::Octonion => [8, 8, 8],
            Format::UpperTri(n) => {
                let d = n * (n + 1) / 2;
                [d, d, d]
            }
            Format::Struct(op, n) => op.dims(n),
            Format::Rect(op) => op.dims(),
            Format::LieBracket(n) => {
                let d = n * (n - 1) / 2;
                [d, d, d]
            }
        }
    }

    pub fn masks(&self) -> Term {
        self.dims().map(|d| u128::MAX >> (128 - d))
    }

    pub fn naive_rank(&self) -> usize {
        match *self {
            Format::MatMul { m, n, p } => m * n * p,
            Format::Octonion => 64,
            Format::UpperTri(n) => n * (n + 1) * (n + 2) / 6,
            Format::Struct(op, n) => op.entries(n).len(),
            Format::Rect(op) => op.entries().len(),
            Format::LieBracket(n) => n * (n - 1) * (n - 2),
        }
    }

    /// Exact integer target tensor entry at `(a, b, c)`.
    pub fn target_entry(&self, a: usize, b: usize, c: usize) -> i32 {
        match *self {
            Format::MatMul { n, p, .. } => {
                let (i, j) = (a / n, a % n);
                let (j2, k) = (b / p, b % p);
                let (i2, k2) = (c / p, c % p);
                (i == i2 && j == j2 && k == k2) as i32
            }
            Format::Octonion => {
                if (a ^ b) == c { OCTO_SIGN[a][b] } else { 0 }
            }
            Format::UpperTri(n) => {
                let (i, j) = ut_pair(n, a);
                let (j2, k) = ut_pair(n, b);
                let (i2, k2) = ut_pair(n, c);
                (i == i2 && j == j2 && k == k2) as i32
            }
            Format::Struct(op, n) => op.entry(n, a, b, c),
            Format::Rect(op) => op.entry(a, b, c),
            Format::LieBracket(n) => {
                let mut tot = 0;
                for (ea, eb, ec, sg) in lie_entries(n) {
                    if ea == a && eb == b && ec == c {
                        tot += sg;
                    }
                }
                tot
            }
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Format::MatMul { m, n, p } => write!(f, "{m}x{n}x{p}"),
            Format::Octonion => write!(f, "oct"),
            Format::UpperTri(n) => write!(f, "uu{n}"),
            Format::Struct(op, n) => write!(f, "{}{n}", op.name()),
            Format::Rect(op) => match op {
                RectOp::UG { m, p } => write!(f, "ug{m}x{p}"),
                RectOp::UGL { m, p1 } => write!(f, "ugl{m}x{p1}"),
                RectOp::GGL { m, k, p1 } => write!(f, "ggl{m}x{k}x{p1}"),
                RectOp::UGX { kind, m, p1 } => write!(f, "ug{}{m}x{p1}", kind.to_char()),
                RectOp::GGX { kind, m, k, p1 } => write!(f, "gg{}{m}x{k}x{p1}", kind.to_char()),
                RectOp::PairT { m, p } => write!(f, "pair{m}x{p}"),
                RectOp::Panel { kind, n, p } => write!(f, "{}g{n}x{p}", kind.to_char()),
            },
            Format::LieBracket(n) => write!(f, "lie{n}"),
        }
    }
}

pub type Term = [u128; 3];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Ring {
    /// Coefficients mod 2 (one bit per entry).
    #[default]
    F2,
    /// Coefficients in {-1,0,1}, validity over Z (packed `pos | neg << 32`).
    ZT,
    /// Coefficients mod 3 (`{-1,0,1} mod 3`, packed `pos | neg << 32`).
    F3,
    /// Coefficients mod 5 in balanced form `{-2,-1,0,1,2}` (D003): `pos`/`neg` sign masks plus the
    /// `two` mask of entries with absolute value 2.
    F5,
}

impl Ring {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_uppercase().as_str() {
            "F2" | "GF2" | "Z2" => Ok(Ring::F2),
            "ZT" | "Z_T" | "TERNARY" => Ok(Ring::ZT),
            "F3" | "GF3" | "Z3" => Ok(Ring::F3),
            "F5" | "GF5" | "Z5" => Ok(Ring::F5),
            _ => Err(format!("unknown ring {s:?} (F2, ZT, F3 or F5)")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Ring::F2 => "F2",
            Ring::ZT => "ZT",
            Ring::F3 => "F3",
            Ring::F5 => "F5",
        }
    }
    pub fn is_signed(self) -> bool {
        matches!(self, Ring::ZT | Ring::F3 | Ring::F5)
    }
    /// Modulus of the Brent equations (0 = exact over Z).
    pub fn modulus(self) -> i32 {
        match self {
            Ring::F2 => 2,
            Ring::ZT => 0,
            Ring::F3 => 3,
            Ring::F5 => 5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scheme {
    pub fmt: Format,
    pub ring: Ring,
    /// For `Ring::F2`: entry bitmasks. For `Ring::ZT` / `Ring::F3`: `+1` entry bitmasks.
    pub terms: Vec<Term>,
    /// Empty for `Ring::F2`. For `Ring::ZT` / `Ring::F3`: `-1` entry bitmasks (same length as `terms`).
    /// For `Ring::F5`: entries < 0.
    pub neg: Vec<Term>,
    /// Only for `Ring::F5` (else empty): entries with absolute value 2 (a subset of `terms | neg`).
    pub two: Vec<Term>,
}

impl Scheme {
    /// `two` mask of term t (all zero when `two` is empty).
    #[inline]
    pub fn two_at(&self, t: usize) -> Term {
        self.two.get(t).copied().unwrap_or([0; 3])
    }
}

/// Signed ternary factor helpers (up to 128 entries per mode: separate `pos` and `neg` u128 masks).
pub mod zt {
    /// Coefficient at entry i (-1, 0 or 1).
    #[inline]
    pub fn coef(p: u128, n: u128, i: usize) -> i32 {
        ((p >> i) & 1) as i32 - ((n >> i) & 1) as i32
    }
    pub fn to_string(p: u128, n: u128, len: usize) -> String {
        (0..len).map(|i| match coef(p, n, i) { 1 => '+', -1 => '-', _ => '0' }).collect()
    }
    /// F5 coefficient (-2..2) at entry i from sign masks and the |x| = 2 mask.
    #[inline]
    pub fn coef5(p: u128, n: u128, t: u128, i: usize) -> i32 {
        coef(p, n, i) * (1 + ((t >> i) & 1) as i32)
    }
    /// F5 text: `+`/`-` = +-1, `P`/`M` = +-2, `0`.
    pub fn to_string5(p: u128, n: u128, t: u128, len: usize) -> String {
        (0..len).map(|i| match coef5(p, n, t, i) { 1 => '+', -1 => '-', 2 => 'P', -2 => 'M', _ => '0' }).collect()
    }
    pub fn from_str5(s: &str) -> Option<(u128, u128, u128)> {
        let (mut p, mut n, mut t) = (0u128, 0u128, 0u128);
        for (i, ch) in s.chars().enumerate() {
            if i >= 128 {
                return None;
            }
            match ch {
                '+' => p |= 1u128 << i,
                '-' => n |= 1u128 << i,
                'P' => { p |= 1u128 << i; t |= 1u128 << i; }
                'M' => { n |= 1u128 << i; t |= 1u128 << i; }
                '0' => {}
                _ => return None,
            }
        }
        Some((p, n, t))
    }
    pub fn from_str(s: &str) -> Option<(u128, u128)> {
        let (mut p, mut n) = (0u128, 0u128);
        for (i, ch) in s.chars().enumerate() {
            if i >= 128 {
                return None;
            }
            match ch {
                '+' => p |= 1u128 << i,
                '-' => n |= 1u128 << i,
                '0' => {}
                _ => return None,
            }
        }
        Some((p, n))
    }
}

fn bits(mut x: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if x == 0 {
            None
        } else {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            Some(b)
        }
    })
}

impl Scheme {
    /// The standard algorithm over F2.
    pub fn naive(fmt: Format) -> Self {
        Self::naive_in(fmt, Ring::F2)
    }

    /// The standard algorithm: one term per nonzero tensor entry.
    pub fn naive_in(fmt: Format, ring: Ring) -> Self {
        let mut terms = Vec::with_capacity(fmt.naive_rank());
        let mut neg = if ring.is_signed() { Vec::with_capacity(fmt.naive_rank()) } else { Vec::new() };
        match fmt {
            Format::MatMul { m, n, p } => {
                for i in 0..m {
                    for j in 0..n {
                        for k in 0..p {
                            terms.push([1u128 << (i * n + j), 1u128 << (j * p + k), 1u128 << (i * p + k)]);
                            if ring.is_signed() {
                                neg.push([0, 0, 0]);
                            }
                        }
                    }
                }
            }
            Format::Octonion => {
                for i in 0..8 {
                    for j in 0..8 {
                        let k = i ^ j;
                        if ring.is_signed() {
                            if OCTO_SIGN[i][j] > 0 {
                                terms.push([1u128 << i, 1u128 << j, 1u128 << k]);
                                neg.push([0, 0, 0]);
                            } else {
                                terms.push([1u128 << i, 1u128 << j, 0]);
                                neg.push([0, 0, 1u128 << k]);
                            }
                        } else {
                            terms.push([1u128 << i, 1u128 << j, 1u128 << k]);
                        }
                    }
                }
            }
            Format::UpperTri(n) => {
                for i in 0..n {
                    for j in i..n {
                        for k in j..n {
                            terms.push([1u128 << ut_idx(n, i, j), 1u128 << ut_idx(n, j, k), 1u128 << ut_idx(n, i, k)]);
                            if ring.is_signed() {
                                neg.push([0, 0, 0]);
                            }
                        }
                    }
                }
            }
            Format::Struct(op, n) => {
                for (a, b, c, sg) in op.entries(n) {
                    if ring.is_signed() {
                        if sg > 0 {
                            terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                            neg.push([0, 0, 0]);
                        } else {
                            terms.push([1u128 << a, 1u128 << b, 0]);
                            neg.push([0, 0, 1u128 << c]);
                        }
                    } else {
                        terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                    }
                }
            }
            Format::Rect(op) => {
                for (a, b, c, sg) in op.entries() {
                    if ring.is_signed() {
                        if sg > 0 {
                            terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                            neg.push([0, 0, 0]);
                        } else {
                            terms.push([1u128 << a, 1u128 << b, 0]);
                            neg.push([0, 0, 1u128 << c]);
                        }
                    } else {
                        terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                    }
                }
            }
            Format::LieBracket(n) => {
                for (a, b, c, sg) in lie_entries(n) {
                    if ring.is_signed() {
                        if sg > 0 {
                            terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                            neg.push([0, 0, 0]);
                        } else {
                            terms.push([1u128 << a, 1u128 << b, 0]);
                            neg.push([0, 0, 1u128 << c]);
                        }
                    } else {
                        terms.push([1u128 << a, 1u128 << b, 1u128 << c]);
                    }
                }
            }
        }
        let two = if ring == Ring::F5 { vec![[0u128; 3]; terms.len()] } else { Vec::new() };
        Scheme { fmt, ring, terms, neg, two }
    }

    pub fn rank(&self) -> usize {
        self.terms.len()
    }

    /// Number of tensor entries (over F2) where the scheme differs from the target tensor.
    /// Zero means the Brent equations hold mod 2.
    pub fn residual(&self) -> usize {
        let [da, db, _] = self.fmt.dims();
        // t[a * db + b] = mask over C-indices
        let mut t = vec![0u128; da * db];
        for &[a, b, c] in &self.terms {
            for ia in bits(a) {
                for ib in bits(b) {
                    t[ia * db + ib] ^= c;
                }
            }
        }
        match self.fmt {
            Format::MatMul { m, n, p } => {
                for i in 0..m {
                    for j in 0..n {
                        for k in 0..p {
                            t[(i * n + j) * db + j * p + k] ^= 1u128 << (i * p + k);
                        }
                    }
                }
            }
            Format::Octonion => {
                for i in 0..8 {
                    for j in 0..8 {
                        t[i * db + j] ^= 1u128 << (i ^ j);
                    }
                }
            }
            Format::UpperTri(n) => {
                for i in 0..n {
                    for j in i..n {
                        for k in j..n {
                            t[ut_idx(n, i, j) * db + ut_idx(n, j, k)] ^= 1u128 << ut_idx(n, i, k);
                        }
                    }
                }
            }
            Format::Struct(op, n) => {
                for (ia, ib, ic, _) in op.entries(n) {
                    t[ia * db + ib] ^= 1u128 << ic;
                }
            }
            Format::Rect(op) => {
                for (ia, ib, ic, _) in op.entries() {
                    t[ia * db + ib] ^= 1u128 << ic;
                }
            }
            Format::LieBracket(n) => {
                for (ia, ib, ic, _) in lie_entries(n) {
                    t[ia * db + ib] ^= 1u128 << ic;
                }
            }
        }
        t.iter().map(|x| x.count_ones() as usize).sum()
    }

    /// Number of tensor entries where a signed (ZT, F3 or F5) scheme differs from the target tensor
    /// over Z (`mod3 = false`) or mod 3 (`mod3 = true`; mod 5 for `Ring::F5`).
    pub fn residual_signed(&self, mod3: bool) -> usize {
        let [da, db, dc] = self.fmt.dims();
        let mut t = vec![0i32; da * db * dc];
        for (k, (&[pa, pb, pc], &[na, nb, nc])) in self.terms.iter().zip(&self.neg).enumerate() {
            let [ta, tb, tc] = self.two_at(k);
            for ia in bits(pa | na) {
                let ca = zt::coef5(pa, na, ta, ia);
                for ib in bits(pb | nb) {
                    let cab = ca * zt::coef5(pb, nb, tb, ib);
                    let row = (ia * db + ib) * dc;
                    for ic in bits(pc | nc) {
                        t[row + ic] += cab * zt::coef5(pc, nc, tc, ic);
                    }
                }
            }
        }
        match self.fmt {
            Format::MatMul { m, n, p } => {
                for i in 0..m {
                    for j in 0..n {
                        for k in 0..p {
                            t[((i * n + j) * db + j * p + k) * dc + i * p + k] -= 1;
                        }
                    }
                }
            }
            Format::Octonion => {
                for i in 0..8 {
                    for j in 0..8 {
                        t[(i * db + j) * dc + (i ^ j)] -= OCTO_SIGN[i][j];
                    }
                }
            }
            Format::UpperTri(n) => {
                for i in 0..n {
                    for j in i..n {
                        for k in j..n {
                            t[(ut_idx(n, i, j) * db + ut_idx(n, j, k)) * dc + ut_idx(n, i, k)] -= 1;
                        }
                    }
                }
            }
            Format::Struct(op, n) => {
                for (ia, ib, ic, sg) in op.entries(n) {
                    t[(ia * db + ib) * dc + ic] -= sg;
                }
            }
            Format::Rect(op) => {
                for (ia, ib, ic, sg) in op.entries() {
                    t[(ia * db + ib) * dc + ic] -= sg;
                }
            }
            Format::LieBracket(n) => {
                for (ia, ib, ic, sg) in lie_entries(n) {
                    t[(ia * db + ib) * dc + ic] -= sg;
                }
            }
        }
        if mod3 {
            let m = if self.ring == Ring::F5 { 5 } else { 3 };
            t.iter().filter(|&&x| x.rem_euclid(m) != 0).count()
        } else {
            t.iter().filter(|&&x| x != 0).count()
        }
    }

    /// Number of tensor entries where the ZT scheme differs from the target tensor over Z.
    pub fn residual_z(&self) -> usize {
        self.residual_signed(false)
    }

    /// Full structural and Brent-equation check (over F2, mod 3 for F3, or exact Z for ZT).
    pub fn verify(&self) -> Result<(), String> {
        if self.ring.is_signed() {
            if self.neg.len() != self.terms.len() {
                return Err(format!("signed scheme neg length {} != terms length {}", self.neg.len(), self.terms.len()));
            }
            let masks = self.fmt.masks();
            if self.ring == Ring::F5 && self.two.len() != self.terms.len() {
                return Err(format!("F5 scheme two length {} != terms length {}", self.two.len(), self.terms.len()));
            }
            if self.ring != Ring::F5 && !self.two.is_empty() {
                return Err("non-F5 scheme with |x| = 2 masks".into());
            }
            for (t, (pos, neg)) in self.terms.iter().zip(&self.neg).enumerate() {
                let tw = self.two_at(t);
                for d in 0..3 {
                    let (p, n) = (pos[d], neg[d]);
                    if p | n == 0 {
                        return Err(format!("term {t} has a zero factor"));
                    }
                    if p & n != 0 || (p | n) & !masks[d] != 0 || tw[d] & !(p | n) != 0 {
                        return Err(format!("term {t} mode {d}: malformed signed factor"));
                    }
                }
            }
            let r = self.residual_signed(matches!(self.ring, Ring::F3 | Ring::F5));
            if r != 0 {
                let dom = match self.ring { Ring::F3 => "mod 3", Ring::F5 => "mod 5", _ => "over Z" };
                return Err(format!("Brent equations fail {dom} at {r} tensor entries"));
            }
            return Ok(());
        }
        let masks = self.fmt.masks();
        for (t, term) in self.terms.iter().enumerate() {
            for d in 0..3 {
                if term[d] == 0 {
                    return Err(format!("term {t} has a zero factor"));
                }
                if term[d] & !masks[d] != 0 {
                    return Err(format!("term {t} has bits outside the {} format", self.fmt));
                }
            }
        }
        let r = self.residual();
        if r != 0 {
            return Err(format!("Brent equations fail mod 2 at {r} tensor entries"));
        }
        Ok(())
    }

    /// Parses the artifact text format (F2: hex masks) or the ZT form (strings over {+,-,0}).
    /// Comment lines are ignored except `shape=` and `field=`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut fmt = None;
        let mut ring = Ring::F2;
        let mut terms = Vec::new();
        let mut neg = Vec::new();
        let mut two = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let l = line.trim().trim_start_matches('#').trim();
            if let Some(s) = l.strip_prefix("shape=") {
                fmt = Some(Format::parse(s)?);
                continue;
            }
            if let Some(s) = l.strip_prefix("field=") {
                ring = Ring::parse(s.trim())?;
                continue;
            }
            if line.trim_start().starts_with('#') || l.is_empty() {
                continue;
            }
            let Some((_, rest)) = l.split_once(':') else {
                return Err(format!("line {}: expected `idx: hexA hexB hexC`", ln + 1));
            };
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() != 3 {
                return Err(format!("line {}: expected three factors", ln + 1));
            }
            match ring {
                Ring::F2 => {
                    let mut t = [0u128; 3];
                    for (d, h) in parts.iter().enumerate() {
                        t[d] = u128::from_str_radix(h, 16).map_err(|e| format!("line {}: {e}", ln + 1))?;
                    }
                    terms.push(t);
                }
                Ring::ZT | Ring::F3 => {
                    let (mut tp, mut tn) = ([0u128; 3], [0u128; 3]);
                    for (d, h) in parts.iter().enumerate() {
                        let (p, n) = zt::from_str(h).ok_or(format!("line {}: bad signed factor {h:?}", ln + 1))?;
                        tp[d] = p;
                        tn[d] = n;
                    }
                    terms.push(tp);
                    neg.push(tn);
                }
                Ring::F5 => {
                    let (mut tp, mut tn, mut tt) = ([0u128; 3], [0u128; 3], [0u128; 3]);
                    for (d, h) in parts.iter().enumerate() {
                        let (p, n, t) = zt::from_str5(h).ok_or(format!("line {}: bad F5 factor {h:?}", ln + 1))?;
                        tp[d] = p;
                        tn[d] = n;
                        tt[d] = t;
                    }
                    terms.push(tp);
                    neg.push(tn);
                    two.push(tt);
                }
            }
        }
        let fmt = fmt.ok_or("no shape= line")?;
        Ok(Scheme { fmt, ring, terms, neg, two })
    }

    pub fn to_text(&self, name: &str, source: &str) -> String {
        let mut s = format!(
            "# name={name}\n# rank={}\n# field={}\n# source={source}\nshape={}\n",
            self.rank(),
            self.ring.name(),
            self.fmt
        );
        let dims = self.fmt.dims();
        match self.ring {
            Ring::F2 => {
                for (i, [a, b, c]) in self.terms.iter().enumerate() {
                    s.push_str(&format!("{i}: {a:x} {b:x} {c:x}\n"));
                }
            }
            Ring::ZT | Ring::F3 => {
                for (i, ([pa, pb, pc], [na, nb, nc])) in self.terms.iter().zip(&self.neg).enumerate() {
                    s.push_str(&format!(
                        "{i}: {} {} {}\n",
                        zt::to_string(*pa, *na, dims[0]),
                        zt::to_string(*pb, *nb, dims[1]),
                        zt::to_string(*pc, *nc, dims[2])
                    ));
                }
            }
            Ring::F5 => {
                for (i, ([pa, pb, pc], [na, nb, nc])) in self.terms.iter().zip(&self.neg).enumerate() {
                    let [ta, tb, tc] = self.two_at(i);
                    s.push_str(&format!(
                        "{i}: {} {} {}\n",
                        zt::to_string5(*pa, *na, ta, dims[0]),
                        zt::to_string5(*pb, *nb, tb, dims[1]),
                        zt::to_string5(*pc, *nc, tc, dims[2])
                    ));
                }
            }
        }
        s
    }

    /// Order-independent 64-bit fingerprint (for file names / deduplication of identical term sets).
    /// For `Ring::F3` and `Ring::F5`, each term is canonicalized modulo the per-term unit scaling gauge
    /// `(alpha*a, beta*b, (alpha*beta)^-1*c)` so gauge-equivalent terms share one fingerprint.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let wide = self.fmt.dims().iter().any(|&d| d > 64);
        let mut hash_mask = |v: u128| {
            const PRIME: u64 = 0x0000_0100_0000_01B3;
            if wide {
                for word in [v as u64, (v >> 64) as u64] {
                    let z = h ^ word;
                    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    h = z ^ (z >> 31);
                }
            } else {
                h = (h ^ v as u64).wrapping_mul(PRIME).rotate_left(17);
            }
        };
        if self.ring.is_signed() {
            let gauge = matches!(self.ring, Ring::F3 | Ring::F5);
            let mut pairs: Vec<(Term, Term, Term)> = (0..self.terms.len())
                .map(|k| {
                    let (p, n, t) = (self.terms[k], self.neg[k], self.two_at(k));
                    if gauge { canonicalize_term_gauge(p, n, t) } else { (p, n, t) }
                })
                .collect();
            pairs.sort_unstable();
            for (p, n, t) in pairs {
                // F5 also hashes the |x| = 2 masks; ZT/F3 fingerprints omit `two`.
                let k = if self.ring == Ring::F5 { 3 } else { 0 };
                for v in p.into_iter().chain(n).chain(t.into_iter().take(k)) {
                    hash_mask(v);
                }
            }
        } else {
            let mut terms = self.terms.clone();
            terms.sort_unstable();
            for t in terms.iter().flatten() {
                hash_mask(*t);
            }
        }
        h
    }
}

/// Normalizes a signed F3/F5 term `(a, b, c)` under per-term unit scaling `(alpha*a, beta*b, (alpha*beta)^-1*c)`
/// by scaling the first nonzero entry of `a` and `b` to `+1` and absorbing `lead(a)*lead(b)` into `c`.
fn canonicalize_term_gauge(mut p: Term, mut n: Term, mut t: Term) -> (Term, Term, Term) {
    let lead = |p: &Term, n: &Term, t: &Term, d: usize| -> Option<i32> {
        let nz = p[d] ^ n[d];
        (nz != 0).then(|| zt::coef5(p[d], n[d], t[d], nz.trailing_zeros() as usize))
    };
    let scale = |p: &mut Term, n: &mut Term, t: &mut Term, d: usize, alpha: i32| {
        let (pd, nd, td) = (p[d], n[d], t[d]);
        match alpha {
            1 => {}
            -1 => {
                p[d] = nd;
                n[d] = pd;
            }
            2 => {
                p[d] = (pd & !td) | (nd & td);
                n[d] = (nd & !td) | (pd & td);
                t[d] = (pd | nd) & !td;
            }
            -2 => {
                p[d] = (nd & !td) | (pd & td);
                n[d] = (pd & !td) | (nd & td);
                t[d] = (pd | nd) & !td;
            }
            _ => unreachable!(),
        }
    };
    let inv = |alpha: i32| -> i32 {
        match alpha {
            1 => 1,
            -1 => -1,
            2 => -2,
            -2 => 2,
            _ => unreachable!(),
        }
    };
    match (lead(&p, &n, &t, 0), lead(&p, &n, &t, 1), lead(&p, &n, &t, 2)) {
        (Some(la), Some(lb), Some(_)) => {
            scale(&mut p, &mut n, &mut t, 0, inv(la));
            scale(&mut p, &mut n, &mut t, 1, inv(lb));
            let c_scale = [0, 1, 2, -2, -1][(la * lb).rem_euclid(5) as usize];
            scale(&mut p, &mut n, &mut t, 2, c_scale);
        }
        (la, lb, lc) => {
            for (d, l) in [la, lb, lc].into_iter().enumerate() {
                if let Some(alpha) = l {
                    scale(&mut p, &mut n, &mut t, d, inv(alpha));
                }
            }
        }
    }
    (p, n, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_scheme_roundtrips_and_hashes_both_halves() {
        assert!(Format::new(1, 1, 129).is_err());
        assert!(Format::new(1, usize::MAX, usize::MAX).is_err());
        let fmt = Format::parse("1x1x128").unwrap();
        assert_eq!(fmt.masks(), [1, u128::MAX, u128::MAX]);
        for fmt in [Format::parse("ug9").unwrap(), Format::parse("ug10").unwrap(), fmt] {
            for ring in [Ring::F2, Ring::F3, Ring::ZT] {
                let scheme = Scheme::naive_in(fmt, ring);
                let mut decoded = Scheme::parse(&scheme.to_text("wide", "test")).unwrap();
                assert_eq!(decoded, scheme);
                decoded.verify().unwrap();
                let last = decoded.rank() - 1;
                let top = fmt.dims()[2] - 1;
                decoded.terms[last][2] ^= 1u128 << top;
                assert_ne!(decoded.fingerprint(), scheme.fingerprint());
                assert!(decoded.verify().is_err());
            }
        }
        let narrow = Scheme::naive(Format::new(2, 2, 2).unwrap());
        let mut terms = narrow.terms.clone();
        terms.sort_unstable();
        let legacy = terms.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &m| {
            (h ^ m as u64).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(17)
        });
        assert_eq!(narrow.fingerprint(), legacy);
    }

    #[test]
    fn naive_is_valid() {
        for (m, n, p) in [(2, 2, 2), (3, 4, 5), (4, 4, 4), (8, 8, 8), (2, 8, 4)] {
            let s = Scheme::naive(Format::new(m, n, p).unwrap());
            assert_eq!(s.rank(), m * n * p);
            s.verify().unwrap();
        }
    }

    #[test]
    fn strassen_is_valid() {
        // A = [a0 a1; a2 a3], B = [b0 b1; b2 b3], C = [c0 c1; c2 c3] (row-major bits)
        let t = |a: &[usize], b: &[usize], c: &[usize]| {
            let m = |v: &[usize]| v.iter().fold(0u128, |acc, &i| acc | 1 << i);
            [m(a), m(b), m(c)]
        };
        let s = Scheme {
            fmt: Format::new(2, 2, 2).unwrap(),
            ring: Ring::F2,
            terms: vec![
                t(&[0, 3], &[0, 3], &[0, 3]),
                t(&[2, 3], &[0], &[2, 3]),
                t(&[0], &[1, 3], &[1, 3]),
                t(&[3], &[2, 0], &[0, 2]),
                t(&[0, 1], &[3], &[0, 1]),
                t(&[2, 0], &[0, 1], &[3]),
                t(&[1, 3], &[2, 3], &[0]),
            ],
            neg: Vec::new(),
            two: Vec::new(),
        };
        s.verify().unwrap();
        let mut bad = s.clone();
        bad.terms.pop();
        assert!(bad.verify().is_err());
    }

    /// Strassen with its true signs is valid over Z; flipping one sign breaks it over Z but not mod 2.
    #[test]
    fn strassen_over_z() {
        let m = |v: &[usize]| v.iter().fold(0u128, |a, &i| a | 1u128 << i);
        let z = |p: &[usize], n: &[usize]| (m(p), m(n));
        // M1=(A11+A22)(B11+B22) M2=(A21+A22)B11 M3=A11(B12-B22) M4=A22(B21-B11)
        // M5=(A11+A12)B22 M6=(A21-A11)(B11+B12) M7=(A12-A22)(B21+B22)
        // C11=M1+M4-M5+M7 C12=M3+M5 C21=M2+M4 C22=M1-M2+M3+M6
        let pairs = vec![
            [z(&[0, 3], &[]), z(&[0, 3], &[]), z(&[0, 3], &[])],
            [z(&[2, 3], &[]), z(&[0], &[]), z(&[2], &[3])],
            [z(&[0], &[]), z(&[1], &[3]), z(&[1, 3], &[])],
            [z(&[3], &[]), z(&[2], &[0]), z(&[0, 2], &[])],
            [z(&[0, 1], &[]), z(&[3], &[]), z(&[1], &[0])],
            [z(&[2], &[0]), z(&[0, 1], &[]), z(&[3], &[])],
            [z(&[1], &[3]), z(&[2, 3], &[]), z(&[0], &[])],
        ];
        let terms: Vec<Term> = pairs.iter().map(|t| [t[0].0, t[1].0, t[2].0]).collect();
        let neg: Vec<Term> = pairs.iter().map(|t| [t[0].1, t[1].1, t[2].1]).collect();
        let fmt = Format::new(2, 2, 2).unwrap();
        let s = Scheme { fmt, ring: Ring::ZT, terms, neg, two: Vec::new() };
        s.verify().unwrap();
        let back = Scheme::parse(&s.to_text("strassen", "test")).unwrap();
        assert_eq!(back, s);
        let mut bad = s.clone();
        bad.terms[6][2] = 0;
        bad.neg[6][2] = 1;
        assert!(bad.verify().is_err());
        // mod 2 the sign is invisible: the F2 image (pos | neg) still verifies
        let f2: Vec<Term> = bad.terms.iter().zip(&bad.neg).map(|(p, n)| [p[0] | n[0], p[1] | n[1], p[2] | n[2]]).collect();
        Scheme { fmt, ring: Ring::F2, terms: f2, neg: Vec::new(), two: Vec::new() }.verify().unwrap();
        Scheme::naive_in(Format::new(3, 4, 5).unwrap(), Ring::ZT).verify().unwrap();
    }

    #[test]
    fn text_roundtrip() {
        let s = Scheme::naive(Format::new(3, 4, 5).unwrap());
        let back = Scheme::parse(&s.to_text("t", "test")).unwrap();
        assert_eq!(s, back);
    }

    #[test]
    fn octonion_table_and_scheme() {
        let mul = |x: &[i64; 8], y: &[i64; 8]| -> [i64; 8] {
            let mut z = [0i64; 8];
            for i in 0..8 {
                for j in 0..8 {
                    z[i ^ j] += OCTO_SIGN[i][j] as i64 * x[i] * y[j];
                }
            }
            z
        };
        let norm = |x: &[i64; 8]| -> i64 { x.iter().map(|v| v * v).sum() };
        // Two-sided unit e0
        for i in 0..8 {
            assert_eq!(OCTO_SIGN[0][i], 1);
            assert_eq!(OCTO_SIGN[i][0], 1);
        }
        // Exact norm multiplicativity N(xy) = N(x)N(y) and non-commutativity (same witnesses as Oct18Table.lean)
        let x0 = [2, 3, 5, 7, -11, 13, -17, 19];
        let y0 = [-23, 29, 31, -37, 41, -43, 47, 53];
        let xy = mul(&x0, &y0);
        let yx = mul(&y0, &x0);
        assert_eq!(norm(&xy), norm(&x0) * norm(&y0));
        assert_eq!(norm(&yx), norm(&y0) * norm(&x0));
        assert_ne!(xy, yx);

        assert_eq!(Format::parse("oct").unwrap(), Format::Octonion);
        let s = Scheme::naive_in(Format::Octonion, Ring::ZT);
        assert_eq!(s.rank(), 64);
        s.verify().unwrap();
        let back = Scheme::parse(&s.to_text("oct_naive", "test")).unwrap();
        assert_eq!(back, s);
        let mut bad = s.clone();
        std::mem::swap(&mut bad.terms[9][2], &mut bad.neg[9][2]);
        assert!(bad.verify().is_err());
    }

    #[test]
    fn upper_tri_schemes() {
        for (n, dim, rk) in [(4, 10, 20), (5, 15, 35), (6, 21, 56)] {
            let f = Format::parse(&format!("uu{n}")).unwrap();
            assert_eq!(f.dims(), [dim, dim, dim]);
            assert_eq!(f.naive_rank(), rk);
            for ring in [Ring::F2, Ring::ZT, Ring::F3] {
                let s = Scheme::naive_in(f, ring);
                assert_eq!(s.rank(), rk);
                s.verify().unwrap();
                assert_eq!(Scheme::parse(&s.to_text("uu", "test")).unwrap(), s);
            }
            for idx in 0..dim {
                let (i, j) = ut_pair(n, idx);
                assert_eq!(ut_idx(n, i, j), idx);
            }
        }
    }

    #[test]
    fn structured_formats() {
        // uu / gg are routed to the dedicated formats; the rest use Format::Struct.
        assert_eq!(Format::parse("uu5").unwrap(), Format::UpperTri(5));
        assert_eq!(Format::parse("gg3").unwrap(), Format::new(3, 3, 3).unwrap());
        // (name, n, dims, naive rank)
        let cases: &[(&str, usize, [usize; 3], usize)] = &[
            ("ug3", 3, [6, 9, 9], 18),
            ("ul4", 4, [10, 10, 16], 30),
            ("gt3", 3, [9, 9, 6], 18),
            ("ut4", 4, [10, 10, 10], 20),
            ("st4", 4, [10, 10, 10], 40),
            ("kt4", 4, [6, 6, 10], 24),
            ("wt4", 4, [10, 10, 10], 40),
            ("ss3", 3, [6, 6, 9], 27),
            ("kk3", 3, [3, 3, 9], 12),
            ("gt6", 6, [36, 36, 21], 126),
        ];
        for &(name, n, dims, rank) in cases {
            let f = Format::parse(name).unwrap();
            assert_eq!(f.dims(), dims, "{name}");
            assert_eq!(f.naive_rank(), rank, "{name}");
            assert_eq!(f.to_string(), format!("{name}"));
            assert_eq!(Format::parse(&f.to_string()).unwrap(), f);
            for &ring in &[Ring::F2, Ring::ZT, Ring::F3] {
                let s = Scheme::naive_in(f, ring);
                assert_eq!(s.rank(), rank, "{name}");
                s.verify().unwrap_or_else(|e| panic!("{name} {ring:?}: {e}"));
                assert_eq!(Scheme::parse(&s.to_text(name, "test")).unwrap(), s);
            }
            // target_entry agrees with the entry list and is zero elsewhere
            if let Format::Struct(op, _) = f {
                let ents = op.entries(n);
                let mut dense = std::collections::HashMap::new();
                for &(a, b, c, sg) in &ents {
                    assert!(dense.insert((a, b, c), sg).is_none(), "{name}: duplicate entry");
                }
                for a in 0..dims[0] {
                    for b in 0..dims[1] {
                        for c in 0..dims[2] {
                            assert_eq!(f.target_entry(a, b, c), dense.get(&(a, b, c)).copied().unwrap_or(0), "{name} {a} {b} {c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rect_ugx_ggx_formats() {
        let cases: &[(&str, [usize; 3])] = &[
            ("ugs3x4", [6, 18, 21]),
            ("ugw3x4", [6, 18, 21]),
            ("ugk3x4", [6, 15, 21]),
            ("ggs3x4x3", [12, 22, 21]),
            ("ggw3x4x3", [12, 22, 21]),
            ("ggk3x4x3", [12, 18, 21]),
            ("ugs4x4", [10, 26, 32]),
            ("ugw4x4", [10, 26, 32]),
            ("ugk4x4", [10, 22, 32]),
            ("ggs4x4x4", [16, 26, 32]),
            ("ggw4x4x4", [16, 26, 32]),
            ("ggk4x4x4", [16, 22, 32]),
        ];
        for &(name, dims) in cases {
            let f = Format::parse(name).unwrap();
            assert_eq!(f.dims(), dims, "{name}");
            assert_eq!(f.to_string(), name);
            assert_eq!(Format::parse(&f.to_string()).unwrap(), f);
            for &ring in &[Ring::F2, Ring::ZT, Ring::F3] {
                let s = Scheme::naive_in(f, ring);
                s.verify().unwrap_or_else(|e| panic!("{name} {ring:?}: {e}"));
                assert_eq!(Scheme::parse(&s.to_text(name, "test")).unwrap(), s);
            }
        }
        // Over F2, ugs/ugw and ggs/ggw have identical tensors.
        for (a, b) in [("ugs4x4", "ugw4x4"), ("ggs4x4x4", "ggw4x4x4")] {
            let mut s = Scheme::naive_in(Format::parse(a).unwrap(), Ring::F2);
            s.fmt = Format::parse(b).unwrap();
            s.verify().unwrap();
        }
        for n in 2..=8 {
            for idx in 0..(n * (n - 1) / 2) {
                let (i, j) = skew_pair(n, idx);
                assert_eq!(Kind::K.pol(n, i, j), Some((idx, 1)));
                assert_eq!(Kind::K.pol(n, j, i), Some((idx, -1)));
            }
        }
    }

    #[test]
    fn f3_and_f5_fingerprint_gauge_invariance_and_f2_compat() {
        let scale_mode = |s: &mut Scheme, term_idx: usize, mode: usize, alpha: i32| {
            let (p, n) = (s.terms[term_idx][mode], s.neg[term_idx][mode]);
            let t = if s.ring == Ring::F5 { s.two[term_idx][mode] } else { 0 };
            let (np, nn, nt) = match alpha {
                1 => (p, n, t),
                -1 => (n, p, t),
                2 => ((p & !t) | (n & t), (n & !t) | (p & t), (p | n) & !t),
                -2 => ((n & !t) | (p & t), (p & !t) | (n & t), (p | n) & !t),
                _ => panic!("unexpected unit {alpha}"),
            };
            s.terms[term_idx][mode] = np;
            s.neg[term_idx][mode] = nn;
            if s.ring == Ring::F5 {
                s.two[term_idx][mode] = nt;
            }
        };

        // F3: all 4 per-term sign gauges (-u, -v, w), (-u, v, -w), (u, -v, -w) match baseline + permutations.
        let zt = Scheme::parse(
            "shape=2x2x2\nfield=ZT\n\
             0: +00+ +00+ +00+\n\
             1: 00++ +000 00+-\n\
             2: +000 0+0- 0+0+\n\
             3: 000+ -0+0 +0+0\n\
             4: ++00 000+ -+00\n\
             5: -0+0 ++00 000+\n\
             6: 0+0- 00++ +000\n",
        )
        .unwrap();
        let f3 = Scheme { ring: Ring::F3, ..zt };
        f3.verify().unwrap();
        let f3_fp = f3.fingerprint();
        for (a, b, c) in [(-1, -1, 1), (-1, 1, -1), (1, -1, -1)] {
            let mut g = f3.clone();
            scale_mode(&mut g, 0, 0, a);
            scale_mode(&mut g, 0, 1, b);
            scale_mode(&mut g, 0, 2, c);
            scale_mode(&mut g, 5, 0, -1);
            scale_mode(&mut g, 5, 2, -1);
            g.terms.swap(0, 6);
            g.neg.swap(0, 6);
            g.verify().unwrap();
            assert_eq!(g.fingerprint(), f3_fp, "F3 gauge ({a},{b},{c}) changed fingerprint");
        }
        let mut f3_bad = f3.clone();
        scale_mode(&mut f3_bad, 0, 2, -1);
        assert!(f3_bad.verify().is_err());
        assert_ne!(f3_bad.fingerprint(), f3_fp);

        // F5: all 16 unit scalings (alpha*u, beta*v, (alpha*beta)^-1*w) with alpha, beta in {±1, ±2}.
        let f5 = Scheme { ring: Ring::F5, two: vec![[0; 3]; f3.rank()], ..f3.clone() };
        f5.verify().unwrap();
        let f5_fp = f5.fingerprint();
        let inv5 = |x: i32| match x { 1 => 1, -1 => -1, 2 => -2, -2 => 2, _ => unreachable!() };
        let mul5 = |x: i32, y: i32| [0, 1, 2, -2, -1][(x * y).rem_euclid(5) as usize];
        for &a in &[1, -1, 2, -2] {
            for &b in &[1, -1, 2, -2] {
                let c = inv5(mul5(a, b));
                let mut g = f5.clone();
                scale_mode(&mut g, 0, 0, a);
                scale_mode(&mut g, 0, 1, b);
                scale_mode(&mut g, 0, 2, c);
                scale_mode(&mut g, 3, 0, 2);
                scale_mode(&mut g, 3, 1, -2); // 2 * (-2) = -4 = 1 mod 5
                g.terms.swap(0, 4);
                g.neg.swap(0, 4);
                g.two.swap(0, 4);
                g.verify().unwrap();
                assert_eq!(g.fingerprint(), f5_fp, "F5 gauge ({a},{b},{c}) changed fingerprint");
            }
        }
        let mut f5_bad = f5.clone();
        scale_mode(&mut f5_bad, 0, 0, 2);
        scale_mode(&mut f5_bad, 0, 1, 2); // 2*2*1 = 4 != 1 mod 5
        assert!(f5_bad.verify().is_err());
        assert_ne!(f5_bad.fingerprint(), f5_fp);

        // F2 legacy fingerprint compatibility.
        let f2 = Scheme::naive(Format::new(3, 3, 3).unwrap());
        let mut f2_terms = f2.terms.clone();
        f2_terms.sort_unstable();
        let legacy_f2 = f2_terms.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &m| {
            (h ^ m as u64).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(17)
        });
        assert_eq!(f2.fingerprint(), legacy_f2);
    }
}
