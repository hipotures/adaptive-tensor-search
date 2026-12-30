// SS4 over F2, exact completion screens for six and seven releases.
// Reference calculations used by the SS4 runner.
//
// Scope. Ten fixed triples out of the designated sixteen leave a residual
// with a 22-term reference decomposition. We test the existence of ANY
// decomposition with at most 21 terms. This is a local statement about
// the explicit reference. It is not a bound of 32 on unrestricted rank.
//
// The earlier stages cover singleton releases, one row, two pairs,
// 3+2 and 2+2+2. There remain two diagonal axes (4+2 or 3+3).
// Start by generating the v7 screen below. For each surviving projection
// test all 63 functionals and all 651 independent pairs up to basis.
// For each pair let L be the slice span in 2 by 10 matrices and k the
// dimension spanned by the simple matrices already in L. A simple span
// U containing L, of dimension l+q where l=dim(L), satisfies
// l+q <= k+3q. Indeed each of the three possible nonzero left factors
// contributes at most q dimensions beyond its intersection with L.
// So at least l+ceil((l-k)/2) terms must be active on that pair.
//
// Write the diagonal and off-diagonal parts of a first factor as (s,x).
// Any two different nonzero s determine a pivot projection (u,v).
// It kills all terms of types (1,u),(2,v),(3,u XOR v). If the projected
// length is bounded below by b then at most 21-b terms can be killed.
// Every nonzero type must have a partner since the diagonal has dimension
// two. We check b>=17 on all live projections, so each multiplicity is
// at most three. Nodus enumerates the corresponding unary multiplicities,
// enforcing the bounds from each pair and the four diagonal rank tests.
// Check the final blocking clauses in a fresh parallel solver and compare
// the entire model set with a direct enumeration by anchored pairs.
//
// Each such multiset determines the terms with nonzero diagonal part
// up to their other two factors. The remaining terms have the SAME
// first factors under every pivot choice. Subtract the known counts
// on each line and plane for all forced projections. Intersect the
// resulting capacities and enforce the lower bounds from all lifts
// of the one- and two-row contractions to the two diagonal axes.
// Exhaust the allowed free multiplicities. Shorter decompositions
// can be padded using nonzero horizontal directions and zero output.
// A search cutoff retains a candidate. Only exhaustion excludes it.
//
// The final pass checks coverage of the release masks. For seven
// releases it lists the next unsolved orbits after singleton removal.
// No conclusion is drawn from surviving necessary conditions.
//

// Screen for 3+3 and 4+2. The residual would have length <=21. Kill two
// pivots with independent diagonal parts as in the earlier stages. Index
// the projection P by 64*x+y for the two six-bit images. A representation
// with <=19 terms must remain. Group by nonzero first factor d. For each
// line or plane D in the six-dimensional space, project modulo D. If the
// result needs b terms, at most 19-b original terms can have first factor
// in D. Projected tensors depend on x,y only modulo D. The 63 lines and
// 651 planes each need respectively 1024 and 256 tests per representative.
//
// Compute conservative capacities. For dim L = 14 the extension to length
// 18 requires at least three differences as in the five-release stage.
// At lengths 17,16,15 we need respectively 10,13,14 dimensions from K
// and rank-two differences over at most seven labels. For each putative
// space of labels of dimension <=3 choose a basis greedily by decreasing
// positive weight outside the current span. For weights a,b,c the sum
// is <=7a, <=a+6b, and <=a+b+w(first+second)+4c. Test surviving spans
// by joint rank. Never reject a case merely because it has many pairs.
// At length 14 all of L must be spanned by its simple matrices. For a
// slice dimension drop we use only a conservative bound from flattening.
//
// A term count at each direction must obey every line and plane capacity.
// Nonzero directions used together must form a clique. Enumerate positive
// multiplicities with greedy coloring as an upper bound and check sums
// on each occupied plane. Pad shorter covers with zero-output terms to
// length 19, or to 19-c after subtracting c from capacities. Reject if
// the corresponding clique cannot exist. For each contraction on A,
// its matrix rank is also a lower bound on the number of terms active
// on that contraction. These are all necessary conditions only.
//
// Exchange. Choose a dual basis v,w on the released diagonal space.
// A term meeting the diagonal is identified by its two evaluation bits
// (type 1,2,3) and its projected direction d. Start with pivots (1,0)
// and (2,0). At least six diagonal terms are necessary by flattening.
// Each of the three nonzero contractions also requires its matrix rank
// in active terms. Until all four lower bounds are met, choose an unmet
// bound and branch on every active type with repetition, in sorted order
// within each type. Any two different types are also possible pivots.
// Check their forced projection, known killed terms and capacities for
// all chosen terms. If the pivot exchange adds offsets a,b so that
// P becomes P + a*v + b*w, the three types shift by a,b,a+b respectively.
// Iterate eliminations to a fixed point. The recursion budget is checked
// and must never be reached. Nine synthetic pivot choices are tested.
//
// A local result for the 16 designated triples of the reference below.
// Excluding length <=31 with five releases leaves 1032 cases out of
// 8008 six-release masks, since any singleton costs one by substitution.
// We now exclude all 864 masks of type 2+2+2. The remaining 168 masks
// (96 of type 3+3, 72 of type 4+2) are passed on to the last stage.
//
// Three pairs. For each of 44 representatives a length-31 scheme would
// give a residual of length <=21. Project A onto the off-diagonal space,
// killing three terms with independent diagonal parts. This would give
// a cover of size <=18 for one of 64^3 projections. Compute all nonzero
// combinations of the 15 active output slices. For a fixed combination,
// the projected matrix is M + x a + y b + z c with x,y,z six-bit columns
// and a,b,c ten-bit rows. Project rows away from span(a,b,c) to prune
// combinations whose rank is already >2, then repeat with x fixed.
// With x and y fixed and c nonzero, eliminate c from X = M + x a + y b
// using a pivot column u of X, writing W = X + u c. The pivot column of
// W is zero. The column space of X + z c is the span of the columns of W
// and u+z. For rank two W only four z are possible. Rank <=1 W allows
// all z. If c is zero we test X itself. These operations enumerate ALL
// matrices of rank <=2, including zeros that indicate dependence.
//
// When dim L = 15, the quotient argument below for two pairs applies
// with 18 generators and 18-7 = 11 independent differences required.
// We retain as exceptions any dependent case, any possible cover and
// any case in which positive weights from a line or plane may suffice.
//
// Exchange step. Let P send the diagonal basis to x,y,z. A pivot set in
// a hypothetical decomposition necessarily gives one retained P. For any
// term with nonzero diagonal part, exchange it for a pivot used in the
// basis expansion of that part. The other two pivots are still killed.
// Hence P changes by a map of rank at most one with image generated by
// the projected A of this term. The new projection must also be retained.
// We check that for a given P every such nonzero difference has the same
// image D (use D=0 if P is isolated). Further projection modulo D thus
// kills EVERY term with nonzero diagonal part. The restriction to the
// diagonal A rows has output flattening rank six, checked explicitly.
// At most 15 terms could survive. Yet dim L is now 14 and the simple
// matrices over label zero and any one other label span fewer than 15
// dimensions. Extending a simple cover to dimension 15 is impossible.
// This also excludes the cases where the first projection lost rank.
//
//
// With 11 of the 16 designated triples fixed, the remaining tensor has
// rank exactly 21. Thus a scheme of length <=31 must omit at least six.
// This is a local bound. No claim about the unrestricted rank follows.
//
// The extra case compared with v4 is 3+2. The 288 release masks reduce
// to 14 representatives. A length-31 completion would yield a remainder
// of length <=20, then <=18 under one of the 64^2 input projections
// described below. Each projection has dim L = 14. Extend a putative
// simple span to dimension 18 and write Q for its quotient by L.
//
// Enumerate L, compute the space K generated by its simple matrices,
// and check k = dim K <= 2. At most 15 representatives are needed for
// occupied nonzero labels in Q. Within a label all differences have rank
// at most two and belong to L. If k plus the number of rank-two matrices
// in L is below three the span cannot have dimension 18.
//
// Enumerate all 63 * 1023 simple matrices, recording their labels modulo
// L and values modulo K. H is the span of labels in Q with at least two
// distinct values. It cannot be trivial since 15+k < 18. Enumerate all
// independent bases for H from such labels. Let s = |H|, r the dimension
// of the full simple span over H, including K. The remaining 16-s labels
// contribute at most one dimension each. Test s=16 directly.
//
// For s=8 we verify r<=16. The other affine coset must add at least
// 18-r dimensions. For s=4 we verify r<=11. When r<=9 at least two of
// the three affine cosets must each add >=3 since 9+4+2+2 < 18. When
// r=10 or 11 two must each add >=2 since 11+4+1+1 < 18. These two
// determine the third. For s=2 we verify r<=7. At least 11-r >=4 of
// the seven other affine cosets must add two each. They span Q/H since
// a plane has only three nonzero elements. Test every independent triple.
// If more than half of a coset is occupied a pair exists for any fixed
// nonzero difference in H. When only two occupied labels are guaranteed
// we scan all nonzero differences. Any exceeded bound aborts the check.
// The last test uses the actual joint rank. Positive controls have known
// covers with each of the four possible dimensions of H.
//
// Earlier stages of the checker follow.
//
//
// Scope. Group the 16 designated trace-one triples by the unique diagonal
// coordinate of their output factor. Each of four groups has four members.
// Let the release pattern record how many exact triples are no longer
// required from each group. Delete singleton groups from this pattern.
// The checker proves that the empty pattern, a single pair, a single
// triple, a full group, and two pairs all still require a total length of at least 32.
// This includes ALL choices of 12 or more fixed triples. If precisely
// five are freed, the extra 3+2 check above completes this list. The result is local
// to these fixed terms. It imposes no restriction on intermediate states.
//
// Simultaneous permutations of the four matrix indices preserve SS4 and
// permute the designated triples, as checked below. For each representative
// we subtract the fixed terms and seek a decomposition of what remains.
// The reference itself gives the upper bounds. The single-release argument
// in the baseline proof also works after freeing terms in other groups,
// because their A and C factors have no diagonal component in the singleton
// groups. Remove one singleton per group in this way before doing any tests.
//
// Substitution on the first input. In the baseline remainder A is supported
// on the six off-diagonal coordinates. Freeing a group adds its diagonal
// coordinate e_i. We may project arbitrary decompositions onto the enlarged
// input support without increasing length. The A factors must span every
// released diagonal direction modulo the off-diagonal space. Indeed, the
// corresponding B by C slices are independent, as each has its own nonzero
// diagonal output column. The checker verifies this condition directly.
// Choose one generator for each independent diagonal direction. Some linear
// projection fixing the off-diagonal subspace kills all the chosen A factors,
// since their diagonal parts are a basis. We test every projection, sending
// each e_i independently to one of the 64 off-diagonal vectors. A length-31
// completion would therefore give at least one of the following outcomes.
//
// * Three releases in one group. Length <= 18 before substitution and <= 17
//   after one substitution. All resulting slice spans have dimension 13.
// * Two pairs in separate groups. Length <= 19 before substitution and <= 17
//   after two substitutions. All slice spans have dimension 14.
//
// * One entire group. Length <= 19 before substitution. We use row 0.
//   The diagonal-A slice of this remainder has matrix rank 4. In any
//   decomposition at least four terms therefore involve that input.
//   Write their first factors as e_0 + a with a off-diagonal. If all use
//   a = 14 (decimal vector mask), the projection e_0 -> 14 kills them all.
//   The resulting target equals the three-release projection [0,1,2]
//   at 14 and requires at least 18 terms. This rules out that case.
//   Otherwise project along a generator with a different value of a.
//   One generator is killed. All B factors in the reference remainder
//   have even parity except the single factor 14 on (15,14,15). The
//   odd-parity contraction now gives (14 XOR a) tensor 15, nonzero.
//   Thus some remaining generator has odd B factor. Project B onto the
//   even hyperplane, fixing it and sending 14 to some even vector b
//   that kills this generator. All 63 * 512 choices must be considered.
//   Permuting indices 1,2,3 reduces them to 5864 tests for length <= 17.
//   Pass --all-row to check every one of the 32256 substitutions.
//
// Quotient test. Work inside the chosen input supports. Projecting each
// factor onto the span of the displayed factors preserves the tensor and
// cannot increase rank. Any span containing the output slices L generated
// by at most 17 simple matrices can be extended to dimension exactly 17
// using simple matrices, since these span the whole ambient matrix space.
// Hence Q = U/L has dimension 4 or 3 depending on dim L.
//
// For dimension 4 let H be spanned by all nonzero labels in Q with multiple
// preimages among simple matrices after the following compression.
// At most one simple matrix belongs to L, as checked. If present, keep
// this matrix and merge preimages differing by it. This preserves the
// span over any Q. H is nontrivial since 15 singleton labels plus at
// most one matrix in L cannot supply 17 independent generators.
// The check enumerates independent bases for H, computing the span rank r
// of all simple matrices over it. If H has size s, there are 16-s other
// labels, each a singleton at best. Prune when r+16-s < 17.
// For s=8 we verify r<=12, so one affine coset must add at least 5.
// For s=4 we verify r<=8, so two affine cosets must each add at least 3,
// since 8+4+2+2 < 17. Their sum determines the third. For s=2 we verify
// r<=4. At least six of the seven other affine cosets must each add 2.
// They span Q/H, so we check all their basis triples. In each case a required
// coset has over half its labels occupied. Thus it contains a pair of
// singletons differing by any prescribed nonzero member of H. This is how
// we generate all required cosets. The final candidate is tested by rank.
//
// For dimension 3 choose one simple matrix per occupied nonzero label
// among the seven. The others are covered by these representatives, the
// space K of simple matrices inside L, and differences between two simple
// matrices over the same label. Write k=dim K. Every such difference has
// rank <=2 and lies in L. The span of K and the differences must have
// dimension at least 17-7=10. A rank-two matrix uw + vz, with the two
// column and row vectors independent, has exactly three unordered splits
// into simple matrices over F2. These correspond to the three unordered
// bases of its two-dimensional row space. It suffices to take one member
// from each split, namely uw, u(w+z), v(w+z). Its label determines the
// label of both members. List all differences D_q for each label q.
// The weight of q is dim(K + span D_q) - k. If the seven largest weights
// sum to less than 10-k the projection is excluded. We check that no
// subspace of dimension <=2 can reach that threshold. Otherwise the test
// would stop as unresolved. Therefore any possible Q must admit a basis
// of three positive-weight labels. All independent triples are checked.
// For each remaining Q we test the joint span of the differences and, if
// necessary, compute the span of all rank-one matrices over Q explicitly.
// The six off-diagonal A inputs and all ten B inputs suffice at this stage.
//
// The following sections include the previously verified pair and baseline
// tests, the additional projection tests and positive controls.

// This includes the previous 16-fixed-term check. The new cases release
// two trace-one triples from the same output row. Simultaneously permuting
// the four indices of A, B and their product acts on the 16 triples.
// The permutation check partitions the 24 same-row pairs into two orbits
// of size 12. The two representatives have exact residual rank 18.
//
// Proof for the two pairs. The upper bound comes from the explicit
// decomposition. Let L be the span of the slices of the remainder on the
// output factor. Each slice is a 10 by 10 matrix. If 17 or fewer products
// suffice, their input matrices span some U containing L, with dim U <= 17.
// We compute dim L = 13 and label all 1023^2 rank-one matrices by their
// cosets modulo L. No matrix has label zero. Each label occurs at most
// twice. For d = dim(U/L) <= 3 there are at most 2(2^d - 1) matrices,
// fewer than the required 13+d. Hence d = 4 and dim U = 17.
//
// Write Q = U/L. Among the 15 nonzero labels of Q at least two must be
// double, i.e. have multiplicity two. Let H be the span of ALL double
// labels in Q. Its dimension h is 2, 3 or 4. We check all independent
// h-tuples of double labels. For each generated H, let r be the dimension
// of the span of ALL rank-one matrices with labels in H.
//
// When h = 4 we need r >= 17. Otherwise Q outside H consists of
// t = 2^(4-h) - 1 affine cosets of H. Each of their labels is empty or
// single by construction of H. Set s = 2^h. An affine coset contributes
// at most s dimensions beyond r, and at most s-1 unless all s labels
// occur exactly once and the s matrices are independent modulo the
// matrices over H. Count every affine coset with that property in the
// entire ambient quotient, obtaining F. Thus dim U <=
// r + t*(s-1) + min(t,F), even ignoring compatibility of the cosets.
// Every such upper bound is below 17. A basis of any hypothetical H
// is among the tuples tested. H is only deduplicated by its full span.
//
// The single-release projection argument below applies also after the two
// releases in one row. Other rows have no diagonal A coordinates and no
// diagonal output coordinates in the two-release residual. Each further
// single release from a different row therefore costs one product. Thus
// any length <=31 solution must omit at least three reference triples in
// one row or at least two in each of two rows. This is a necessary
// condition on agreement with a specific family, not a global bound.
//
// Baseline proof and reference data follow.
// The target is the product of two symmetric 4 by 4 matrices. Subtract the
// 16 reference triples with trace-one output. The remainder R has rank 16.
// The listed decomposition checks the upper bound against all 1600 bits.
//
// Lower bound. Let L be the span of the output slices of R, each a 10 by 10
// matrix. This program computes dim L = 12. A decomposition of length at
// most 15 would put L inside a space U spanned by at most 15 rank-one
// matrices. A basis of U can be taken from those matrices. With
// d = dim(U/L), we need at least 12+d different rank-one matrices in the
// inverse image of a d-dimensional subspace of the quotient, 0 <= d <= 3.
//
// Count the rank-one matrices in each coset by enumerating every nonzero
// input pair. Over F2 each pair gives a unique rank-one matrix. The zero
// coset has none and the maximum multiplicity is three. For d <= 2 there
// are at most 3(2^d - 1) < 12+d matrices. For d = 3, getting 15 would
// require at least four cosets of multiplicity >= 2, since 3*3 + 4*1 = 13.
// Four distinct nonzero vectors in a binary 3-space must span it. We
// enumerate every independent triple of these heavy cosets, allowing
// repetitions of the resulting space. Only three distinct spaces yield
// at least 15 rank-one matrices. In each, all 15 together span just six
// dimensions, so they cannot span U of dimension 15, or even cover L.
//
// Extension. Keep at least three of the four designated trace-one triples
// for EACH diagonal output position. Suppose k are left free, at most one
// per position. The new remainder is R plus the k omitted terms. In its
// slice space the k corresponding rank-one input matrices appear on
// distinct diagonal outputs. They are independent by their distinct
// diagonal A coordinates. Subtracting these matrices also recovers L.
// In any span of rank-one matrices covering this new slice space, take
// these k matrices first and extend them to a basis using the generators.
// Project the A factor to fix off-diagonal coordinates and kill the k
// omitted A vectors. This is possible because their diagonal parts are
// distinct coordinate vectors. The projection preserves L and leaves
// at most dim(U) - k nonzero rank-one generators. Hence dim(U) >= 16+k.
// Together with the 16-k fixed terms this still costs at least 32.
//
// The conclusion also transports under invertible tensor symmetries.
// It gives no global lower bound of 32 for SS4. It concerns exact triples,
// with all three factors fixed, in the included reference coordinates.

pub const CANON_C32_TERMS: [(u16, u16, u16); 32] = [
    (0x007, 0x009, 0x0007),
    (0x00b, 0x005, 0x000b),
    (0x00d, 0x003, 0x000d),
    (0x00e, 0x161, 0x000e),
    (0x00f, 0x00e, 0x000f),
    (0x002, 0x11f, 0x0012),
    (0x022, 0x146, 0x0056),
    (0x032, 0x050, 0x0070),
    (0x042, 0x12a, 0x009a),
    (0x052, 0x030, 0x00b0),
    (0x062, 0x170, 0x00d0),
    (0x070, 0x012, 0x00e0),
    (0x072, 0x062, 0x00f0),
    (0x004, 0x0cf, 0x0104),
    (0x020, 0x096, 0x0240),
    (0x024, 0x146, 0x0306),
    (0x0a4, 0x180, 0x0700),
    (0x104, 0x06c, 0x090c),
    (0x124, 0x1e0, 0x0b00),
    (0x184, 0x0a0, 0x0d00),
    (0x1a0, 0x084, 0x0e00),
    (0x1a4, 0x124, 0x0f00),
    (0x008, 0x22f, 0x1008),
    (0x040, 0x21a, 0x2080),
    (0x048, 0x12a, 0x300a),
    (0x100, 0x28c, 0x4800),
    (0x108, 0x06c, 0x500c),
    (0x148, 0x360, 0x7000),
    (0x248, 0x300, 0xb000),
    (0x308, 0x240, 0xd000),
    (0x340, 0x208, 0xe000),
    (0x348, 0x148, 0xf000),
];

type Matrix = u128;
type Tensor = [Matrix; 16];

fn index(i: usize, j: usize) -> usize {
    [0, 4, 7, 9][i.min(j)] + i.abs_diff(j)
}
fn product() -> Tensor {
    let mut t = [0; 16];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                t[4 * i + k] ^= 1u128 << (10 * index(i, j) + index(j, k));
            }
        }
    }
    t
}
fn outer(a: u16, b: u16) -> Matrix {
    let mut m = 0;
    for i in 0..10 {
        if a & (1 << i) != 0 {
            m |= (b as u128) << (10 * i);
        }
    }
    m
}
fn xor_term(t: &mut Tensor, a: u16, b: u16, c: u16) {
    let m = outer(a, b);
    for (i, s) in t.iter_mut().enumerate() {
        if c & (1 << i) != 0 {
            *s ^= m;
        }
    }
}
fn quotient_basis(t: &Tensor) -> Vec<(Matrix, Matrix)> {
    // Gauss-Jordan with the highest bit first. Each pivot occurs in one row.
    let mut a = *t;
    let mut n = 0;
    let mut p = Vec::new();
    for bit in (0..100).rev() {
        let mask = 1u128 << bit;
        if let Some(i) = (n..16).find(|&j| a[j] & mask != 0) {
            a.swap(n, i);
            for j in 0..16 {
                if j != n && a[j] & mask != 0 {
                    a[j] ^= a[n];
                }
            }
            p.push(mask);
            n += 1;
        }
    }
    assert!(a[n..].iter().all(|&x| x == 0));
    p.into_iter().zip(a).collect()
}
fn reduce(mut m: Matrix, basis: &[(Matrix, Matrix)]) -> Matrix {
    for &(p, x) in basis {
        if m & p != 0 {
            m ^= x;
        }
    }
    m
}
fn span_dimension(matrices: &[Matrix]) -> usize {
    let mut basis = [0u128; 100];
    let mut dim = 0;
    for &m in matrices {
        let mut x = m;
        while x != 0 {
            let k = x.trailing_zeros() as usize;
            if basis[k] == 0 {
                basis[k] = x;
                dim += 1;
                break;
            }
            x ^= basis[k];
        }
    }
    dim
}
fn baseline() {
    let mut r = product();
    let mut upper = [0; 16];
    let mut per_row = [0usize; 4];
    let mut remaining = 0;
    let mut diag_a = 0;
    for i in 0..4 {
        diag_a |= 1u16 << index(i, i);
    }
    for (a, b, c) in CANON_C32_TERMS {
        assert!((1..1024).contains(&a) && (1..1024).contains(&b) && c != 0);
        let diag = c & 0x8421;
        if diag.count_ones() % 2 == 1 {
            assert_eq!(diag.count_ones(), 1);
            let i = diag.trailing_zeros() as usize / 5;
            assert_eq!(a & diag_a, 1 << index(i, i));
            per_row[i] += 1;
            xor_term(&mut r, a, b, c);
        } else {
            assert_eq!(diag, 0);
            assert_eq!(a & diag_a, 0);
            xor_term(&mut upper, a, b, c);
            remaining += 1;
        }
    }
    assert_eq!(per_row, [4; 4]);
    assert_eq!(remaining, 16);
    assert_eq!(r, upper);
    let basis = quotient_basis(&r);
    assert_eq!(basis.len(), 12);
    assert_eq!(span_dimension(&r), 12);
    assert!(r.iter().all(|&x| reduce(x, &basis) == 0));
    println!("Verified all 1600 bits, 16 fixed terms and 16 residual terms. Slice dimension 12.");
    let mut labels = Vec::with_capacity(1023 * 1023);
    for a in 1..1024 {
        for b in 1..1024 {
            let m = outer(a, b);
            labels.push((reduce(m, &basis), m));
        }
    }
    labels.sort_unstable();
    assert_eq!(labels.len(), 1023 * 1023);
    assert_ne!(labels[0].0, 0);
    let mut hist = [0usize; 4];
    let mut heavy = Vec::new();
    let mut i = 0;
    while i < labels.len() {
        let mut j = i + 1;
        while j < labels.len() && labels[j].0 == labels[i].0 {
            j += 1;
        }
        assert!(j - i <= 3);
        hist[j - i] += 1;
        if j - i >= 2 {
            heavy.push(labels[i].0);
        }
        i = j;
    }
    println!(
        "Full input space. Cosets of size 1, 2 and 3 among the rank-one matrices = {:?}",
        &hist[1..]
    );
    assert_eq!(hist, [0, 1046358, 78, 5]);
    let in_coset = |q: Matrix| {
        let lo = labels.partition_point(|x| x.0 < q);
        let hi = labels.partition_point(|x| x.0 <= q);
        &labels[lo..hi]
    };
    let mut maximum = 0;
    let mut tested = 0;
    let mut candidates = std::collections::BTreeSet::new();
    for (i, &a) in heavy.iter().enumerate() {
        for (j, &b) in heavy.iter().enumerate().skip(i + 1) {
            for &c in heavy.iter().skip(j + 1) {
                if a ^ b == c {
                    continue;
                }
                let mut space = [a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c];
                let n = space.iter().map(|&q| in_coset(q).len()).sum::<usize>();
                maximum = maximum.max(n);
                tested += 1;
                if n >= 15 {
                    let matrices = space
                        .iter()
                        .flat_map(|&q| in_coset(q).iter().map(|x| x.1))
                        .collect::<Vec<_>>();
                    assert_eq!(matrices.len(), n);
                    let rnk = span_dimension(&matrices);
                    assert!(rnk < 15);
                    assert_eq!(rnk, 6);
                    space.sort_unstable();
                    candidates.insert(space);
                }
            }
        }
    }
    assert_eq!(maximum, 15);
    assert_eq!(candidates.len(), 3);
    println!(
        "Three distinct spaces attained 15 rank-one matrices. Their span dimensions were 6, 6, 6."
    );
    println!("Checked {tested} independent unordered triples. Maximum across them = {maximum}.");
    println!("Verified rank over F2 of the residual = 16. The full SS4 claim is conditional on the fixed terms.");
}

use std::collections::{BTreeMap, BTreeSet, HashMap};
type Term = (u16, u16, u16);
type Labels = HashMap<Matrix, (Matrix, Matrix)>;
fn permute((a, b, c): Term, p: [usize; 4]) -> Term {
    let (mut aa, mut bb, mut cc) = (0, 0, 0);
    for i in 0..4 {
        for j in 0..4 {
            if i <= j {
                aa |= ((a >> index(i, j)) & 1) << index(p[i], p[j]);
                bb |= ((b >> index(i, j)) & 1) << index(p[i], p[j]);
            }
            cc |= ((c >> (4 * i + j)) & 1) << (4 * p[i] + p[j]);
        }
    }
    (aa, bb, cc)
}
fn verify_pairs(terms: &[Term]) {
    let mut group = Vec::new();
    for code in 0..256usize {
        let p = [code & 3, (code >> 2) & 3, (code >> 4) & 3, code >> 6];
        let mut sorted = p;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] {
            continue;
        }
        let action: Vec<_> = terms
            .iter()
            .map(|&x| terms.iter().position(|&y| y == permute(x, p)).unwrap())
            .collect();
        assert_eq!(action.iter().collect::<BTreeSet<_>>().len(), 16);
        group.push(action);
    }
    assert_eq!(group.len(), 24);
    let mut hist = BTreeMap::new();
    let mut across = 0;
    for i in 0..16 {
        for j in i + 1..16 {
            if terms[i].2 & 0x8421 != terms[j].2 & 0x8421 {
                across += 1;
                continue;
            }
            let rep = group
                .iter()
                .map(|g| [g[i].min(g[j]), g[i].max(g[j])])
                .min()
                .unwrap();
            *hist.entry(rep).or_insert(0) += 1;
        }
    }
    assert_eq!(across, 96);
    assert_eq!(hist, BTreeMap::from([([0, 1], 12), ([0, 3], 12)]));
    println!("Pairs in different rows: {across}. Same-row orbits: {hist:?}");
}

// A zero second matrix marks a singleton. The zero matrix is never a generator.
fn enumerate_labels(r: &Tensor) -> (Labels, Vec<Matrix>) {
    let basis = quotient_basis(r);
    assert_eq!(basis.len(), 13);
    assert_eq!(span_dimension(r), 13);
    assert!(r.iter().all(|&x| reduce(x, &basis) == 0));
    let mut labels = Labels::with_capacity(1023 * 1023);
    let mut doubles = Vec::new();
    for a in 1..1024 {
        for b in 1..1024 {
            let m = outer(a, b);
            let q = reduce(m, &basis);
            assert_ne!(q, 0);
            let entry = labels.entry(q).or_default();
            if entry.0 == 0 {
                entry.0 = m
            } else {
                assert_ne!(entry.0, m);
                assert_eq!(entry.1, 0);
                entry.1 = m;
                doubles.push(q);
            }
        }
    }
    assert_eq!(labels.len() + doubles.len(), 1023 * 1023);
    doubles.sort_unstable();
    println!(
        "Slice dimension 13, singleton labels {}, double labels {}",
        labels.len() - doubles.len(),
        doubles.len()
    );
    (labels, doubles)
}

fn full_extensions(h: &[Matrix], mats: &[Matrix], r: usize, labels: &Labels) -> usize {
    let mut count = 0;
    let mut joint = mats.to_vec();
    'outer: for (&q, &(first, second)) in labels {
        // Only the least label of the affine coset can count.
        if second != 0 || h.iter().any(|&v| q ^ v < q) {
            continue;
        }
        joint.truncate(mats.len());
        joint.push(first);
        for &v in &h[1..] {
            if let Some(&(m, 0)) = labels.get(&(q ^ v)) {
                joint.push(m)
            } else {
                continue 'outer;
            }
        }
        if span_dimension(&joint) == r + h.len() {
            count += 1;
        }
    }
    count
}
#[derive(Default, Debug)]
struct Stats {
    bases: usize,
    max_r: usize,
    max_bound: usize,
    extensions: BTreeMap<(usize, usize), usize>,
}
fn check_h(span: &[Matrix], labels: &Labels, seen: &mut BTreeSet<Vec<Matrix>>, stats: &mut Stats) {
    stats.bases += 1;
    let s = span.len();
    let t = 16 / s - 1;
    let mut mats = Vec::with_capacity(2 * s);
    for q in span {
        if let Some(&(a, b)) = labels.get(q) {
            mats.push(a);
            if b != 0 {
                mats.push(b)
            }
        }
    }
    let r = span_dimension(&mats);
    stats.max_r = stats.max_r.max(r);
    let mut bound = r + t * s;
    if bound >= 17 && t > 0 {
        let mut space = span.to_vec();
        space.sort_unstable();
        assert_eq!(space[0], 0);
        if !seen.insert(space.clone()) {
            return;
        }
        let f = full_extensions(&space, &mats, r, labels);
        *stats.extensions.entry((r, f)).or_default() += 1;
        bound = r + t * (s - 1) + t.min(f);
    }
    stats.max_bound = stats.max_bound.max(bound);
    assert!(bound < 17, "unresolved H of size {s} and rank {r}");
}
fn pair_case(ts: &[Term], free: [usize; 2]) {
    let mut r = product();
    let mut upper = [0; 16];
    for (i, &(a, b, c)) in ts.iter().enumerate() {
        if free.contains(&i) {
            xor_term(&mut upper, a, b, c)
        } else {
            xor_term(&mut r, a, b, c)
        }
    }
    for (a, b, c) in CANON_C32_TERMS {
        if c & 0x8421 == 0 {
            xor_term(&mut upper, a, b, c)
        }
    }
    assert_eq!(r, upper);
    println!("Released indices {free:?} in the trace-one list. Upper bound 18 verified.");
    let (labels, d) = enumerate_labels(&r);
    let mut stats: [Stats; 3] = Default::default();
    let mut seen = BTreeSet::new();
    for (i, &a) in d.iter().enumerate() {
        for (j, &b) in d.iter().enumerate().skip(i + 1) {
            let h2 = [0, a, b, a ^ b];
            check_h(&h2, &labels, &mut seen, &mut stats[0]);
            for (k, &c) in d.iter().enumerate().skip(j + 1) {
                if h2.contains(&c) {
                    continue;
                }
                let h3 = [0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c];
                check_h(&h3, &labels, &mut seen, &mut stats[1]);
                for &e in d.iter().skip(k + 1) {
                    if h3.contains(&e) {
                        continue;
                    }
                    let mut h4 = [0u128; 16];
                    h4[..8].copy_from_slice(&h3);
                    for l in 0..8 {
                        h4[l + 8] = e ^ h3[l];
                    }
                    check_h(&h4, &labels, &mut seen, &mut stats[2]);
                }
            }
        }
    }
    for (i, s) in stats.iter().enumerate() {
        println!("h={} {s:?}", i + 2);
    }
    println!("Verified residual rank 18 for {free:?}.");
}
fn old_checks() {
    baseline();
    let ts: Vec<_> = CANON_C32_TERMS
        .into_iter()
        .filter(|t| t.2 & 0x8421 != 0)
        .collect();
    assert_eq!(ts.len(), 16);
    verify_pairs(&ts);
    pair_case(&ts, [0, 1]);
    pair_case(&ts, [0, 3]);
    println!("All 120 choices of 14 fixed reference terms require total length at least 32.");
}
// Projection test. Restrict both inputs to spans of factors in a known
// expression, then collect cosets of the output slice space.
type Index = std::collections::HashMap<u128, Vec<u128>>;
type Term3 = (u16, u16, u16);
fn support(ts: &[Term3], a: bool) -> Vec<u16> {
    let mut v = vec![0];
    for &(x, y, _) in ts {
        let w = if a { x } else { y };
        if !v.contains(&w) {
            for i in 0..v.len() {
                v.push(w ^ v[i]);
            }
        }
    }
    v
}
fn gather(xs: &[u128], map: &Index) -> Vec<u128> {
    let mut out = Vec::new();
    for x in xs {
        if let Some(v) = map.get(x) {
            out.extend_from_slice(v)
        }
    }
    out
}
fn join(h: &[u128], q: u128) -> Vec<u128> {
    h.iter().copied().chain(h.iter().map(|x| *x ^ q)).collect()
}
fn leader(h: &[u128], x: u128) -> u128 {
    h.iter().map(|&y| y ^ x).min().unwrap()
}
fn singles(h: &[u128], q: u128, map: &Index) -> Option<Vec<u128>> {
    let mut out = Vec::new();
    for &x in h {
        if let Some(v) = map.get(&(q ^ x)) {
            if v.len() != 1 {
                return None;
            }
            out.push(v[0]);
        }
    }
    Some(out)
}
// Count feasible extensions of H by singleton cosets. A coset with more
// than half its labels occupied contains a pair differing by h[1].
fn extension(h: &[u128], map: &Index, cache: &mut Index) -> bool {
    let s = h.len();
    let mut m = gather(h, map);
    let r = span_dimension(&m);
    if r + 16 - s < 17 {
        return false;
    }
    if s == 16 {
        return r >= 17;
    }
    assert!(
        (s == 8 && r <= 12) || (s == 4 && r <= 8) || (s == 2 && r <= 4),
        "s {s} r {r}"
    );
    let q = h[1];
    let pairs = cache.entry(q).or_insert_with(|| {
        map.iter()
            .filter_map(|(&x, v)| {
                if v.len() == 1 && x < (x ^ q) && map.get(&(x ^ q)).is_some_and(|w| w.len() == 1) {
                    Some(x)
                } else {
                    None
                }
            })
            .collect()
    });
    let mut good = Vec::new();
    let n = m.len();
    for &x in pairs.iter() {
        let y = leader(h, x);
        if y == 0 {
            continue;
        }
        let Some(v) = singles(h, y, map) else {
            continue;
        };
        if v.len() <= s / 2 {
            continue;
        }
        m.truncate(n);
        m.extend(v);
        let inc = span_dimension(&m) - r;
        if s == 8 {
            if r + inc >= 17 {
                return true;
            }
        } else if inc > s / 2 {
            good.push(y);
        }
    }
    good.sort_unstable();
    good.dedup();
    if s == 8 {
        return false;
    }
    if s == 4 {
        // Need two distinct cosets with increment >= 3, since 8+4+2+2 < 17.
        for (i, &x) in good.iter().enumerate() {
            for &y in &good[i + 1..] {
                let Some(z) = singles(h, x ^ y, map) else {
                    continue;
                };
                m.truncate(n);
                m.extend(singles(h, x, map).unwrap());
                m.extend(singles(h, y, map).unwrap());
                m.extend(z);
                if span_dimension(&m) >= 17 {
                    return true;
                }
            }
        }
        return false;
    }
    // Each of the seven other affine cosets supplies at most two dimensions.
    // If r is 3 we need seven gains of two. If it is 4 we need at least six.
    // Those cosets span a three-dimensional space mod H.
    if good.len() < 10 - r {
        return false;
    }
    for (i, &x) in good.iter().enumerate() {
        for (j, &y) in good.iter().enumerate().skip(i + 1) {
            for &z in &good[j + 1..] {
                if leader(h, x ^ y ^ z) == 0 {
                    continue;
                }
                let space = join(&join(&join(h, x), y), z);
                if span_dimension(&gather(&space, map)) >= 17 {
                    return true;
                }
            }
        }
    }
    false
}
fn feasible(ts: &[Term3]) -> bool {
    let mut t = [0; 16];
    for &(a, b, c) in ts {
        xor_term(&mut t, a, b, c);
    }
    let basis = quotient_basis(&t);
    assert_eq!(basis.len(), 13);
    let aa = support(ts, true);
    let bb = support(ts, false);
    assert!(aa.len().ilog2() * bb.len().ilog2() >= 17);
    let mut map = Index::new();
    for &a in &aa[1..] {
        for &b in &bb[1..] {
            let m = outer(a, b);
            let q = reduce(m, &basis);
            map.entry(q).or_default().push(m);
        }
    }
    if let Some(z) = map.get(&0) {
        assert_eq!(z.len(), 1);
        let kernel = z[0];
        for (&q, x) in map.iter_mut() {
            if q != 0 && x.len() >= 2 {
                x.sort_unstable();
                let prev = x.clone();
                x.retain(|&v| (v ^ kernel) > v || !prev.contains(&(v ^ kernel)));
            }
        }
    }
    let mut d: Vec<_> = map
        .iter()
        .filter_map(|(&q, v)| (v.len() > 1).then_some(q))
        .collect();
    d.sort_unstable();
    let mut cache = Index::new();
    for (i, &x) in d.iter().enumerate() {
        let one = [0, x];
        if extension(&one, &map, &mut cache) {
            return true;
        }
        for (j, &y) in d.iter().enumerate().skip(i + 1) {
            let two = join(&one, y);
            if extension(&two, &map, &mut cache) {
                return true;
            }
            for (k, &z) in d.iter().enumerate().skip(j + 1) {
                if two.contains(&z) {
                    continue;
                }
                let three = join(&two, z);
                let m = gather(&three, &map);
                let r = span_dimension(&m);
                if r >= 9 && extension(&three, &map, &mut cache) {
                    return true;
                }
                for &w in &d[k + 1..] {
                    if three.contains(&w) {
                        continue;
                    }
                    let mut matrices = m.clone();
                    for &q in &three {
                        if let Some(v) = map.get(&(q ^ w)) {
                            matrices.extend_from_slice(v)
                        }
                    }
                    if matrices.len() >= 17 && span_dimension(&matrices) >= 17 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

const COLUMN: u128 = 0x40100401004010040100401;
fn low_decomp(mut m: u128) -> Option<(u128, u128)> {
    let mut parts = [0u128; 2];
    for part in &mut parts {
        if m == 0 {
            break;
        }
        let row = (m.trailing_zeros() / 10) * 10;
        let p = (m >> row) & 1023;
        *part = ((m >> p.trailing_zeros()) & COLUMN) * p;
        m ^= *part;
    }
    if m == 0 {
        Some((parts[0], parts[1]))
    } else {
        None
    }
}
fn detect(t: &Tensor) -> usize {
    let bs = quotient_basis(t);
    assert_eq!(bs.len(), 14);
    let mut x = 0u128;
    let mut low = Vec::new();
    let mut simple = Vec::new();
    for i in 1usize..(1 << 14) {
        x ^= bs[i.trailing_zeros() as usize].1;
        if let Some((_a, b)) = low_decomp(x) {
            low.push(x);
            if b == 0 {
                simple.push(x)
            }
        }
    }
    if span_dimension(&low) < 10 {
        return 0;
    }
    let k = span_dimension(&simple);
    let mut dif: Index = Index::new();
    for d in low {
        let (a, b) = low_decomp(d).unwrap();
        if b == 0 {
            continue;
        }
        let w = (a >> (a.trailing_zeros() / 10 * 10)) & 1023;
        let u = (a >> w.trailing_zeros()) & COLUMN;
        let z = (b >> (b.trailing_zeros() / 10 * 10)) & 1023;
        let v = (b >> z.trailing_zeros()) & COLUMN;
        assert!(a == u * w && b == v * z);
        for r in [a, u * (w ^ z), v * (w ^ z)] {
            let q = reduce(r, &bs);
            if q != 0 {
                dif.entry(q).or_default().push(d);
            }
        }
    }
    let mut entries: Vec<_> = dif
        .iter()
        .filter_map(|(&q, z)| {
            let r = span_dimension(&[simple.as_slice(), z.as_slice()].concat()) - k;
            (r > 0).then_some((r, q))
        })
        .collect();
    entries.sort_unstable_by(|a, b| b.cmp(a));
    if entries.iter().take(7).map(|p| p.0).sum::<usize>() + k < 10 {
        return 1;
    }
    let mut cache: Option<Index> = None;
    let mut checked = false;
    let mut w = std::collections::HashMap::new();
    for &(value, q) in &entries {
        w.insert(q, value);
    }
    let weight = |q| w.get(&q).copied().unwrap_or(0);
    for (i, &(aw, a)) in entries.iter().enumerate() {
        assert!(k + aw < 10, "unresolved 1-space");
        for (j, &(bw, b)) in entries.iter().enumerate().skip(i + 1) {
            let ab = k + aw + bw + weight(a ^ b);
            assert!(ab < 10, "unresolved 2-space");
            for &(cw, c) in &entries[j + 1..] {
                if c == a ^ b {
                    continue;
                }
                let score = ab + cw + weight(c ^ a) + weight(c ^ b) + weight(c ^ a ^ b);
                if score < 10 {
                    continue;
                }
                let mut all = simple.clone();
                for key in [a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c] {
                    if let Some(ds) = dif.get(&key) {
                        all.extend(ds);
                    }
                }
                if span_dimension(&all) >= 10 {
                    checked = true;
                    let labels = cache.get_or_insert_with(|| {
                        let mut labs = Index::new();
                        // In these projections A lives on the six off-diagonal entries.
                        for i in 1u16..1024 {
                            if i & 0x291 != 0 {
                                continue;
                            }
                            for j in 1..1024 {
                                let m = outer(i, j);
                                let q = reduce(m, &bs);
                                labs.entry(q).or_default().push(m);
                            }
                        }
                        labs
                    });
                    let mut mats = Vec::new();
                    for q in [0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c] {
                        if let Some(v) = labels.get(&q) {
                            mats.extend(v)
                        }
                    }
                    if span_dimension(&mats) >= 17 {
                        return 4;
                    }
                }
            }
        }
    }
    if checked {
        3
    } else {
        2
    }
}

fn representatives(fixed: &[Term]) -> (Vec<[usize; 3]>, Vec<[usize; 4]>) {
    let mut group = Vec::new();
    for code in 0..256usize {
        let p = [code & 3, (code >> 2) & 3, (code >> 4) & 3, code >> 6];
        let mut sorted = p;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] {
            continue;
        }
        let action: Vec<_> = fixed
            .iter()
            .map(|&x| fixed.iter().position(|&y| y == permute(x, p)).unwrap())
            .collect();
        assert_eq!(action.iter().collect::<BTreeSet<_>>().len(), 16);
        group.push(action);
    }
    assert_eq!(group.len(), 24);
    let mut reps = BTreeMap::new();
    let mut covered = [0usize; 17];
    for mask in 0u32..65536 {
        let mut rows: [Vec<usize>; 4] = Default::default();
        for i in 0..16 {
            if (mask >> i) & 1 != 0 {
                rows[((fixed[i].2 & 0x8421).trailing_zeros() / 5) as usize].push(i);
            }
        }
        let mut sizes: Vec<_> = rows.iter().map(Vec::len).filter(|&n| n > 1).collect();
        sizes.sort();
        if !matches!(sizes.as_slice(), [] | [2] | [3] | [2, 2] | [4]) {
            continue;
        }
        covered[mask.count_ones() as usize] += 1;
        if rows.iter().any(|r| r.len() == 1) {
            continue;
        }
        let ids: Vec<_> = rows.concat();
        let rep = group
            .iter()
            .map(|g| {
                let mut p: Vec<_> = ids.iter().map(|&i| g[i]).collect();
                p.sort_unstable();
                p
            })
            .min()
            .unwrap();
        *reps.entry(rep).or_insert(0usize) += 1;
    }
    assert_eq!(&covered[..6], &[1, 16, 120, 560, 1820, 4080]);
    let mut full_rows = 0;
    let mut triples = Vec::new();
    let mut quads = Vec::new();
    let mut count = [0; 5];
    for (ids, n) in reps {
        count[ids.len()] += n;
        match ids.len() {
            0 | 2 => {}
            3 => triples.push(ids.try_into().unwrap()),
            4 => {
                if fixed[ids[0]].2 & 0x8421 == fixed[ids[3]].2 & 0x8421 {
                    assert_eq!(ids, [0, 1, 2, 3]);
                    full_rows += n;
                } else {
                    quads.push(ids.try_into().unwrap())
                }
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(count, [1, 0, 24, 16, 220]);
    assert_eq!(full_rows, 4);
    assert_eq!(triples.len(), 2);
    assert_eq!(quads.len(), 13);
    println!(
        "Counts in tested patterns by number of releases 0 to 5: {:?}",
        &covered[..6]
    );
    (triples, quads)
}
const DIAGONAL: u16 = 0x291;
fn check_release(fixed: &[Term], res: &[Term], ids: &[usize]) -> Vec<u16> {
    let mut row_b = [0u16; 4];
    let mut r = product();
    let mut upper = [0; 16];
    for &(a, b, c) in res {
        xor_term(&mut upper, a, b, c);
    }
    for (i, &(a, b, c)) in fixed.iter().enumerate() {
        if ids.contains(&i) {
            let j = ((c & 0x8421).trailing_zeros() / 5) as usize;
            row_b[j] ^= b;
            xor_term(&mut upper, a, b, c);
        } else {
            xor_term(&mut r, a, b, c)
        }
    }
    assert_eq!(upper, r);
    let mut axes = Vec::new();
    for i in 0..4 {
        let coord = index(i, i);
        let b = ((r[5 * i] >> (10 * coord)) & 1023) as u16;
        assert_eq!(b, row_b[i]);
        if b != 0 {
            axes.push(1 << coord)
        }
    }
    for &i in ids {
        assert!(axes.contains(&(fixed[i].0 & DIAGONAL)))
    }
    axes
}
fn two_pairs(fixed: &[Term], res: &[Term], ids: [usize; 4]) -> [usize; 4] {
    let axes = check_release(fixed, res, &ids);
    assert_eq!(axes.len(), 2);
    let choices = support(res, true);
    let mut stats = [0; 4];
    let mut base = [0; 16];
    for &(a, b, c) in res {
        xor_term(&mut base, a, b, c);
    }
    for &x in &choices {
        for &y in &choices {
            let mut t = base;
            for &i in &ids {
                let (a, b, c) = fixed[i];
                let diag = a & DIAGONAL;
                let new = (a ^ diag) ^ if diag == axes[0] { x } else { y };
                assert_eq!(new & DIAGONAL, 0);
                xor_term(&mut t, new, b, c);
            }
            let stage = detect(&t);
            assert!(stage < 4, "unresolved {ids:?} {x} {y}");
            stats[stage] += 1;
        }
    }
    stats
}
fn projection_tests() {
    let fixed: Vec<_> = CANON_C32_TERMS
        .into_iter()
        .filter(|t| t.2 & 0x8421 != 0)
        .collect();
    let residual: Vec<_> = CANON_C32_TERMS
        .into_iter()
        .filter(|t| t.2 & 0x8421 == 0)
        .collect();
    let choices = support(&residual, true);
    assert_eq!(choices.len(), 64);
    assert!(choices.iter().all(|v| v & DIAGONAL == 0));
    let (triples, quads) = representatives(&fixed);
    for pair in [[0, 1], [0, 3]] {
        let mut ts = residual.clone();
        ts.extend(pair.map(|i| fixed[i]));
        assert!(!feasible(&ts));
        println!("Independent restricted-input check passed for {pair:?}.");
    }
    for ids in triples {
        let axes = check_release(&fixed, &residual, &ids);
        assert_eq!(axes.len(), 1);
        for &v in &choices {
            let mut ts = residual.clone();
            ts.extend(ids.map(|i| {
                let (a, b, c) = fixed[i];
                (a ^ axes[0] ^ v, b, c)
            }));
            assert!(!feasible(&ts), "unresolved {ids:?} {v}");
        }
        println!(
            "Three released in one row {ids:?}: all 64 substitutions passed. Residual rank 19."
        );
    }
    let mut totals = [0; 4];
    std::thread::scope(|s| {
        let mut workers = vec![];
        for &ids in &quads {
            let (ts, res) = (&fixed, &residual);
            workers.push(s.spawn(move || two_pairs(ts, res, ids)));
        }
        for (ids, handle) in quads.iter().zip(workers) {
            let stats = handle.join().unwrap();
            assert_eq!(stats.iter().sum::<usize>(), 4096);
            for i in 0..4 {
                totals[i] += stats[i]
            }
            println!("Two pairs {ids:?}: exclusions by stage {stats:?}");
        }
    });
    assert_eq!(totals.iter().sum::<usize>(), 53248);
    println!("Two pairs in distinct rows: all 53248 substitutions passed. Residual rank 20. Stage totals {totals:?}");
}
fn project_row(fixed: &[Term], res: &[Term], a: u16, b: u16) -> Vec<Term> {
    let mut ts = res.to_vec();
    for &(x, y, z) in &fixed[..4] {
        ts.push((x ^ 1 ^ a, if y.count_ones() & 1 == 1 { b } else { y }, z));
    }
    ts
}
fn group4() {
    let fixed: Vec<_> = CANON_C32_TERMS
        .into_iter()
        .filter(|t| t.2 & 0x8421 != 0)
        .collect();
    let residual: Vec<_> = CANON_C32_TERMS
        .into_iter()
        .filter(|t| t.2 & 0x8421 == 0)
        .collect();
    assert_eq!(check_release(&fixed, &residual, &[0, 1, 2, 3]), [1]);
    let mut diag = [0u128; 10];
    for &(a, b, c) in &fixed[..4] {
        assert_eq!(a & DIAGONAL, 1);
        for (i, col) in diag.iter_mut().enumerate() {
            if b >> i & 1 != 0 {
                *col ^= c as u128
            }
        }
    }
    assert_eq!(span_dimension(&diag), 4);
    assert_eq!(fixed[3], (15, 14, 15));
    assert!(fixed[..3]
        .iter()
        .chain(&residual)
        .all(|t| t.1.count_ones() % 2 == 0));
    let even = support(&residual, false);
    assert_eq!(even.len(), 512);
    assert_eq!(project_row(&fixed, &residual, 14, 0).last().unwrap().0, 0);
    let all = std::env::args().any(|arg| arg == "--all-row");
    let mut cases = BTreeMap::new();
    let perms = [
        [0, 1, 2, 3],
        [0, 1, 3, 2],
        [0, 2, 3, 1],
        [0, 2, 1, 3],
        [0, 3, 2, 1],
        [0, 3, 1, 2],
    ];
    for a in support(&residual, true) {
        if a == 14 {
            continue;
        }
        for &b in &even {
            let rep = perms
                .iter()
                .map(|&p| {
                    let (u, v, _) = permute((a, b, 0), p);
                    (u, v)
                })
                .min()
                .unwrap();
            *cases
                .entry(if all { (a, b) } else { rep })
                .or_insert(0usize) += 1;
        }
    }
    assert_eq!(cases.values().sum::<usize>(), 32256);
    assert_eq!(cases.len(), if all { 32256 } else { 5864 });
    println!("Whole row: testing {} substitutions.", cases.len());
    let keys = cases.keys().copied().collect::<Vec<_>>();
    std::thread::scope(|s| {
        let mut workers = vec![];
        for id in 0..16 {
            let (ts, res, keys) = (&fixed, &residual, &keys);
            workers.push(s.spawn(move || {
                let mut un = vec![];
                for &(a, b) in keys.iter().skip(id).step_by(16) {
                    let t = project_row(ts, res, a, b);
                    if feasible(&t) {
                        un.push((a, b));
                    }
                }
                un
            }));
        }
        let mut unsolved = vec![];
        for handle in workers {
            unsolved.extend(handle.join().unwrap())
        }
        assert!(unsolved.is_empty(), "unresolved substitutions {unsolved:?}");
        println!("Whole row residual rank 20. No completion of length <=31 with 12 or more fixed reference triples.");
    });
}

// Plant a rank-17 cover of a slice space by prescribing the quotient labels
// of 17 independent simple matrices. The non-pivot columns give a basis of
// the kernel of the prescribed label map. These instances test acceptance.
fn planted(labels: &[usize], nd: usize) -> Vec<Term> {
    let count = labels.len();
    assert!(count == 17 || count == 18);
    let mut state = 0x789abcdef0004567u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u16
    };
    let mut ts = Vec::new();
    let mut matrices = Vec::new();
    while ts.len() < count {
        let a = next() & 1023 & !DIAGONAL;
        let b = next() & 1023;
        let x = outer(a, b);
        matrices.push(x);
        if span_dimension(&matrices) < matrices.len() {
            matrices.pop();
            continue;
        }
        ts.push((a, b, 0));
    }
    for i in 0..nd {
        assert_eq!(labels[i], 1 << i);
    }
    for i in nd..count {
        let col = 1u16 << (i - nd);
        ts[i].2 = col;
        for j in 0..nd {
            if labels[i] >> j & 1 != 0 {
                ts[j].2 ^= col;
            }
        }
    }
    ts
}
fn controls() {
    for h in 1..=4 {
        let mut labels = vec![1, 2, 4, 8];
        labels.extend(
            (1..=15usize)
                .filter(|x| !x.is_power_of_two())
                .take(9usize.min(13 - h)),
        );
        if h <= 2 {
            labels.extend([14, 15]);
        }
        if h == 3 {
            labels.push(14);
        }
        if h == 1 {
            labels.extend([1, 1]);
        } else {
            for i in 0..h {
                labels.push(1 << i);
            }
        }
        let ts = planted(&labels, 4);
        assert!(feasible(&ts), "positive control h={h}");
    }
    let labels = [1, 2, 4, 3, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 1, 2, 4];
    let mut t = [0; 16];
    for (a, b, c) in planted(&labels, 3) {
        xor_term(&mut t, a, b, c);
    }
    assert_eq!(detect(&t), 4);
    println!(
        "Planted rank-17 covers accepted for all four H dimensions and the two-pair detector."
    );
}
// Matrix labels live in the quotient by L. Values of matrices are stored
// modulo the smaller space K spanned by the simple matrices already in L.
const ROWS: [usize; 6] = [1, 2, 3, 5, 6, 8];
fn pack(x: u128) -> u64 {
    let mut out = 0;
    for (i, &j) in ROWS.iter().enumerate() {
        out |= (((x >> (10 * j)) & 1023) as u64) << (10 * i);
    }
    out
}
#[derive(Default, Clone)]
struct Echelon {
    v: [u64; 32],
    hi: [u64; 32],
    n: usize,
}
impl Echelon {
    fn rem(&self, mut x: u64) -> u64 {
        for i in 0..self.n {
            if x & self.hi[i] != 0 {
                x ^= self.v[i]
            }
        }
        x
    }
    fn add(&mut self, x: u64) {
        let y = self.rem(x);
        if y == 0 {
            return;
        }
        self.hi[self.n] = y & y.wrapping_neg();
        self.v[self.n] = y;
        self.n += 1;
    }
}
const MANY: u64 = 1u64 << 63;
const BITS: usize = 17;
const CAP: usize = 1 << BITS;
struct LabelTable {
    cells: Vec<(u64, u64)>,
    heavy: Vec<u64>,
    lists: Vec<Vec<u64>>,
    used: Vec<u64>,
    k: usize,
    // Lazily recorded pairs of singleton labels differing by a given heavy label.
    cache: std::collections::BTreeMap<u64, Vec<u64>>,
}
impl LabelTable {
    fn new() -> Self {
        Self {
            cells: vec![(0, 0); CAP],
            heavy: vec![],
            lists: vec![],
            used: Vec::with_capacity(65000),
            k: 0,
            cache: Default::default(),
        }
    }
    #[inline(always)]
    fn pos(&self, q: u64) -> usize {
        let mut i = (q.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - BITS)) as usize;
        while self.cells[i].0 != 0 && self.cells[i].0 != q {
            i = (i + 1) & (CAP - 1);
        }
        i
    }
    #[inline(always)]
    fn get(&self, q: u64) -> u64 {
        if q == 0 {
            0
        } else {
            self.cells[self.pos(q)].1
        }
    }
    fn insert(&mut self, q: u64, m: u64) {
        if q == 0 {
            return;
        }
        let i = self.pos(q);
        let v = self.cells[i].1;
        if v == 0 {
            self.cells[i] = (q, m);
            self.used.push(q);
        } else if v == m {
            return;
        } else if v & MANY == 0 {
            self.cells[i].1 = MANY | self.lists.len() as u64;
            self.lists.push(vec![v, m]);
            self.heavy.push(q);
        } else {
            let a = &mut self.lists[(v ^ MANY) as usize];
            if !a.contains(&m) {
                a.push(m);
            }
        }
    }
    fn fill(&mut self, ts: &[Term]) {
        self.cells.fill((0, 0));
        self.used.clear();
        self.cache.clear();
        self.lists.clear();
        self.heavy.clear();
        let mut t = [0; 16];
        for &(a, b, c) in ts {
            assert_eq!(a & DIAGONAL, 0);
            xor_term(&mut t, a, b, c);
        }
        let mut sl = Echelon::default();
        for x in t {
            sl.add(pack(x));
        }
        assert_eq!(sl.n, 14);
        let mut k = Echelon::default();
        let mut x = 0u64;
        let mut pairs = 0;
        for i in 1usize..(1 << 14) {
            x ^= sl.v[i.trailing_zeros() as usize];
            if let Some((_, b)) = low_decomp(x as u128) {
                if b == 0 {
                    k.add(x)
                } else {
                    pairs += 1;
                }
            }
        }
        self.k = k.n;
        assert!(k.n <= 2);
        // The 15 possible nonzero labels can supply at most one generator
        // each, plus differences of rank at most two inside L.
        if k.n + pairs < 3 {
            return;
        }
        let mut cols = [0u64; 10];
        let mut proj = [0u64; 10];
        for a in 1u64..64 {
            let mut scatter = 0;
            for j in 0..6 {
                scatter |= ((a >> j) & 1) << (10 * j);
            }
            for j in 0..10 {
                cols[j] = sl.rem(scatter << j);
                proj[j] = k.rem(scatter << j);
            }
            let (mut label, mut mat) = (0u64, 0u64);
            for i in 1usize..1024 {
                let j = i.trailing_zeros() as usize;
                label ^= cols[j];
                mat ^= proj[j];
                self.insert(label, mat);
            }
        }
    }
    fn add_value(&self, e: &mut Echelon, v: u64) {
        if v & MANY == 0 {
            if v != 0 {
                e.add(v);
            }
        } else {
            for &m in &self.lists[(v ^ MANY) as usize] {
                e.add(m);
            }
        }
    }
    fn fill_rank(&self, labels: &[u64]) -> Echelon {
        let mut e = Echelon::default();
        for &q in labels {
            self.add_value(&mut e, self.get(q));
        }
        e
    }
    fn gain(&self, h: &[u64], z: u64, base: &Echelon) -> Option<usize> {
        let mut e = base.clone();
        for &q in h {
            let v = self.get(z ^ q);
            if v & MANY != 0 {
                return None;
            }
            if v != 0 {
                e.add(v);
            }
        }
        Some(e.n - base.n)
    }
    fn extension(&mut self, h: &[u64], base: &Echelon, stats: &mut Counts) -> bool {
        let s = h.len();
        let r = self.k + base.n;
        if r + 16 - s < 18 {
            return false;
        }
        if s == 16 {
            return r >= 18;
        }
        if s == 8 && r > 16 || s == 4 && r > 11 || s == 2 && r > 7 {
            stats.high += 1;
            return true;
        }
        stats.scans[s.trailing_zeros() as usize] += 1;
        let exceptional = s == 8 && r >= 14 || s == 4 && r >= 10;
        let dirs = if exceptional { &h[1..] } else { &h[1..2] };
        let mut good = Vec::new();
        for &d in dirs {
            if !self.cache.contains_key(&d) {
                let mut pairs = Vec::new();
                for &x in &self.used {
                    if x < x ^ d && self.get(x) < MANY && (1..MANY).contains(&self.get(x ^ d)) {
                        pairs.push(x);
                    }
                }
                self.cache.insert(d, pairs);
            }
            for &x in &self.cache[&d] {
                let z = h.iter().map(|&v| x ^ v).min().unwrap();
                if z == 0 {
                    continue;
                }
                if let Some(n) = self.gain(h, z, base) {
                    if s == 8 {
                        if r + n >= 18 {
                            return true;
                        }
                    } else if n > s / 2 || exceptional && n >= 2 {
                        good.push(z);
                    }
                }
            }
        }
        good.sort_unstable();
        good.dedup();
        if s == 8 {
            return false;
        }
        if s == 4 {
            // At least two increments >=3, as 9 + 4 + 2 + 2 < 18.
            for (i, &x) in good.iter().enumerate() {
                for &y in &good[i + 1..] {
                    let mut e = base.clone();
                    for z in [x, y, x ^ y] {
                        for v in h {
                            self.add_value(&mut e, self.get(z ^ v));
                        }
                    }
                    if self.k + e.n >= 18 {
                        return true;
                    }
                }
            }
            return false;
        }
        // At least 11-r >= 4 increments of two, spanning the quotient.
        if good.len() < 11 - r {
            return false;
        }
        for (i, &x) in good.iter().enumerate() {
            for (j, &y) in good.iter().enumerate().skip(i + 1) {
                for &z in &good[j + 1..] {
                    if h.contains(&(x ^ y ^ z)) {
                        continue;
                    }
                    let mut e = base.clone();
                    for t in [x, y, z, x ^ y, x ^ z, y ^ z, x ^ y ^ z] {
                        for v in h {
                            self.add_value(&mut e, self.get(t ^ v));
                        }
                    }
                    if self.k + e.n >= 18 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn search18(&mut self, stats: &mut Counts) -> bool {
        stats.n += 1;
        stats.ks[self.k] += 1;
        let mut d = self.heavy.clone();
        d.sort_unstable_by_key(|&q| self.lists[(self.get(q) ^ MANY) as usize].len());
        stats.max = stats.max.max(d.len());
        for (i, &a) in d.iter().enumerate() {
            let one = [0, a];
            let r1 = self.fill_rank(&one);
            if self.extension(&one, &r1, stats) {
                return true;
            }
            for (j, &b) in d.iter().enumerate().skip(i + 1) {
                let two = [0, a, b, a ^ b];
                let r2 = self.fill_rank(&two);
                if self.extension(&two, &r2, stats) {
                    return true;
                }
                for (k, &c) in d.iter().enumerate().skip(j + 1) {
                    if two.contains(&c) {
                        continue;
                    }
                    let three = [0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c];
                    let r3 = self.fill_rank(&three);
                    if self.extension(&three, &r3, stats) {
                        return true;
                    }
                    for &e in &d[k + 1..] {
                        if three.contains(&e) {
                            continue;
                        }
                        let mut current = r3.clone();
                        for q in three {
                            self.add_value(&mut current, self.get(q ^ e));
                        }
                        if current.n + self.k >= 18 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}
#[derive(Debug, Default)]
struct Counts {
    n: usize,
    ks: [usize; 3],
    max: usize,
    scans: [usize; 4],
    high: usize,
}

fn patterns(fixed: &[Term], sizes: &[usize]) -> BTreeMap<Vec<usize>, usize> {
    let mut group = vec![];
    for code in 0..256usize {
        let p = [code & 3, code >> 2 & 3, code >> 4 & 3, code >> 6];
        let mut sorted = p;
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3] {
            continue;
        }
        let action: Vec<_> = fixed
            .iter()
            .map(|&x| fixed.iter().position(|&y| y == permute(x, p)).unwrap())
            .collect();
        assert_eq!(action.iter().collect::<BTreeSet<_>>().len(), 16);
        group.push(action);
    }
    assert_eq!(group.len(), 24);
    let mut reps = BTreeMap::new();
    for mask in 0u32..65536 {
        if mask.count_ones() as usize != sizes.iter().sum::<usize>() {
            continue;
        }
        let ids: Vec<_> = (0..16).filter(|i| mask & (1 << i) != 0).collect();
        let mut rows = [0; 4];
        for &i in &ids {
            let diag = fixed[i].2 & 0x8421;
            assert!(diag.is_power_of_two());
            let j = diag.trailing_zeros() as usize / 5;
            assert_eq!(fixed[i].0 & DIAGONAL, 1 << index(j, j));
            rows[j] += 1;
        }
        rows.sort_unstable();
        if rows
            .iter()
            .copied()
            .filter(|n| *n > 0)
            .ne(sizes.iter().copied())
        {
            continue;
        }
        let key = group
            .iter()
            .map(|g| {
                let mut p: Vec<_> = ids.iter().map(|&i| g[i]).collect();
                p.sort_unstable();
                p
            })
            .min()
            .unwrap();
        *reps.entry(key).or_default() += 1usize;
    }
    reps
}
fn inputs() -> (Vec<Term>, Vec<Term>) {
    let (fixed, res): (Vec<_>, Vec<_>) =
        CANON_C32_TERMS.into_iter().partition(|t| t.2 & 0x8421 != 0);
    assert_eq!((fixed.len(), res.len()), (16, 16));
    let ch = support(&res, true);
    assert_eq!(ch.len(), 64);
    assert!(ch.iter().all(|x| x & DIAGONAL == 0));
    (fixed, res)
}
fn controls5() {
    let mut tab = LabelTable::new();
    for h in 1usize..=4 {
        for k in 0usize..=2 {
            let mut labels = vec![1, 2, 4, 8];
            labels.extend(
                (1..=15usize)
                    .filter(|x| !x.is_power_of_two())
                    .take((14 - h - k).min(11)),
            );
            labels.extend(vec![0; k]);
            for j in 0..18 - labels.len() {
                labels.push(1 << (j % h));
            }
            let ts = planted(&labels, 4);
            tab.fill(&ts);
            let mut seen = Counts::default();
            assert_eq!(tab.k, k);
            assert!(tab.search18(&mut seen));
            assert_eq!(seen.high, 0);
        }
    }
    println!("Passed 12 planted covers of size 18.");
}
fn run5(ids: &[usize]) -> Counts {
    let (fixed, res) = inputs();
    let axes = check_release(&fixed, &res, ids);
    assert_eq!(axes.len(), 2);
    let ch = support(&res, true);
    let mut stats = Counts::default();
    let mut tab = LabelTable::new();
    for &x in &ch {
        for &y in &ch {
            let mut ts = res.clone();
            for &i in ids {
                let (a, b, c) = fixed[i];
                let d = a & DIAGONAL;
                ts.push((a ^ d ^ (if d == axes[0] { x } else { y }), b, c));
            }
            tab.fill(&ts);
            assert!(!tab.search18(&mut stats), "unresolved {ids:?} {x} {y}");
        }
    }
    assert_eq!(stats.n, 4096);
    assert_eq!(stats.high, 0);
    stats
}
fn five() {
    let reps = patterns(&inputs().0, &[2, 3]);
    assert_eq!((reps.len(), reps.values().sum::<usize>()), (14, 288));
    std::thread::scope(|s| {
        let jobs: Vec<_> = reps
            .iter()
            .map(|(ids, n)| (ids, n, s.spawn(move || run5(ids))))
            .collect();
        for (ids, n, j) in jobs {
            println!("3+2 {ids:?} x{n} {:?}", j.join().unwrap());
        }
    });
    println!("3+2 passed, 57344 substitutions. Five releases covered: 4080+288 = 4368 of 4368.");
}

const ONE: u64 = 0x4010040100401;
fn scatter6(a: usize) -> u64 {
    (0..6).map(|j| ((a as u64 >> j) & 1) << (10 * j)).sum()
}
fn gather6(u: u64) -> usize {
    (0..6).map(|j| ((u as usize >> (10 * j)) & 1) << j).sum()
}
fn eliminate(x: u64, b: u64) -> (u64, u64) {
    if b == 0 {
        return (x, 0);
    }
    let u = (x >> b.trailing_zeros()) & ONE;
    (x ^ (u * b), u)
}
fn low6(mut x: u64) -> Option<(u64, u64)> {
    let mut cols = [0u64; 2];
    for col in &mut cols {
        if x == 0 {
            break;
        }
        let row = x.trailing_zeros() / 10 * 10;
        let p = (x >> row) & 1023;
        *col = (x >> p.trailing_zeros()) & ONE;
        x ^= *col * p;
    }
    (x == 0).then_some((cols[0], cols[1]))
}
#[derive(Copy, Clone, Debug, Default)]
struct Shift {
    m: u64,
    b: [u64; 3],
}
impl std::ops::BitXorAssign for Shift {
    fn bitxor_assign(&mut self, other: Self) {
        self.m ^= other.m;
        for i in 0..3 {
            self.b[i] ^= other.b[i]
        }
    }
}
fn shifts(ids: &[usize]) -> Vec<Shift> {
    let (fixed, res) = inputs();
    let axes = check_release(&fixed, &res, ids);
    assert_eq!(axes.len(), 3);
    let mut t = [0; 16];
    for (a, b, c) in res {
        xor_term(&mut t, a, b, c);
    }
    let mut sl = [Shift::default(); 16];
    for &i in ids {
        let (a, b, c) = fixed[i];
        let d = a & DIAGONAL;
        let j = axes.iter().position(|&e| e == d).unwrap();
        xor_term(&mut t, a ^ d, b, c);
        for k in 0..16 {
            if c & (1 << k) != 0 {
                sl[k].b[j] ^= b as u64;
            }
        }
    }
    for i in 0..16 {
        sl[i].m = pack(t[i]);
    }
    let sl: Vec<_> = sl
        .into_iter()
        .filter(|s| s.m != 0 || s.b != [0; 3])
        .collect();
    assert_eq!(sl.len(), 15);
    sl
}
fn prepare6(sl: &[Shift]) -> Vec<Shift> {
    let mut pool = vec![];
    let mut s = Shift::default();
    for j in 1usize..(1 << 15) {
        s ^= sl[j.trailing_zeros() as usize];
        let [a, b, c] = s.b;
        let (x, _) = eliminate(s.m, c);
        let b = eliminate(b, c).0;
        let a = eliminate(a, c).0;
        let (x, _) = eliminate(x, b);
        let a = eliminate(a, b).0;
        if low6(eliminate(x, a).0).is_some() {
            pool.push(s)
        }
    }
    pool
}
fn bucket(pool: &[Shift], i: usize, low: &mut [Vec<u64>]) {
    let v = scatter6(i);
    for l in low.iter_mut() {
        l.clear();
    }
    for &Shift { m, b: [a, b, c] } in pool {
        let x = m ^ v * a;
        let (w, _) = eliminate(x, c);
        if low6(eliminate(w, eliminate(b, c).0).0).is_none() {
            continue;
        }
        for j in 0..64 {
            let y = x ^ scatter6(j) * b;
            let (w, u) = eliminate(y, c);
            let Some((p, q)) = low6(w) else { continue };
            if c == 0 || q == 0 {
                for k in 0..64 {
                    low[64 * j + k].push(y ^ scatter6(k) * c);
                }
            } else {
                for r in [u, u ^ p, u ^ q, u ^ p ^ q] {
                    low[64 * j + gather6(r)].push(y ^ r * c);
                }
            }
        }
    }
}
fn unpack(x: u64) -> u128 {
    let mut out = 0;
    for (i, &j) in ROWS.iter().enumerate() {
        out |= (((x >> (10 * i)) & 1023) as u128) << (10 * j);
    }
    out
}
fn t6(sl: &[Shift], i: usize, j: usize, k: usize) -> Tensor {
    let mut t = [0; 16];
    for (m, s) in t.iter_mut().zip(sl) {
        let [a, b, c] = s.b;
        *m = unpack(s.m ^ scatter6(i) * a ^ scatter6(j) * b ^ scatter6(k) * c);
    }
    t
}
fn full6(t: &Tensor) -> Vec<u64> {
    let mut l = vec![];
    let mut x = 0u128;
    for i in 1usize..(1 << 15) {
        x ^= t[i.trailing_zeros() as usize];
        if low_decomp(x).is_some() {
            l.push(pack(x));
        }
    }
    l.sort_unstable();
    l
}
fn detect6(t: &Tensor, ls: &[u64]) -> usize {
    let bs = quotient_basis(t);
    assert_eq!(bs.len(), 15);
    let low: Vec<u128> = ls.iter().map(|&x| unpack(x)).collect();
    let simple: Vec<_> = low
        .iter()
        .copied()
        .filter(|&x| low_decomp(x).unwrap().1 == 0)
        .collect();
    let k = span_dimension(&simple);
    let mut dif: Index = Index::new();
    for d in low {
        let (a, b) = low_decomp(d).unwrap();
        if b == 0 {
            continue;
        }
        let w = (a >> (a.trailing_zeros() / 10 * 10)) & 1023;
        let u = (a >> w.trailing_zeros()) & COLUMN;
        let z = (b >> (b.trailing_zeros() / 10 * 10)) & 1023;
        let v = (b >> z.trailing_zeros()) & COLUMN;
        assert!(a == u * w && b == v * z);
        for r in [a, u * (w ^ z), v * (w ^ z)] {
            let q = reduce(r, &bs);
            if q != 0 {
                dif.entry(q).or_default().push(d);
            }
        }
    }
    let mut entries: Vec<_> = dif
        .iter()
        .filter_map(|(&q, z)| {
            let r = span_dimension(&[simple.as_slice(), z.as_slice()].concat()) - k;
            (r > 0).then_some((r, q))
        })
        .collect();
    entries.sort_unstable_by(|a, b| b.cmp(a));
    if entries.iter().take(7).map(|p| p.0).sum::<usize>() + k < 11 {
        return 1;
    }
    let mut cache: Option<Index> = None;
    let mut checked = false;
    let mut w = std::collections::HashMap::new();
    for &(value, q) in &entries {
        w.insert(q, value);
    }
    let weight = |q| w.get(&q).copied().unwrap_or(0);
    for (i, &(aw, a)) in entries.iter().enumerate() {
        if k + aw >= 11 {
            return 5;
        }
        for (j, &(bw, b)) in entries.iter().enumerate().skip(i + 1) {
            let ab = k + aw + bw + weight(a ^ b);
            if ab >= 11 {
                let mut xx = simple.clone();
                for label in [a, b, a ^ b] {
                    if let Some(z) = dif.get(&label) {
                        xx.extend(z);
                    }
                }
                if span_dimension(&xx) >= 11 {
                    return 6;
                }
            }
            for &(cw, c) in &entries[j + 1..] {
                if c == a ^ b {
                    continue;
                }
                let score = ab + cw + weight(c ^ a) + weight(c ^ b) + weight(c ^ a ^ b);
                if score < 11 {
                    continue;
                }
                let mut all = simple.clone();
                for key in [a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c] {
                    if let Some(ds) = dif.get(&key) {
                        all.extend(ds);
                    }
                }
                if span_dimension(&all) >= 11 {
                    checked = true;
                    let labels = cache.get_or_insert_with(|| {
                        let mut labs = Index::new();
                        // In these projections A lives on the six off-diagonal entries.
                        for i in 1u16..1024 {
                            if i & 0x291 != 0 {
                                continue;
                            }
                            for j in 1..1024 {
                                let m = outer(i, j);
                                let q = reduce(m, &bs);
                                labs.entry(q).or_default().push(m);
                            }
                        }
                        labs
                    });
                    let mut mats = Vec::new();
                    for q in [0, a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c] {
                        if let Some(v) = labels.get(&q) {
                            mats.extend(v)
                        }
                    }
                    if span_dimension(&mats) >= 18 {
                        return 4;
                    }
                }
            }
        }
    }
    if checked {
        3
    } else {
        2
    }
}

fn mask_delta(x: [usize; 3], y: [usize; 3]) -> Option<usize> {
    let d: Vec<_> = (0..3).map(|i| x[i] ^ y[i]).filter(|t| *t != 0).collect();
    if d.is_empty() {
        return None;
    }
    d.iter().all(|&q| q == d[0]).then_some(d[0])
}
fn check_exception(ids: &[usize], sl: &[Shift], a: [usize; 3], miss: &[[usize; 3]]) {
    let (fixed, _) = inputs();
    let mut diag = [0; 16];
    for &idx in ids {
        let (x, b, c) = fixed[idx];
        xor_term(&mut diag, x & DIAGONAL, b, c);
    }
    assert_eq!(span_dimension(&diag), 6);
    let dirs = miss
        .iter()
        .filter_map(|&b| mask_delta(a, b))
        .collect::<BTreeSet<_>>();
    assert!(dirs.len() <= 1);
    let d = dirs.iter().copied().next().unwrap_or(0);
    let mut t = t6(sl, a[0], a[1], a[2]);
    for x in &mut t {
        let r = pack(*x);
        *x = unpack(if d == 0 {
            r
        } else {
            r ^ (scatter6(d) * ((r >> (10 * d.trailing_zeros())) & 1023))
        });
    }
    let bs = quotient_basis(&t);
    let dim = bs.len();
    let mut groups = Index::new();
    for x in 1..64 {
        if d != 0 && (x & (d & d.wrapping_neg())) != 0 {
            continue;
        }
        for b in 1..1024 {
            let m = unpack(scatter6(x) * b);
            groups.entry(reduce(m, &bs)).or_default().push(m);
        }
    }
    let full = groups.remove(&0).unwrap_or_default();
    let k = span_dimension(&full);
    let mx = groups.values().map(Vec::len).max().unwrap_or(0);
    assert_eq!(dim, 14);
    let upper = groups
        .values()
        .map(|z| span_dimension(&[z.as_slice(), full.as_slice()].concat()))
        .max()
        .unwrap();
    assert!(upper < 15);
    println!("exception {ids:?} {a:?}: d={d} dim={dim} k={k} mx={mx} upper={upper}");
}

fn run6(ids: &[usize], n: usize) -> [usize; 8] {
    let sl = shifts(ids);
    let pool = prepare6(&sl);
    let mut miss = Vec::new();
    let mut stats = [0usize; 8];
    let mut low = vec![vec![]; 4096];
    for i in 0..n {
        bucket(&pool, i, &mut low);
        for (u, l) in low.iter_mut().enumerate() {
            if (u == (i * 1703 + 61) % 4096 && i % 4 == 0) || l.contains(&0) {
                l.sort_unstable();
                assert_eq!(*l, full6(&t6(&sl, i, u / 64, u % 64)));
            }
            let mut e = Echelon::default();
            for &x in l.iter() {
                e.add(x);
            }
            let r = if l.contains(&0) {
                7
            } else if e.n < 11 {
                0
            } else {
                detect6(&t6(&sl, i, u / 64, u % 64), l)
            };
            stats[r] += 1;
            if r >= 4 {
                l.sort_unstable();
                assert_eq!(*l, full6(&t6(&sl, i, u / 64, u % 64)));
                miss.push([i, u / 64, u % 64]);
            }
        }
    }
    assert_eq!(n, 64);
    for &a in &miss {
        check_exception(ids, &sl, a, &miss);
    }
    stats
}
fn six() {
    let n = 64;
    let reps = patterns(&inputs().0, &[2, 2, 2]);
    assert_eq!((reps.len(), reps.values().sum::<usize>()), (44, 864));
    let mut unresolved = 0;
    for (shape, w, n) in [([3, 3], 96, 7), ([2, 4], 72, 4)] {
        let r = patterns(&inputs().0, &shape);
        assert_eq!((r.len(), r.values().sum::<usize>()), (n, w));
        unresolved += w;
    }
    assert_eq!((0u32..65536).filter(|m| m.count_ones() == 6).count(), 8008);
    std::thread::scope(|s| {
        let jobs: Vec<_> = reps
            .iter()
            .map(|(ids, w)| (ids, w, s.spawn(move || run6(ids, n))))
            .collect();
        let mut total = [0usize; 8];
        for (ids, w, j) in jobs {
            let a = j.join().unwrap();
            println!("{ids:?} x{w} {a:?}");
            for i in 0..8 {
                total[i] += a[i];
            }
        }
        assert_eq!(total.iter().sum::<usize>(), 44 * 64 * 64 * 64);
        assert_eq!(total, [11238579, 284793, 10746, 197, 0, 0, 2, 19]);
        println!(
            "Three pairs {total:?}. Six releases excluded {} of 8008, open {unresolved}.",
            8008 - unresolved
        );
    });
}

fn controls6() {
    let mut t = [0; 16];
    let ids = [1, 2, 4, 3, 5, 6, 7, 1, 2, 4, 3, 5, 6, 7, 1, 2, 4, 7];
    for (a, b, c) in planted(&ids, 3) {
        xor_term(&mut t, a, b, c);
    }
    let ls = full6(&t);
    assert_eq!(
        span_dimension(&ls.iter().map(|&x| unpack(x)).collect::<Vec<_>>()),
        11
    );
    assert_eq!(detect6(&t, &ls), 4);
    for a in 0..64 {
        assert_eq!(gather6(scatter6(a)), a);
    }
    println!("Passed three-pair positive control.");
}

fn inputs7(ids: &[usize]) -> ([u64; 16], [[u64; 16]; 2]) {
    let (fixed, res) = inputs();
    let axes = check_release(&fixed, &res, ids);
    assert_eq!(axes.len(), 2);
    let mut t = [0; 16];
    for (a, b, c) in res {
        xor_term(&mut t, a, b, c);
    }
    let mut vars = [[0u64; 16]; 2];
    for &i in ids {
        let (a, b, c) = fixed[i];
        let d = a & DIAGONAL;
        let j = axes.iter().position(|&x| x == d).unwrap();
        xor_term(&mut t, a ^ d, b, c);
        for k in 0..16 {
            if c & (1 << k) != 0 {
                vars[j][k] ^= b as u64;
            }
        }
    }
    (t.map(pack), vars)
}
fn sub7((m, v): &([u64; 16], [[u64; 16]; 2]), d: usize, x: usize, y: usize) -> [u64; 16] {
    std::array::from_fn(|i| {
        let a = m[i] ^ scatter6(x) * v[0][i] ^ scatter6(y) * v[1][i];
        a ^ scatter6(d) * ((a >> (10 * d.trailing_zeros())) & 1023)
    })
}
fn cases7() -> BTreeMap<Vec<usize>, usize> {
    let f = inputs().0;
    let mut map = patterns(&f, &[2, 4]);
    map.extend(patterns(&f, &[3, 3]));
    map
}

fn planes7() -> Vec<(usize, usize)> {
    let mut out = vec![];
    for d in 1..64usize {
        let a = d & d.wrapping_neg();
        for e in 1..64usize {
            let b = e & e.wrapping_neg();
            if a < b && d & b == 0 {
                out.push((d, e));
            }
        }
    }
    assert_eq!(out.len(), 651);
    out
}
fn two7(t: &[u64; 16], e: usize) -> [u64; 16] {
    t.map(|a| a ^ scatter6(e) * ((a >> (10 * e.trailing_zeros())) & 1023))
}

fn lo7(sl: &Echelon) -> (Echelon, Vec<u64>) {
    let mut k = Echelon::default();
    let mut x = 0u64;
    let mut pairs = Vec::new();
    for i in 1usize..(1 << sl.n) {
        x ^= sl.v[i.trailing_zeros() as usize];
        if let Some((_, b)) = low6(x) {
            if b == 0 {
                k.add(x)
            } else {
                pairs.push(x)
            }
        }
    }
    (k, pairs)
}
fn bound7(sl: &Echelon, k: &Echelon, pairs: &[u64], target: usize) -> bool {
    if k.n + pairs.len() < target {
        return false;
    }
    if k.n >= target {
        return true;
    }
    let mut all = k.clone();
    for &p in pairs {
        all.add(p)
    }
    if all.n < target {
        return false;
    }
    if pairs.len() > 240 {
        return true;
    }
    let mut ds = Vec::with_capacity(3 * pairs.len());
    for &p in pairs {
        let y = k.rem(p);
        if y == 0 {
            continue;
        }
        let (u, v) = low6(p).unwrap();
        let w = (p >> (10 * (p.trailing_zeros() / 10))) & 1023;
        let pp = p ^ u * w;
        let z = (pp >> (10 * (pp.trailing_zeros() / 10))) & 1023;
        assert_eq!(pp, v * z);
        for m in [u * w, u * (w ^ z), v * (w ^ z)] {
            let q = sl.rem(m);
            if q != 0 {
                ds.push((q, y));
            }
        }
    }
    ds.sort_unstable_by_key(|x| x.0);
    let mut entries = Vec::new();
    let mut hash = [(0u64, 0usize); 2048];
    let pos = |q: u64| (q.wrapping_mul(0x9e3779b97f4a7c15) >> 53) as usize;
    let mut i = 0;
    while i < ds.len() {
        let q = ds[i].0;
        let start = i;
        let mut e = Echelon::default();
        while i < ds.len() && ds[i].0 == q {
            e.add(ds[i].1);
            i += 1;
        }
        let mut h = pos(q);
        while hash[h].0 != 0 {
            h = (h + 1) & 2047
        }
        hash[h] = (q, entries.len() + 1);
        entries.push((e.n, q, start, i));
    }
    let find = |q: u64| {
        let mut h = pos(q);
        while hash[h].0 != q && hash[h].0 != 0 {
            h = (h + 1) & 2047
        }
        hash[h].1
    };
    let w = |q: u64| {
        let n = find(q);
        if n == 0 {
            0
        } else {
            entries[n - 1].0
        }
    };
    let mut keys: Vec<_> = entries.iter().map(|t| (t.0, t.1)).collect();
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let needed = target - k.n;
    if keys.iter().take(7).map(|p| p.0).sum::<usize>() < needed {
        return false;
    }
    let ok = |labels: &[u64]| {
        let mut e = Echelon::default();
        for &q in labels {
            let s = find(q);
            if s != 0 {
                let (_, _, b, c) = entries[s - 1];
                for &(_, m) in &ds[b..c] {
                    e.add(m);
                }
            }
        }
        e.n >= needed
    };
    for (i, &(aw, a)) in keys.iter().enumerate() {
        if aw >= needed {
            return true;
        }
        if aw * 7 < needed {
            break;
        }
        for (j, &(bw, b)) in keys.iter().enumerate().skip(i + 1) {
            if aw + 6 * bw < needed {
                break;
            }
            let ab = aw + bw + w(a ^ b);
            if ab >= needed && ok(&[a, b, a ^ b]) {
                return true;
            }
            for &(cw, c) in &keys[j + 1..] {
                if ab + 4 * cw < needed {
                    break;
                }
                if c == a ^ b {
                    continue;
                }
                if ab + cw + w(c ^ a) + w(c ^ b) + w(c ^ a ^ b) < needed {
                    continue;
                }
                if ok(&[a, b, a ^ b, c, c ^ a, c ^ b, c ^ a ^ b]) {
                    return true;
                }
            }
        }
    }
    false
}
fn sl7(t: [u64; 16]) -> Echelon {
    let mut e = Echelon::default();
    for m in t {
        e.add(m)
    }
    e
}

#[derive(Clone)]
struct Graph7 {
    cap: [u8; 64],
    adj: [u64; 64],
    edges: [[u8; 64]; 64],
}
impl Graph7 {
    fn new() -> Self {
        Self {
            cap: [0; 64],
            adj: [0; 64],
            edges: [[0; 64]; 64],
        }
    }
    fn add(&mut self, a: usize, b: usize, c: u8) {
        if c >= 2 {
            self.adj[a] |= 1u64 << b;
            self.adj[b] |= 1u64 << a;
            self.edges[a][b] = c;
            self.edges[b][a] = c;
        }
    }
    fn upper(&self, mut v: u64) -> usize {
        let mut res = 0;
        while v != 0 {
            let mut cur = v;
            let mut mx = 0;
            while cur != 0 {
                let i = cur.trailing_zeros() as usize;
                mx = mx.max(self.cap[i] as usize);
                v &= !(1u64 << i);
                cur &= v & !self.adj[i];
            }
            res += mx;
        }
        res
    }
    fn clique(&self, mut v: u64, need: usize, chosen: &mut [u8; 64], mut used: u64) -> bool {
        while v != 0 {
            if self.upper(v) < need {
                return false;
            }
            let d = v.trailing_zeros() as usize;
            v &= v - 1;
            let mut max = self.cap[d];
            let mut prev = used;
            while prev != 0 {
                let i = prev.trailing_zeros() as usize;
                prev &= prev - 1;
                max = max.min(self.edges[d][i].saturating_sub(chosen[i] + chosen[d ^ i]));
            }
            if max as usize >= need {
                return true;
            }
            used |= 1u64 << d;
            for w in (1..=max).rev() {
                chosen[d] = w;
                if self.clique(v & self.adj[d], need - w as usize, chosen, used) {
                    return true;
                }
                chosen[d] = 0;
            }
            used &= !(1u64 << d);
        }
        false
    }
}

fn input_capacity(sl: &Echelon, min: usize) -> u8 {
    if sl.n != 14 {
        assert!(sl.n >= 9);
        return if min == 1 { 10 } else { 19 };
    }
    let (k, p) = lo7(sl);
    if min == 1 && k.n + p.len() < 3 {
        return 0;
    }
    if !bound7(sl, &k, &p, 10) {
        return 1;
    }
    if k.n == 14 {
        5
    } else if bound7(sl, &k, &p, 14) {
        4
    } else if bound7(sl, &k, &p, 13) {
        3
    } else {
        2
    }
}
fn graph7(ids: &[usize]) -> Vec<Graph7> {
    let input = inputs7(ids);
    let mut graphs = vec![Graph7::new(); 4096];
    let mut tasks: Vec<_> = (1..64).map(|d| (d, 0)).collect();
    tasks.extend(planes7());
    let parallel = 24;
    let data = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..parallel)
            .map(|j| {
                let tasks = &tasks;
                let input = &input;
                s.spawn(move || {
                    let mut results = vec![];
                    for &(d, e) in tasks.iter().skip(j).step_by(parallel) {
                        let mask = (d & d.wrapping_neg()) | (e & e.wrapping_neg());
                        for x in 0..64 {
                            if x & mask != 0 {
                                continue;
                            }
                            for y in 0..64 {
                                if y & mask != 0 {
                                    continue;
                                }
                                let t = sub7(input, d, x, y);
                                let cap = if e == 0 {
                                    input_capacity(&sl7(t), 1)
                                } else {
                                    input_capacity(&sl7(two7(&t, e)), 2)
                                };
                                if cap > 0 && (e == 0 || cap > 1) {
                                    results.push((d, e, x, y, cap));
                                }
                            }
                        }
                    }
                    results
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    for (d, e, x, y, cap) in data.into_iter().flatten() {
        if e == 0 {
            for a in [x, x ^ d] {
                for b in [y, y ^ d] {
                    graphs[64 * a + b].cap[d] = cap;
                }
            }
        } else {
            let dirs = [0, d, e, d ^ e];
            for a in dirs {
                for b in dirs {
                    let g = &mut graphs[64 * (x ^ a) + (y ^ b)];
                    g.add(d, e, cap);
                    g.add(d, d ^ e, cap);
                    g.add(e, d ^ e, cap);
                }
            }
        }
    }
    graphs
}
fn ranks7(input: &([u64; 16], [[u64; 16]; 2]), idx: usize) -> [usize; 64] {
    let (a, b) = (scatter6(idx / 64), scatter6(idx % 64));
    let mut t = [0u64; 16];
    for i in 0..16 {
        t[i] = input.0[i] ^ a * input.1[0][i] ^ b * input.1[1][i];
    }
    std::array::from_fn(|mask: usize| {
        let mut r = Echelon::default();
        for &m in &t {
            let mut x = 0;
            for i in 0..6 {
                if mask & (1 << i) != 0 {
                    x ^= (m >> (10 * i)) & 1023;
                }
            }
            r.add(x);
        }
        r.n
    })
}
impl Graph7 {
    fn check_ranks(&self, ranks: &[usize; 64]) -> bool {
        let mut mask = 0u64;
        for j in 1..64 {
            if self.cap[j] > 0 {
                mask |= 1u64 << j;
            }
        }
        for a in 1..64 {
            let mut v = mask;
            for i in 1..64usize {
                if (i & a).count_ones() % 2 == 0 {
                    v &= !(1u64 << i);
                }
            }
            if ranks[a] > 0 && !self.clique(v, ranks[a], &mut [0; 64], 0) {
                return false;
            }
        }
        true
    }
}

fn tighten(g: &mut Graph7) {
    for i in 1..64 {
        for j in 1..64 {
            if j != i {
                g.cap[i] = g.cap[i].min(g.edges[i][j].max(1));
            }
        }
    }
}
fn lower(g: &Graph7) -> usize {
    for cost in 0..=5 {
        let mut h = g.clone();
        let mut v = 0;
        for i in 1..64 {
            h.cap[i] = h.cap[i].saturating_sub(cost);
            if h.cap[i] != 0 {
                v |= 1u64 << i
            }
            for j in 1..64 {
                h.edges[i][j] = h.edges[i][j].saturating_sub(cost);
            }
        }
        if !h.clique(v, 19 - cost as usize, &mut [0; 64], 0) {
            return 20 - cost as usize;
        }
    }
    unreachable!("weak lower bound on this instance")
}

struct Joint7<'a> {
    gs: &'a [Graph7],
    low: &'a [usize],
    r: [usize; 4],
    idx: usize,
    v: usize,
    w: usize,
}
impl Joint7<'_> {
    fn fits(&self, choice: &[(usize, usize)], a: usize, b: usize) -> bool {
        let j = self.idx ^ delta(self.v, a) ^ delta(self.w, b);
        if self.low[j] > 19 {
            return false;
        }
        let mut use_n = [0u8; 64];
        let g = &self.gs[j];
        let mut used = 0u64;
        let mut left = !1u64;
        for &(t, d) in choice {
            let u = d ^ [0, a, b, a ^ b][t];
            use_n[u] += 1;
            if u == 0 {
                if use_n[0] as usize + self.low[j] > 21 {
                    return false;
                }
            } else {
                if use_n[u] > g.cap[u] {
                    return false;
                }
                used |= 1u64 << u;
                left &= g.adj[u] | (1u64 << u);
            }
        }
        let cost = use_n[0] as usize - 2;
        let mut vs = used;
        while vs != 0 {
            let u = vs.trailing_zeros() as usize;
            vs &= vs - 1;
            if use_n[u] as usize + cost > g.cap[u] as usize {
                return false;
            }
            let mut ws = vs;
            while ws != 0 {
                let z = ws.trailing_zeros() as usize;
                ws &= ws - 1;
                if (use_n[u] + use_n[z] + use_n[u ^ z]) as usize + cost > g.edges[u][z] as usize {
                    return false;
                }
            }
        }
        if g.upper(left) < self.low[j] {
            return false;
        }
        true
    }
    fn all_fit(&self, choice: &[(usize, usize)]) -> bool {
        for (i, &(s, x)) in choice.iter().enumerate() {
            for &(t, y) in &choice[i + 1..] {
                if s == t {
                    continue;
                }
                let mut p = [0; 4];
                p[s] = x;
                p[t] = y;
                p[s ^ t] = x ^ y;
                if !self.fits(choice, p[1], p[2]) {
                    return false;
                }
            }
        }
        true
    }
    fn explore(
        &self,
        choice: &mut Vec<(usize, usize)>,
        choices: [u64; 4],
        fuel: &mut usize,
    ) -> bool {
        if *fuel == 0 {
            return true;
        }
        *fuel -= 1;
        if !self.all_fit(choice) {
            return false;
        }
        let mut counts = [0usize; 4];
        for &(t, _) in choice.iter() {
            counts[t] += 1;
        }
        let mut needed = if choice.len() < 6 { 14 } else { 0 };
        let size = |mask: usize| {
            (1..=3)
                .filter(|&t| mask & (1 << t) != 0)
                .map(|t| choices[t].count_ones())
                .sum::<u32>()
        };
        for (s, t, r) in [
            (1, 3, self.r[self.v]),
            (2, 3, self.r[self.w]),
            (1, 2, self.r[self.v ^ self.w]),
        ] {
            if counts[s] + counts[t] < r {
                let mask = (1 << s) | (1 << t);
                if needed == 0 || size(mask) < size(needed) {
                    needed = mask
                }
            }
        }
        if needed == 0 {
            return true;
        }
        for t in 1..=3 {
            if needed & (1 << t) == 0 {
                continue;
            }
            let mut next = choices;
            let mut remaining = choices[t];
            while remaining != 0 {
                let d = remaining.trailing_zeros() as usize;
                next[t] = remaining;
                choice.push((t, d));
                if self.explore(choice, next, fuel) {
                    return true;
                }
                choice.pop();
                remaining &= remaining - 1;
            }
        }
        false
    }
}
fn joint7(gs: &[Graph7], idx: usize, low: &[usize], r: [usize; 4], fuel_out: &mut usize) -> bool {
    let mut fuel = 10000000;
    for v in 1..4 {
        for w in v + 1..4 {
            let j = Joint7 {
                gs,
                low,
                r,
                idx,
                v,
                w,
            };
            let mut choices = [0u64; 4];
            for d in 0..64 {
                if d != 0 && gs[idx].cap[d] == 0 {
                    continue;
                }
                let a = low[idx ^ delta(v, d)] <= 19;
                let b = low[idx ^ delta(w, d)] <= 19;
                if a {
                    choices[1] |= 1u64 << d
                }
                if b {
                    choices[2] |= 1u64 << d
                }
                if a && b {
                    choices[3] |= 1u64 << d
                }
            }
            if j.explore(&mut vec![(1, 0), (2, 0)], choices, &mut fuel) {
                if fuel == 0 {
                    *fuel_out += 1
                }
                return true;
            }
        }
    }
    false
}

fn ranks_of_diag(ids: &[usize]) -> [usize; 4] {
    let (fixed, res) = inputs();
    let axes = check_release(&fixed, &res, ids);
    std::array::from_fn(|j: usize| {
        let mask = ((j & 1) as u16) * axes[0] ^ ((j >> 1) as u16) * axes[1];
        let mut rows = [0; 10];
        for &idx in ids {
            let (a, b, c) = fixed[idx];
            if (a & mask) != 0 {
                for i in 0..10 {
                    if b & (1 << i) != 0 {
                        rows[i] ^= c as u128;
                    }
                }
            }
        }
        span_dimension(&rows)
    })
}
fn delta(s: usize, d: usize) -> usize {
    (s & 1) * 64 * d ^ (s >> 1) * d
}
fn ids7(ids: &[usize], gs: &[Graph7]) -> Vec<usize> {
    let input = inputs7(ids);
    let r = ranks_of_diag(ids);
    let (fixed, _) = inputs();
    let mut diag = [0; 16];
    for &i in ids {
        let (a, b, c) = fixed[i];
        xor_term(&mut diag, a & DIAGONAL, b, c);
    }
    assert_eq!(span_dimension(&diag), 6);
    let mut low: Vec<_> = gs.iter().map(|g| lower(g)).collect();
    for (i, g) in gs.iter().enumerate() {
        if low[i] <= 19 && !g.check_ranks(&ranks7(&input, i)) {
            low[i] = 20
        }
    }
    let mut sizes = vec![];
    let mut out = 0;
    loop {
        let mut change = false;
        sizes.push(low.iter().filter(|&&k| k <= 19).count());
        for i in 0..gs.len() {
            if low[i] <= 19 && (!joint7(&gs, i, &low, r, &mut out)) {
                low[i] = 20;
                change = true;
            }
        }
        if !change {
            break;
        }
    }
    assert_eq!(out, 0);
    println!("Projection counts for {ids:?} with contraction ranks {r:?} are {sizes:?}");
    low.iter()
        .enumerate()
        .filter(|(_, l)| **l <= 19)
        .map(|(i, _)| i)
        .collect()
}

fn controls7() {
    let mut m = [0u64; 16];
    let mut v = [[0u64; 16]; 2];
    let dirs = [0, 1, 2, 0, 4, 8];
    for i in 0..6 {
        let b = 1u64 << i;
        m[i] = scatter6(dirs[i]) * b;
        v[i / 3][i] = b;
    }
    let mut seed = 0x9ca5982ab431cb7u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for i in 0..15 {
        let a = scatter6((next() as usize % 63) + 1);
        let b = next() % 1023 + 1;
        let c = if i < 8 {
            1u64 << (6 + i)
        } else {
            next() & 16383
        };
        for j in 0..14 {
            if c & (1 << j) != 0 {
                m[j] ^= a * b;
            }
        }
    }
    let input = (m, v);
    let mut gs = vec![Graph7::new(); 4096];
    let mut low = vec![20usize; 4096];
    let mut ids = vec![];
    let planes = planes7();
    for x in [0, 1, 2] {
        for y in [0, 4, 8] {
            let i = 64 * x + y;
            ids.push(i);
            let g = &mut gs[i];
            for d in 1..64 {
                g.cap[d] = input_capacity(&sl7(sub7(&input, d, x, y)), 1);
            }
            for &(d, e) in &planes {
                let cap = input_capacity(&sl7(two7(&sub7(&input, d, x, y), e)), 2);
                g.add(d, e, cap);
                g.add(d, d ^ e, cap);
                g.add(e, d ^ e, cap);
            }
            tighten(g);
            low[i] = lower(g);
            assert!(low[i] <= 19);
            assert!(g.check_ranks(&ranks7(&input, i)));
        }
    }
    let mut out = 0;
    for i in ids {
        assert!(joint7(&gs, i, &low, [0, 3, 3, 6], &mut out));
    }
    assert_eq!(out, 0);
    control8(&input, &gs, &dirs);
    println!("Passed all nine pivot choices of the planted 21-term residual.");
}
fn info8(input: &([u64; 16], [[u64; 16]; 2]), idx: usize) -> [u64; 16] {
    let (a, b) = (scatter6(idx / 64), scatter6(idx % 64));
    std::array::from_fn(|i| input.0[i] ^ a * input.1[0][i] ^ b * input.1[1][i])
}

// A two-row projection has three possible nonzero first factors.
// If L has dimension l and its simple elements span dimension k,
// a simple cover U of dimension l+q can gain at most q per factor
// outside L. Thus l+q <= k+3q. Compute k by solving the ten-variable
// kernel of the quotient map for each of the three factors.
fn pair_floor(l: &Echelon) -> usize {
    let k = lk8(l, 2);
    assert!(k <= l.n);
    l.n + (l.n - k).div_ceil(2)
}
fn local_caps(t: &[u64; 16], r: &[usize; 64]) -> Vec<(usize, usize, usize)> {
    let mut b = [[0u64; 16]; 64];
    for h in 1..64 {
        for (j, m) in t.iter().enumerate() {
            for k in 0..6 {
                if h & (1 << k) != 0 {
                    b[h][j] ^= (m >> (10 * k)) & 1023;
                }
            }
        }
    }
    let mut out = vec![];
    for (d, e) in planes7() {
        let mut l = Echelon::default();
        for j in 0..16 {
            l.add(b[d][j] | (b[e][j] << 10));
        }
        out.push((d, e, 19usize.checked_sub(pair_floor(&l)).unwrap()));
    }
    out.extend((1..64).map(|a| (a, 0, 19 - r[a])));
    out
}
// Each entry limits how many terms can be zero on both specified
// functionals. With b=0 this is an ordinary one-row contraction.
// Five bit planes count the remaining capacities of 714 tests.
// A saturated kernel forbids every direction in that kernel.
const LIM: usize = 12;
struct Spare {
    hits: [[u64; LIM]; 64],
    mask: Vec<u64>,
    init: [[u64; LIM]; 5],
}
impl Spare {
    fn from_caps(caps: &[(usize, usize, usize)]) -> Self {
        assert!(caps.len() <= 64 * LIM && caps.iter().all(|c| c.2 < 32));
        let mut s = Self {
            hits: [[0; LIM]; 64],
            mask: vec![],
            init: [[0; LIM]; 5],
        };
        for &(a, b, cap) in caps {
            let n = s.mask.len();
            let mut mask = 0;
            for d in 1..64 {
                if (a & d).count_ones() % 2 == 0 && (b & d).count_ones() % 2 == 0 {
                    s.hits[d][n / 64] |= 1u64 << (n % 64);
                    mask |= 1u64 << d;
                }
            }
            s.mask.push(mask);
            for j in 0..5 {
                s.init[j][n / 64] |= (((cap >> j) & 1) as u64) << (n % 64);
            }
        }
        s
    }
    fn choose(&self, d: usize, sp: &mut [[u64; LIM]; 5], pool: &mut u64) {
        for k in 0..LIM {
            let mut borrow = self.hits[d][k];
            let mut block = borrow;
            for j in 0..5 {
                let u = sp[j][k];
                sp[j][k] ^= borrow;
                borrow &= !u;
                block &= !sp[j][k];
            }
            assert_eq!(borrow, 0);
            while block != 0 {
                *pool &= !self.mask[k * 64 + block.trailing_zeros() as usize];
                block &= block - 1;
            }
        }
    }
    fn enumerate(
        &self,
        g: &Graph7,
        mut pool: u64,
        need: usize,
        chosen: &mut [u8; 64],
        mut used: u64,
        sp: &[[u64; LIM]; 5],
        fuel: &mut usize,
    ) -> bool {
        if need == 0 {
            return false;
        }
        if *fuel == 0 {
            return false;
        }
        while pool != 0 {
            if *fuel == 0 {
                return false;
            }
            *fuel -= 1;
            if g.upper(pool) < need {
                return true;
            }
            let d = pool.trailing_zeros() as usize;
            pool &= pool - 1;
            let mut max = g.cap[d].min(need as u8);
            let mut prev = used;
            while prev != 0 {
                let i = prev.trailing_zeros() as usize;
                prev &= prev - 1;
                max = max.min(g.edges[d][i].saturating_sub(chosen[i] + chosen[d ^ i]));
            }
            let mut ss = *sp;
            let mut next = (pool & g.adj[d]) | (1u64 << d);
            used |= 1u64 << d;
            for w in 1..=max {
                if (next >> d) & 1 == 0 {
                    break;
                }
                chosen[d] = w;
                self.choose(d, &mut ss, &mut next);
                if !self.enumerate(
                    g,
                    next & !(1u64 << d),
                    need - w as usize,
                    chosen,
                    used,
                    &ss,
                    fuel,
                ) {
                    return false;
                }
                chosen[d] = 0;
            }
            used &= !(1u64 << d);
        }
        true
    }
    fn test(&self, g: &Graph7, rem: usize, fuel: &mut usize) -> bool {
        let mut pool = !1u64;
        for i in 1..64 {
            if g.cap[i] == 0 {
                pool &= !(1u64 << i);
            }
        }
        for i in 0..self.mask.len() {
            if (0..5).all(|j| self.init[j][i / 64] & (1u64 << (i % 64)) == 0) {
                pool &= !self.mask[i];
            }
        }
        self.enumerate(g, pool, rem, &mut [0; 64], 0, &self.init, fuel)
    }
}
use nodus::{
    Lit, PinMode, PortfolioConfig, PortfolioSolver, SolveBudget, SolveStatus, Solver, SolverConfig,
};
#[derive(Clone, Default)]
struct Cnf8 {
    n: i32,
    c: Vec<Vec<i32>>,
}
impl Cnf8 {
    fn newvar(&mut self) -> i32 {
        self.n += 1;
        self.n
    }
    fn atleast(&mut self, v: &[i32], m: usize) {
        if m == 0 {
            return;
        }
        let yes = self.newvar();
        self.c.push(vec![yes]);
        let mut old = vec![-yes; m + 1];
        old[0] = yes;
        for &x in v {
            for j in (1..=m).rev() {
                let h = self.newvar();
                // h <=> old[j] OR (x AND old[j-1])
                self.c.extend([
                    vec![-old[j], h],
                    vec![-x, -old[j - 1], h],
                    vec![-h, old[j], x],
                    vec![-h, old[j], old[j - 1]],
                ]);
                old[j] = h;
            }
        }
        self.c.push(vec![old[m]]);
    }
    fn solve(&self) -> Option<Vec<bool>> {
        let mut s = PortfolioSolver::new(
            self.n as usize,
            PortfolioConfig {
                threads: 8,
                pin: PinMode::Ccd0,
                base_config: SolverConfig {
                    enable_inproc: false,
                    enable_bve: false,
                    enable_sweep: false,
                    ..Default::default()
                },
            },
        );
        for row in &self.c {
            s.add_clause(
                &row.iter()
                    .copied()
                    .map(Lit::from_dimacs)
                    .collect::<Vec<_>>(),
            )
        }
        let st = s.solve(SolveBudget::default());
        match st {
            SolveStatus::Unsat => None,
            SolveStatus::Sat => {
                let m = s.model().unwrap();
                assert!(self.c.iter().all(|cl| cl
                    .iter()
                    .any(|&v| m[v.unsigned_abs() as usize - 1] == (v > 0))));
                Some(m)
            }
            _ => panic!("Nodus did not finish"),
        }
    }
}
fn core_sat(r: [usize; 4], low: &[usize]) -> (Cnf8, Vec<[i32; 3]>, Vec<(usize, usize)>) {
    let mut nodes = vec![];
    let mut pos = [[None; 64]; 4];
    for i in 0..4096 {
        if low[i] <= 19 {
            assert!(low[i] >= 17);
            let (x, y) = (i / 64, i % 64);
            for (t, a) in [(1, x), (2, y), (3, x ^ y)] {
                if pos[t][a].is_none() {
                    pos[t][a] = Some(nodes.len());
                    nodes.push((t, a))
                }
            }
        }
    }
    let mut f = Cnf8::default();
    let vars: Vec<[i32; 3]> = nodes
        .iter()
        .map(|_| std::array::from_fn(|_| f.newvar()))
        .collect();
    for x in &vars {
        f.c.push(vec![-x[1], x[0]]);
        f.c.push(vec![-x[2], x[1]])
    }
    for (i, &(s, x)) in nodes.iter().enumerate() {
        for (j, &(t, y)) in nodes.iter().enumerate().skip(i + 1) {
            if s == t {
                continue;
            }
            let mut pair = [0; 4];
            pair[s] = x;
            pair[t] = y;
            pair[s ^ t] = x ^ y;
            let p = pair[1] * 64 + pair[2];
            if low[p] > 19 {
                f.c.push(vec![-vars[i][0], -vars[j][0]]);
                continue;
            }
            let cap = 21 - low[p];
            let k = pos[s ^ t][x ^ y].unwrap();
            for a in 1..=3 {
                for b in 1..=3 {
                    let d = (cap + 1).saturating_sub(a + b);
                    if d > 3 {
                        continue;
                    }
                    let mut cl = vec![-vars[i][a - 1], -vars[j][b - 1]];
                    if d > 0 {
                        cl.push(-vars[k][d - 1])
                    }
                    f.c.push(cl);
                }
            }
        }
    }

    for j in 0..4 {
        let active: Vec<_> = nodes
            .iter()
            .zip(&vars)
            .filter(|((s, _), _)| j == 0 || (s & j).count_ones() == 1)
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        f.atleast(&active, if j == 0 { 6 } else { r[j] });
    }
    (f, vars, nodes)
}

fn solve8(ranks: [usize; 4], low: &[usize]) -> BTreeSet<Model> {
    let (mut f, vars, nodes) = core_sat(ranks, low);
    let mut sat = Solver::new(
        f.n as usize,
        SolverConfig {
            enable_inproc: false,
            enable_bve: false,
            enable_factor: false,
            enable_sym_break: false,
            enable_sweep: false,
            ..SolverConfig::default()
        },
    );
    for row in &f.c {
        sat.add_clause(
            &row.iter()
                .copied()
                .map(Lit::from_dimacs)
                .collect::<Vec<_>>(),
        )
    }
    let mut reps = BTreeSet::new();
    loop {
        match sat.solve(SolveBudget::default()) {
            SolveStatus::Unsat => break,
            SolveStatus::Interrupted => panic!("Incomplete enumeration"),
            SolveStatus::Sat => {}
        }
        let mut block = vec![];
        let mut terms = vec![];
        for (n, x) in nodes.iter().zip(&vars) {
            for &l in x {
                let b = sat.value(Lit::from_dimacs(l)).unwrap();
                block.push(if b { -l } else { l });
                if b {
                    terms.push(*n);
                }
            }
        }
        sat.add_clause(
            &block
                .iter()
                .copied()
                .map(Lit::from_dimacs)
                .collect::<Vec<_>>(),
        );
        f.c.push(block);
        terms.sort_unstable();
        if terms.len() <= 21 {
            assert!(reps.insert(terms));
        }
    }
    // A fresh parallel solve checks that blocking the primary assignments
    // left no model. A separate combinatorial enumerator checks the actual set.
    assert!(f.solve().is_none());
    assert_eq!(direct_models(low, ranks), reps);
    reps
}
fn lk8(l: &Echelon, axes: usize) -> usize {
    let mut k = Echelon::default();
    for a in 1..1 << axes {
        let mut tmp = Echelon::default();
        let mut src = [0; 10];
        for h in 0..10 {
            let mut x = scatter6(a) << h;
            let mut q = l.rem(x);
            for j in 0..tmp.n {
                if q & tmp.hi[j] != 0 {
                    q ^= tmp.v[j];
                    x ^= src[j];
                }
            }
            if q == 0 {
                k.add(x)
            } else {
                src[tmp.n] = x;
                tmp.add(q);
            }
        }
    }
    k.n
}
type Model = Vec<(usize, usize)>;
fn graph_rest(gs: &[Graph7], terms: &Model) -> Option<Graph7> {
    // Every forced pivot projection kills at least two typed terms.
    // For each extra killed term, all capacities drop by one. Subtract
    // the remaining typed terms on each line and plane. The untyped
    // terms must satisfy the intersection across *all* these projections.
    let mut graph = Graph7::new();
    graph.cap = [21; 64];
    graph.cap[0] = 0;
    let mut mat = [[21u8; 64]; 64];
    let mut ps = BTreeSet::new();
    for &(s, x) in terms {
        for &(t, y) in terms {
            if s >= t {
                continue;
            }
            let mut z = [0usize; 4];
            z[s] = x;
            z[t] = y;
            z[s ^ t] = x ^ y;
            ps.insert(z[1] * 64 + z[2]);
        }
    }
    assert!(!ps.is_empty());
    for p in ps {
        let g = &gs[p];
        let mut k = [0u8; 64];
        for &(s, x) in terms {
            k[x ^ [0, p / 64, p % 64, p / 64 ^ p % 64][s]] += 1
        }
        let cost = k[0] - 2;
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
struct Filters8 {
    rs: Vec<usize>,
    ps: Vec<(usize, usize, usize, Vec<(usize, usize)>)>,
}
fn filters8((m, v): ([u64; 16], [[u64; 16]; 2])) -> Filters8 {
    let mut slices = [[0u64; 16]; 256];
    let mut rs = vec![0; 256];
    for a in 1..256 {
        let mut e = Echelon::default();
        for j in 0..16 {
            let mut x = 0;
            for h in 0..6 {
                if a & (1 << h) != 0 {
                    x ^= (m[j] >> (10 * h)) & 1023;
                }
            }
            for l in 0..2 {
                if a & (64 << l) != 0 {
                    x ^= v[l][j];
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
        for i in 0..4 {
            for j in 0..4 {
                let a = d + 64 * i;
                let b = e + 64 * j;
                let mut l = Echelon::default();
                for k in 0..16 {
                    l.add(slices[a][k] ^ (slices[b][k] << 10));
                }
                let r = pair_floor(&l);
                lifts.push((a + 256 * b, r));
            }
        }
        ps.push((d, e, 0, lifts));
    }
    Filters8 { rs, ps }
}
fn support_test(terms: &Model, graph: &Graph7, f: &Filters8, budget: usize) -> (usize, usize) {
    let rem = 21 - terms.len();
    if graph.upper(!1) < rem {
        return (0, 0);
    }
    // For every pair of horizontal functionals, consider all sixteen
    // lifts. A typed term active on the pair is active on two of a,b,a+b.
    // The free terms have the same activity in every lift.
    let mut active = [0usize; 256];
    for h in 1..256 {
        active[h] = terms
            .iter()
            .filter(|&&(s, x)| ((x + 64 * s) & h).count_ones() % 2 != 0)
            .count()
    }
    let mut caps = vec![];
    for (d, e, _, lifts) in &f.ps {
        let mut lower = 0;
        for &(pair, r) in lifts {
            let a = pair % 256;
            let b = pair / 256;
            let hit = (active[a] + active[b] + active[a ^ b]) / 2;
            lower = lower.max(r.saturating_sub(hit));
        }
        if lower > rem {
            return (0, 0);
        }
        caps.push((*d, *e, rem - lower));
    }
    for a in 1..64 {
        let lower = (0..4)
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

// Enumerate independently of the clauses, Nodus and the list of SAT variables.
// A feasible multiset uses at least two types. Fix the two smallest types
// and their smallest offsets. All other terms are appended in sorted order.
fn direct_models(low: &[usize], ranks: [usize; 4]) -> BTreeSet<Model> {
    fn projected((s, x): (usize, usize), (t, y): (usize, usize)) -> usize {
        match (s, t) {
            (1, 2) => 64 * x + y,
            (1, 3) => 64 * x + (x ^ y),
            (2, 3) => 64 * (x ^ y) + x,
            _ if s > t => projected((t, y), (s, x)),
            _ => unreachable!(),
        }
    }
    fn visit(
        m: &mut Model,
        opts: &[(usize, usize)],
        low: &[usize],
        r: &[usize; 4],
        out: &mut BTreeSet<Model>,
    ) {
        let mut n = [0usize; 4];
        for &(s, _) in m.iter() {
            n[s] += 1;
        }
        if m.len() >= 6 && (1..=3).all(|s| m.len() - n[[0, 2, 1, 3][s]] >= r[s]) {
            let mut model = m.clone();
            model.sort_unstable();
            assert!(out.insert(model));
        }
        if m.len() == 21 {
            return;
        }
        for (i, &z) in opts.iter().enumerate() {
            if m.iter().filter(|&&w| w == z).count() >= 3 {
                continue;
            }
            let mut ok = true;
            for &w in m.iter() {
                if w.0 == z.0 {
                    continue;
                }
                let p = projected(z, w);
                if low[p] > 19 {
                    ok = false;
                    break;
                }
                let killed = m
                    .iter()
                    .filter(|&&(s, x)| {
                        x == match s {
                            1 => p / 64,
                            2 => p % 64,
                            _ => (p / 64) ^ (p % 64),
                        }
                    })
                    .count();
                if 1 + killed + low[p] > 21 {
                    ok = false;
                    break;
                }
            }
            if ok {
                m.push(z);
                visit(m, &opts[i..], low, r, out);
                m.pop();
            }
        }
    }
    let mut out = BTreeSet::new();
    for p in 0..4096 {
        if low[p] > 19 {
            continue;
        }
        let offsets = [0, p / 64, p % 64, (p / 64) ^ (p % 64)];
        for (t, u) in [(1, 2), (1, 3), (2, 3)] {
            let mut m = vec![(t, offsets[t]), (u, offsets[u])];
            let mut opts = vec![];
            for s in 1..=3 {
                if s != t && s < u {
                    continue;
                }
                for x in (if s > u { 0 } else { offsets[s] })..64 {
                    if m.iter()
                        .all(|&w| s == w.0 || low[projected((s, x), w)] <= 19)
                    {
                        opts.push((s, x));
                    }
                }
            }
            visit(&mut m, &opts, low, &ranks, &mut out);
        }
    }
    out
}

fn control8(input: &([u64; 16], [[u64; 16]; 2]), gs: &[Graph7], dirs: &[usize; 6]) {
    let m: Model = dirs
        .iter()
        .enumerate()
        .map(|(i, &d)| (1 + i / 3, d))
        .collect();
    let mut low = vec![20usize; 4096];
    for x in [0, 1, 2] {
        for y in [0, 4, 8] {
            let p = x * 64 + y;
            low[p] = 19;
            let t = info8(input, p);
            let caps = local_caps(&t, &ranks7(input, p));
            let g = &gs[p];
            let mut fuel = 3_000_000;
            // A budget stop never counts as finding a planted support.
            assert!(!Spare::from_caps(&caps).test(g, 19, &mut fuel) && fuel > 0);
            // Compare the kernel computation with enumeration of L itself.
            for (d, e) in planes7().into_iter().step_by(37) {
                let mut l = Echelon::default();
                for &a in &t {
                    let mut u = 0;
                    for j in 0..6 {
                        let b = (a >> (10 * j)) & 1023;
                        if d & (1 << j) != 0 {
                            u ^= b
                        }
                        if e & (1 << j) != 0 {
                            u ^= b << 10
                        }
                    }
                    l.add(u);
                }
                assert_eq!(lk8(&l, 2), lo7(&l).0.n);
            }
        }
    }
    let ranks = [0, 3, 3, 6];
    assert!(solve8(ranks, &low).contains(&m));
    let g = graph_rest(gs, &m).expect("planted graph");
    let f = filters8(*input);
    assert_eq!(support_test(&m, &g, &f, 8_000_000).0, 2);
    assert_eq!(support_test(&m, &g, &f, 0).0, 1);
    println!("Passed the planted common remainder, all nine projections, SAT checks and the zero-budget guard.");
}

fn code8(ids: &[usize]) -> String {
    ids.iter().map(|j| format!("{j:x}")).collect()
}
#[derive(Default)]
struct Stats8 {
    screened: usize,
    local_budget: usize,
    live: usize,
    models: usize,
    inconsistent: usize,
    exhausted: usize,
    open: usize,
}

fn check8(ids: &[usize]) -> Stats8 {
    let mut gs = graph7(ids);
    for g in &mut gs {
        tighten(g);
    }
    let inp = inputs7(ids);
    let inds = ids7(ids, &gs);
    let mut st = Stats8 {
        screened: inds.len(),
        ..Default::default()
    };
    let mut low = vec![20usize; 4096];
    std::thread::scope(|s| {
        let mut handles = vec![];
        for k in 0..16 {
            let inds = &inds;
            let gs = &gs;
            handles.push(s.spawn(move || {
                nodus::sat_parallel::pin_current_thread(k);
                let mut out = vec![];
                for &i in inds.iter().skip(k).step_by(16) {
                    let caps = local_caps(&info8(&inp, i), &ranks7(&inp, i));
                    let mut fuel = 3_000_000;
                    let excluded = Spare::from_caps(&caps).test(&gs[i], 19, &mut fuel);
                    if !excluded {
                        out.push((i, lower(&gs[i]), fuel == 0));
                    }
                }
                out
            }));
        }
        for h in handles {
            for (i, b, limited) in h.join().unwrap() {
                low[i] = b;
                st.local_budget += limited as usize;
            }
        }
    });
    let r = ranks_of_diag(ids);
    let mut out = 0;
    loop {
        let mut change = false;
        for &i in &inds {
            if low[i] <= 19 && !joint7(&gs, i, &low, r, &mut out) {
                low[i] = 20;
                change = true;
            }
        }
        if !change {
            break;
        }
    }
    assert_eq!(out, 0);
    st.live = low.iter().filter(|&&b| b <= 19).count();
    let models = solve8(r, &low);
    st.models = models.len();
    let f = filters8(inp);
    for m in models {
        let Some(g) = graph_rest(&gs, &m) else {
            st.inconsistent += 1;
            continue;
        };
        let (status, n) = support_test(&m, &g, &f, 8_000_000);
        match status {
            0 => st.exhausted += 1,
            1 | 2 => {
                st.open += 1;
                println!(
                    "OPEN {} {} nodes={n} {m:?}",
                    code8(ids),
                    if status == 1 { "budget" } else { "candidate" }
                );
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(st.models, st.inconsistent + st.exhausted + st.open);
    st
}

fn last8(only: Option<&str>, progress: &mut [usize; 4]) -> bool {
    let cases = cases7();
    assert_eq!((cases.len(), cases.values().sum::<usize>()), (11, 168));
    let mut totals = [0usize; 8];
    println!(
        "TABLE\tcase\tmasks\tv7\tretained_at_limit\tjoint\tmodels\tinconsistent\texhausted\topen"
    );
    for (ids, n) in cases {
        let name = code8(&ids);
        if only.is_some_and(|v| v != name) {
            continue;
        }
        dashboard::stage("Projection tests", *progress);
        let s = check8(&ids);
        let row = [
            n,
            s.screened,
            s.local_budget,
            s.live,
            s.models,
            s.inconsistent,
            s.exhausted,
            s.open,
        ];
        for (a, b) in totals.iter_mut().zip(row) {
            *a += b;
        }
        progress[0] += 1;
        if s.open == 0 {
            progress[1] += n;
        }
        progress[2] += s.models;
        progress[3] += if s.open > 0 { n } else { 0 };
        dashboard::row(
            "Orbit checked",
            "running",
            *progress,
            Some((
                &name,
                [
                    n,
                    s.screened,
                    s.local_budget,
                    s.live,
                    s.models,
                    s.inconsistent,
                    s.exhausted,
                    s.open,
                    0,
                ],
            )),
        );
        println!("TABLE\t{name}\t{}", row.map(|x| x.to_string()).join("\t"));
    }
    assert!(totals[0] > 0, "unknown orbit");
    if only.is_none() {
        assert_eq!(totals[0], 168);
        println!("TABLE\tTOTAL\t{}", totals.map(|x| x.to_string()).join("\t"));
    }
    totals[7] == 0
}

// Group all masks by sorted release profile. Singletons can be removed
// one at a time by the substitution argument in the earlier stages.
fn profiles8() {
    let fixed = inputs().0;
    let mut counts = BTreeMap::new();
    for mask in 0u32..65536 {
        let size = mask.count_ones() as usize;
        if size > 7 {
            continue;
        }
        let mut rows = [0usize; 4];
        for (i, &(a, _, c)) in fixed.iter().enumerate() {
            let r = ((c & 0x8421).trailing_zeros() / 5) as usize;
            assert_eq!(a & DIAGONAL, 1 << index(r, r));
            if mask & (1 << i) != 0 {
                rows[r] += 1;
            }
        }
        rows.sort_unstable();
        let profile: Vec<usize> = rows.into_iter().filter(|&v| v > 1).collect();
        *counts.entry((size, profile)).or_insert(0usize) += 1;
    }
    let mut covered = [0usize; 8];
    let mut pending = 0;
    println!("NEXT\tprofile\tcase\tmasks");
    for ((size, p), n) in counts {
        match p.as_slice() {
            [] | [2] | [3] | [4] | [2, 2] | [2, 3] | [2, 2, 2] | [2, 4] | [3, 3] => {
                covered[size] += n;
            }
            _ => {
                assert_eq!(size, 7);
                assert_eq!(p.iter().sum::<usize>(), 7);
                let reps = patterns(&fixed, &p);
                assert_eq!(reps.values().sum::<usize>(), n);
                println!("Frontier {p:?} has {n} masks in {} orbits.", reps.len());
                for (ids, w) in reps {
                    println!(
                        "NEXT\t{}\t{}\t{w}",
                        p.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join("+"),
                        code8(&ids)
                    );
                }
                pending += n;
            }
        }
    }
    assert_eq!(&covered[..7], &[1, 16, 120, 560, 1820, 4368, 8008]);
    assert_eq!(pending + covered[7], 11440);
    println!("COVERED by number of releases 0 to 7 {covered:?}. Open at seven {pending}.");
    println!("LOCAL RESULT: fixing any ten designated triples requires length >=32. At most nine can remain in a length <=31 decomposition.");
}

use nodus::tensor_f2;
include!("frontier.rs");
fn run8(progress: &mut [usize; 4]) -> bool {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("--all");
    assert!(matches!(
        mode,
        "--all"
            | "--earlier"
            | "--all-row"
            | "--five"
            | "--six"
            | "--controls"
            | "--case"
            | "--last"
            | "--fixture"
            | "--orbit"
    ));
    assert!(
        args.is_empty()
            || args.len()
                == if matches!(mode, "--case" | "--orbit") {
                    2
                } else {
                    1
                }
    );
    let all = mode == "--all";
    dashboard::stage("Positive controls", *progress);
    let controls_only = mode == "--controls";
    if all || controls_only || matches!(mode, "--earlier" | "--all-row") {
        controls();
    }
    if all || matches!(mode, "--earlier" | "--all-row") {
        dashboard::stage("Up to four releases", *progress);
        old_checks();
        projection_tests();
        group4();
    }
    if all || controls_only || mode == "--five" {
        controls5();
    }
    if all || mode == "--five" {
        dashboard::stage("Five releases", *progress);
        five();
    }
    if all || controls_only || mode == "--six" {
        controls6();
    }
    if all || mode == "--six" {
        dashboard::stage("Three pairs", *progress);
        six();
    }
    if all || controls_only || matches!(mode, "--case" | "--last") {
        controls7();
    }
    if all || matches!(mode, "--case" | "--last") {
        if !last8(args.get(1).map(String::as_str), progress) {
            eprintln!("Some candidate supports remain unresolved.");
            return false;
        }
    }
    if all {
        profiles8();
    }
    if all || matches!(mode, "--fixture" | "--orbit" | "--controls") {
        dashboard::stage("F2 controls", *progress);
        controls9();
    }
    if all || matches!(mode, "--fixture" | "--orbit") {
        frontier9(
            progress,
            mode == "--fixture",
            args.get(1).map(String::as_str),
        );
    }
    true
}

fn main() {
    dashboard::start();
    let mut progress = [0; 4];
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run8(&mut progress))) {
        Ok(true) => dashboard::row(
            if progress[3] > 0 {
                "Completed with open cases"
            } else {
                "Completed"
            },
            "completed",
            progress,
            None,
        ),
        Ok(false) => {
            dashboard::row("Unresolved", "completed", progress, None);
            std::process::exit(2);
        }
        Err(e) => {
            dashboard::row("Failed", "failed", progress, None);
            std::panic::resume_unwind(e);
        }
    }
}

// Optional Visualis v1 output. All strings substituted below are fixed
// stage labels, checked identifiers, hexadecimal orbit names or UTC stamps.
mod dashboard {
    use std::{
        env, fs,
        io::{Read, Write},
        path::{Path, PathBuf},
        sync::OnceLock,
    };
    const DEFINITION: &str = r#"{
  "protocol_version": 1,
  "experiment_id": "EXPID",
  "version": 1,
  "title": "SS4 · F2 · 6 and 7 releases · Nodus v9",
  "description": "Checks earlier fixed-triple bounds, the last 11 six-release orbits, then 81 seven-release orbits. The counters cover these 92 orbits only. The first screen reports projections retained before paired tests. Open masks include incomplete searches. A support model does not imply a decomposition.",
  "session": {
    "id": "SESSIONID",
    "title": "SS4 · exact completion checks",
    "group_id": "core",
    "group_title": "Nine or ten fixed triples",
    "planned_trials": 1
  },
  "run": {
    "cadence_s": 30
  },
  "datasets": [
    {
      "id": "totals",
      "mode": "snapshot",
      "dimensions": [
        {
          "id": "phase",
          "label": "Phase",
          "type": "string",
          "domain": "categorical"
        },
        {
          "id": "count",
          "label": "Orbits processed",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 92,
          "quantization": 1
        },
        {
          "id": "excluded",
          "label": "Masks excluded",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 1944,
          "quantization": 1
        },
        {
          "id": "checked",
          "label": "Models tested",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        },
        {
          "id": "open",
          "label": "Open masks",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 1944,
          "quantization": 1
        }
      ]
    },
    {
      "id": "cases",
      "mode": "append",
      "dimensions": [
        {
          "id": "orbit",
          "label": "Orbit",
          "type": "string",
          "domain": "categorical"
        },
        {
          "id": "masks",
          "label": "Masks",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 168,
          "quantization": 1
        },
        {
          "id": "input",
          "label": "First screen",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 262144,
          "quantization": 1
        },
        {
          "id": "budget",
          "label": "Retained at cutoff",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 262144,
          "quantization": 1
        },
        {
          "id": "live",
          "label": "After exchange",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": 262144,
          "quantization": 1
        },
        {
          "id": "models",
          "label": "Models tested",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        },
        {
          "id": "rejected",
          "label": "Capacity conflicts",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        },
        {
          "id": "exhausted",
          "label": "No remainder",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        },
        {
          "id": "open",
          "label": "Unresolved",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        },
        {
          "id": "incomplete",
          "label": "Incomplete lists",
          "type": "integer",
          "domain": "discrete",
          "min": 0,
          "max": null,
          "quantization": 1
        }
      ]
    }
  ],
  "widgets": [
    {
      "id": "phase",
      "title": "Phase",
      "kind": "kpi",
      "datasets": [
        "totals"
      ],
      "field": "phase",
      "reduce": "last"
    },
    {
      "id": "count",
      "title": "Orbits processed / 92",
      "kind": "kpi",
      "datasets": [
        "totals"
      ],
      "field": "count",
      "reduce": "last"
    },
    {
      "id": "excluded",
      "title": "Masks excluded / 1944",
      "kind": "kpi",
      "datasets": [
        "totals"
      ],
      "field": "excluded",
      "reduce": "last"
    },
    {
      "id": "checked",
      "title": "Models tested",
      "kind": "kpi",
      "datasets": [
        "totals"
      ],
      "field": "checked",
      "reduce": "last"
    },
    {
      "id": "open",
      "title": "Open masks",
      "kind": "kpi",
      "datasets": [
        "totals"
      ],
      "field": "open",
      "reduce": "last"
    },
    {
      "id": "projections",
      "title": "Projections by orbit",
      "kind": "chart",
      "datasets": [
        "cases"
      ],
      "option": {
        "xAxis": {
          "type": "category",
          "axisLabel": {
            "rotate": 50,
            "hideOverlap": true
          }
        },
        "yAxis": {
          "type": "value",
          "min": 0,
          "minInterval": 1,
          "name": "Projections"
        },
        "series": [
          {
            "name": "First screen",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "input"
            }
          },
          {
            "name": "After exchange",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "live"
            }
          }
        ]
      }
    },
    {
      "id": "models",
      "title": "First factors by orbit",
      "kind": "chart",
      "datasets": [
        "cases"
      ],
      "option": {
        "xAxis": {
          "type": "category",
          "axisLabel": {
            "rotate": 50,
            "hideOverlap": true
          }
        },
        "yAxis": {
          "type": "value",
          "min": 0,
          "minInterval": 1,
          "name": "Models"
        },
        "series": [
          {
            "name": "Tested",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "models"
            }
          },
          {
            "name": "Capacity conflict",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "rejected"
            }
          },
          {
            "name": "No common remainder",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "exhausted"
            }
          },
          {
            "name": "Open",
            "type": "bar",
            "datasetIndex": 0,
            "encode": {
              "x": "orbit",
              "y": "open"
            }
          }
        ]
      }
    },
    {
      "id": "details",
      "kind": "table",
      "title": "Exact counts by orbit",
      "datasets": [
        "cases"
      ]
    }
  ],
  "layout": [
    {
      "title": "Completion checks · 92 final orbits",
      "panels": [
        {
          "title": "Progress",
          "columns": 4,
          "widgets": [
            "phase",
            "count",
            "excluded",
            "checked",
            "open"
          ]
        },
        {
          "title": "Necessary conditions",
          "columns": 2,
          "widgets": [
            "projections",
            "models"
          ]
        },
        {
          "title": "Verification",
          "columns": 1,
          "widgets": [
            "details"
          ]
        }
      ]
    }
  ]
}"#;
    struct Run {
        dir: PathBuf,
        id: String,
    }
    static RUN: OnceLock<Run> = OnceLock::new();
    fn id() -> String {
        let mut b = [0u8; 16];
        fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut b)
            .unwrap();
        format!("{:032x}", u128::from_le_bytes(b))
    }
    fn publish(dir: &Path, name: &str, s: &str) {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        extern "C" {
            fn renameat2(fd: i32, src: *const i8, fd2: i32, dst: *const i8, flags: u32) -> i32;
        }
        let tmp = dir.join(format!(".{}.tmp", id()));
        let mut f = fs::File::create_new(&tmp).unwrap();
        f.write_all(s.as_bytes()).unwrap();
        f.sync_all().unwrap();
        drop(f);
        let c = |p: &Path| CString::new(p.as_os_str().as_bytes()).unwrap();
        let a = c(&tmp);
        let b = c(&dir.join(name));
        // Linux AT_FDCWD and RENAME_NOREPLACE
        if unsafe { renameat2(-100, a.as_ptr(), -100, b.as_ptr(), 1) } != 0 {
            panic!("publish failed {}", std::io::Error::last_os_error());
        }
        fs::File::open(dir).unwrap().sync_all().unwrap();
    }
    pub fn start() {
        let Ok(root) = env::var("VISUALIS_SPOOL") else {
            assert!(env::var_os("A2_RUN_ID").is_none());
            return;
        };
        let experiment = env::var("A2_RUN_ID").unwrap_or_else(|_| format!("ss4-{}", id()));
        let session = env::var("A2_SESSION").unwrap_or_else(|_| experiment.clone());
        for s in [&experiment, &session] {
            assert!(
                (1..=80).contains(&s.len())
                    && s.bytes()
                        .all(|x| x.is_ascii_alphanumeric() || x == b'-' || x == b'_')
            );
        }
        let dir = Path::new(&root).join(&experiment);
        fs::create_dir(&dir).unwrap();
        for sub in ["definitions", "pending"] {
            fs::create_dir(dir.join(sub)).unwrap();
        }
        let def = DEFINITION
            .replace("EXPID", &experiment)
            .replace("SESSIONID", &session);
        publish(&dir.join("definitions"), "00000001.json", &def);
        println!("VISUALIS {experiment}");
        assert!(RUN
            .set(Run {
                dir,
                id: experiment
            })
            .is_ok());
    }
    pub fn row(phase: &str, status: &str, counts: [usize; 4], case: Option<(&str, [usize; 9])>) {
        let Some(run) = RUN.get() else { return };
        let stamp = std::process::Command::new("date")
            .args(["-u", "+%Y-%m-%dT%H:%M:%S.%3NZ"])
            .output()
            .unwrap();
        assert!(stamp.status.success());
        let stamp = String::from_utf8(stamp.stdout).unwrap();
        let now = stamp.trim();
        let uid = id();
        let experiment = &run.id;
        let [n, m, c, o] = counts;
        let extra = if let Some((
            orbit,
            [masks, input, budget, live, models, rejected, exhausted, open, incomplete],
        )) = case
        {
            format!(
                r#","cases":[{{"orbit":"{orbit}","masks":{masks},"input":{input},"budget":{budget},"live":{live},"models":{models},"rejected":{rejected},"exhausted":{exhausted},"open":{open},"incomplete":{incomplete}}}]"#
            )
        } else {
            String::new()
        };
        let msg = format!(
            r#"{{"protocol_version":1,"experiment_id":"{experiment}","definition_version":1,"measurement_id":"{uid}","observed_at":"{now}","status":"{status}","datasets":{{"totals":[{{"phase":"{phase}","count":{n},"excluded":{m},"checked":{c},"open":{o}}}]{extra}}}}}"#
        );
        publish(&run.dir.join("pending"), &format!("{uid}.json"), &msg);
    }
    pub fn stage(label: &str, counts: [usize; 4]) {
        if env::var_os("A2_RUN_ID").is_some() && Path::new(".a2/stop").exists() {
            row("Stopped", "interrupted", counts, None);
            std::process::exit(75);
        }
        row(label, "running", counts, None);
    }
}
