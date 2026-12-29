//! Classify the AB product span after every directed C-shared flip.
//! Use the FMM sign filter on the resulting equal-length scheme.
#[allow(dead_code)]
mod pair_span;
use fmm::{lift, scheme::Scheme};
use pair_span::{bit, dims, load, Basis};
use std::{env, fs, path::Path};
type Counts = [[usize; 3]; 4];
fn inspect(p: &Path) -> Counts {
    let (n, ts) = load(p);
    let [da, db, _] = dims(n);
    let mut scheme = Scheme::parse(&fs::read_to_string(p).unwrap()).unwrap();
    assert_eq!(scheme.terms, ts);
    let mut b = Basis::new(da * db, ts.len());
    for (i, t) in ts.iter().enumerate() {
        b.insert(t[0], t[1], db, i)
    }
    let mut counts = Counts::default();
    for (i, a) in ts.iter().enumerate() {
        for (j, d) in ts.iter().enumerate() {
            if i == j || a[2] != d[2] {
                continue;
            }
            let (inside, drop) = b.probe(d[0], a[1], db, i, j);
            let grows = !inside && b.kernel.iter().any(|v| bit(v, i) != bit(v, j));
            let bucket = if drop {
                1
            } else if inside {
                0
            } else if grows {
                3
            } else {
                2
            };
            scheme.terms[i][0] ^= d[0];
            scheme.terms[j][1] ^= a[1];
            assert_ne!(scheme.terms[i][0], 0);
            assert_ne!(scheme.terms[j][1], 0);
            scheme.verify().unwrap();
            counts[bucket][0] += 1;
            if lift::ternary_mod4_consistent(&scheme) {
                counts[bucket][1] += 1;
                let result = lift::ternary_lift(&scheme, 1, 1);
                assert!(result.mod4_consistent);
                if let Some(z) = result.lifted {
                    z.verify().unwrap();
                    counts[bucket][2] += 1;
                }
            }
            scheme.terms[i] = *a;
            scheme.terms[j] = *d;
        }
    }
    counts
}
fn main() {
    for dir in env::args().skip(1) {
        if Path::new(&dir).is_file() {
            signed_control(Path::new(&dir));
            continue;
        }
        let mut paths: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|p| p.unwrap().path())
            .filter(|p| p.to_string_lossy().ends_with(".scheme.txt"))
            .collect();
        paths.sort();
        assert!(!paths.is_empty());
        let mut total = Counts::default();
        let mut source_count = [0; 4];
        let threads = std::thread::available_parallelism()
            .unwrap()
            .get()
            .min(16)
            .min(paths.len());
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads)
                .map(|w| {
                    let paths = &paths;
                    scope.spawn(move || {
                        paths
                            .iter()
                            .skip(w)
                            .step_by(threads)
                            .map(|p| inspect(p))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for job in jobs {
                for v in job.join().unwrap() {
                    for k in 0..4 {
                        total[k][0] += v[k][0];
                        total[k][1] += v[k][1];
                        total[k][2] += v[k][2];
                        source_count[k] += usize::from(v[k][1] > 0);
                    }
                }
            }
        });
        println!(
            "seeds={} [total,pass,exact_first_assignment] same={:?} shrink={:?} replace={:?} grow={:?} pass_sources={:?}",
            paths.len(),
            total[0],
            total[1],
            total[2],
            total[3],
            source_count
        );
    }
}

// A positive control using signs that are already available in the four
// published incumbents. Keep at most one exact witness per directed flip.
fn signed_control(path: &Path) {
    use fmm::scheme::Ring;
    let s = Scheme::parse(&fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(s.ring, Ring::ZT);
    s.verify().unwrap();
    let get = |i: usize, d: usize| (s.terms[i][d], s.neg[i][d]);
    let swap = |(x, y)| (y, x);
    let add = |(p, q): (u128, u128), (x, y): (u128, u128)| {
        if (p & x) | (q & y) != 0 {
            return None;
        }
        Some(((p | x) & !(q | y), (q | y) & !(p | x)))
    };
    let mut total = [[0; 2]; 3];
    for z in 0..3 {
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        for i in 0..s.rank() {
            for j in 0..s.rank() {
                if i == j {
                    continue;
                }
                let (u, v) = get(i, z);
                let (p, q) = get(j, z);
                if u | v != p | q {
                    continue;
                }
                total[z][0] += 1;
                let opposite = (u, v) == (q, p);
                if !opposite && (u, v) != (p, q) {
                    continue;
                }
                for minus in [false, true] {
                    let Some(a) = add(get(i, x), if minus { swap(get(j, x)) } else { get(j, x) })
                    else {
                        continue;
                    };
                    let Some(b) = add(
                        get(j, y),
                        if minus == opposite {
                            swap(get(i, y))
                        } else {
                            get(i, y)
                        },
                    ) else {
                        continue;
                    };
                    assert!(a != (0, 0) && b != (0, 0));
                    let mut out = s.clone();
                    (out.terms[i][x], out.neg[i][x]) = a;
                    (out.terms[j][y], out.neg[j][y]) = b;
                    out.verify().unwrap();
                    total[z][1] += 1;
                    break;
                }
            }
        }
    }
    println!(
        "{} [directed,exact_transported] A={:?} B={:?} C={:?}",
        path.file_name().unwrap().to_string_lossy(),
        total[0],
        total[1],
        total[2]
    );
}
