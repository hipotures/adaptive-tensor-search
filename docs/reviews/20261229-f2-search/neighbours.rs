//! Static controls. For each of the first four exports per route class,
//! compare all ordinary directed flips before and after the shortcut.
use fmm::{lift, scheme::Scheme};
use std::{env, fs, path::Path};
fn test(path: &Path, original: bool) -> [usize; 6] {
    let mut s = Scheme::parse(&fs::read_to_string(path).unwrap()).unwrap();
    s.verify().unwrap();
    assert_eq!(lift::ternary_mod4_consistent(&s), original);
    let mut counts = [0; 6];
    for z in 0..3 {
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        for i in 0..s.rank() {
            for j in 0..s.rank() {
                if i == j || s.terms[i][z] != s.terms[j][z] {
                    continue;
                }
                let (a, b) = (s.terms[i], s.terms[j]);
                s.terms[i][x] ^= b[x];
                s.terms[j][y] ^= a[y];
                assert!(s.terms[i][x] != 0 && s.terms[j][y] != 0);
                s.verify().unwrap();
                counts[2 * z] += 1;
                counts[2 * z + 1] += usize::from(lift::ternary_mod4_consistent(&s));
                s.terms[i] = a;
                s.terms[j] = b;
            }
        }
    }
    counts
}
fn main() {
    let args: Vec<_> = env::args_os().skip(1).collect();
    assert_eq!(args.len(), 2, "usage: neighbours ORIGINALS EXPORTS");
    let dir = Path::new(&args[1]);
    let manifest = fs::read_to_string(dir.join("sources.tsv")).unwrap();
    for route in ["AB:direct", "AB:flip:"] {
        let pairs: Vec<_> = manifest
            .lines()
            .skip(1)
            .map(|s| s.split('\t').collect::<Vec<_>>())
            .filter(|row| row[2].starts_with(route))
            .take(4)
            .collect();
        assert_eq!(pairs.len(), 4);
        let mut total = [[0; 6]; 2];
        std::thread::scope(|scope| {
            let mut jobs = vec![];
            for p in &pairs {
                for side in 0..2 {
                    let path = if side == 0 {
                        Path::new(&args[0]).join(p[1])
                    } else {
                        dir.join(p[0])
                    };
                    jobs.push((side, scope.spawn(move || test(&path, side == 0))));
                }
            }
            for (side, j) in jobs {
                for (dst, src) in total[side].iter_mut().zip(j.join().unwrap()) {
                    *dst += src;
                }
            }
        });
        println!(
            "route={route} exports={:?} [A,pass,B,pass,C,pass] before={:?} after={:?}",
            pairs.iter().map(|p| p[0]).collect::<Vec<_>>(),
            total[0],
            total[1]
        );
    }
}
