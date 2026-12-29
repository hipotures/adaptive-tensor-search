//! Rebuild exact ZT parents from F2 supports and one bit per nonzero entry.
//! The archived sign stream does not include absolute paths or duplicate supports.
use fmm::scheme::{Ring, Scheme};
use std::io::{self, BufRead};
use std::path::Path;
use std::{env, fs};

fn validate(binary: &Scheme, signed: &Scheme) {
    assert_eq!(signed.ring, Ring::ZT);
    assert_eq!(signed.fmt, binary.fmt);
    assert_eq!(signed.rank(), binary.rank());
    signed.verify().expect("invalid signed parent");
    for i in 0..binary.rank() {
        for d in 0..3 {
            assert_eq!(signed.terms[i][d] | signed.neg[i][d], binary.terms[i][d]);
        }
    }
}

fn positions(s: &Scheme, mut visit: impl FnMut(usize, usize, u128)) {
    // Sorting here improves compression across seeds. Preserve the actual file order.
    let mut order: Vec<_> = (0..s.rank()).collect();
    order.sort_by_key(|&i| s.terms[i]);
    for i in order {
        for d in 0..3 {
            let mut mask = s.terms[i][d];
            while mask != 0 {
                visit(i, d, 1 << mask.trailing_zeros());
                mask &= mask - 1;
            }
        }
    }
}

fn decode(binary: &Scheme, bits: &str) -> Scheme {
    let mut signed = binary.clone();
    signed.ring = Ring::ZT;
    signed.neg = vec![[0; 3]; binary.rank()];
    let mut stream = bits.bytes();
    positions(binary, |i, d, bit| match stream.next() {
        Some(b'1') => {
            signed.terms[i][d] ^= bit;
            signed.neg[i][d] |= bit;
        }
        Some(b'0') => (),
        _ => panic!("missing or invalid sign"),
    });
    assert!(stream.next().is_none(), "extraneous signs");
    validate(binary, &signed);
    signed
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "usage: signs pack BINARY SOURCES... | signs restore BINARY OUTPUT"
    );
    let pack = args[0] == "pack";
    if !pack {
        assert_eq!(args[0], "restore");
        assert_eq!(args.len(), 3);
        fs::create_dir(&args[2]).expect("provide a fresh signed output directory");
    }
    let mut rows = io::stdin().lock().lines();
    let mut files: Vec<_> = fs::read_dir(&args[1])
        .unwrap()
        .map(|p| p.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with("_f2.scheme.txt"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    let mut nnz = 0usize;
    for file in &files {
        let name = file.file_name().unwrap().to_str().unwrap();
        let text = fs::read_to_string(file).unwrap();
        let source = text
            .lines()
            .find_map(|s| {
                s.strip_prefix("# source=mod-2 reduction of ")?
                    .strip_suffix(" (ats reduce-mod)")
            })
            .unwrap();
        assert_eq!(
            Path::new(source).file_name().unwrap().to_str(),
            Some(source)
        );
        let binary = Scheme::parse(&text).unwrap();
        assert_eq!(binary.ring, Ring::F2);
        binary.verify().expect("invalid binary input");
        if pack {
            let mut originals = args[2..]
                .iter()
                .map(|s| Path::new(s).join(source))
                .filter(|p| p.is_file())
                .map(|p| Scheme::parse(&fs::read_to_string(p).unwrap()).unwrap());
            let signed = originals
                .next()
                .unwrap_or_else(|| panic!("missing {source}"));
            for other in originals {
                assert_eq!(other, signed, "conflicting copies of {source}");
            }
            validate(&binary, &signed);
            let mut signs = String::new();
            positions(&binary, |i, d, bit| {
                signs.push(if signed.neg[i][d] & bit == 0 {
                    '0'
                } else {
                    '1'
                })
            });
            assert_eq!(decode(&binary, &signs), signed);
            nnz += signs.len();
            println!("{name}\t{signs}");
        } else {
            let row = rows.next().expect("missing seed").unwrap();
            let (id, signs) = row.split_once('\t').unwrap();
            assert_eq!(id, name);
            let signed = decode(&binary, signs);
            let restored = signed.to_text("ats_signed_parent", source);
            let output = Path::new(&args[2]).join(name);
            fs::write(&output, restored).unwrap();
            assert_eq!(
                Scheme::parse(&fs::read_to_string(output).unwrap()).unwrap(),
                signed
            );
            nnz += signs.len();
        }
    }
    if !pack {
        assert!(rows.next().is_none(), "extraneous parents");
    }
    eprintln!("Verified {} pairs and {nnz} signs", files.len());
}
