use std::time::Instant;

fn main() {
    println!("format,fingerprint,free,baseline_ms,prototype_ms");
    for (i, path) in std::env::args().skip(1).enumerate() {
        let input = std::fs::read_to_string(path).unwrap();
        macro_rules! evaluate {
            ($lib:ident) => {{
                let s = $lib::scheme::Scheme::parse(&input).unwrap();
                s.verify().unwrap();
                let fp = s.fingerprint();
                let now = Instant::now();
                let r = $lib::lift::ternary_lift(&s, 1 << 20, fp);
                let z = r.lifted.expect("expected positive control");
                z.verify().unwrap();
                let elapsed = now.elapsed().as_secs_f64() * 1000.0;
                let identity = (
                    s.fmt.to_string(),
                    fp,
                    r.dim,
                    r.vars,
                    r.equations,
                    r.hard_positions,
                    r.best_violations,
                    r.exhaustive,
                    z.to_text("verified", "review"),
                );
                (identity, elapsed)
            }};
        }
        let (old, new) = if i % 2 == 0 {
            (evaluate!(baseline), evaluate!(prototype))
        } else {
            let new = evaluate!(prototype);
            (evaluate!(baseline), new)
        };
        assert_eq!(old.0, new.0);
        let ((format, fp, dim, ..), orig) = old;
        println!("{format},{fp:016x},{dim},{orig:.3},{:.3}", new.1);
    }
}
