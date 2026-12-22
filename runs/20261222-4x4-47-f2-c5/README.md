# Exact `C = 5.000000` Mixed-Basis Realizations for All Five Known `4x4:47` `F2` Classes

## Result

Using the pure-Rust reverse-peeling 3-row XOR triangle-DAG solver (`ats cob-exact-f2`) with Boyar–Peralta CoB screening, **all five known pairwise inequivalent `4x4:47` decompositions over `F2`** (Tomar, *Local optimality of rank-47 schemes for 4x4 matrix multiplication over F2*, Zenodo `10.5281/zenodo.24645836` / `10.5281/zenodo.23652770`) achieve the **exact flip-free distinct-row leading-constant barrier**:

$$C = 1 + \frac{q_L}{47 - d_L} + \frac{q_R}{47 - d_R} + \frac{q_P}{47 - d_P} = 1 + 1 + 1 + 2 = \mathbf{5} \quad (5/1).$$

Each scheme is cyclically permuted via $\mathrm{tr}(ABC) = \mathrm{tr}(BCA) = \mathrm{tr}(CAB)$ so that its fewest-triangle leg sits on $P$, minimizing core XOR count while preserving the full `4x4` Brent tensor equations over `F2`.

## Verified Witnesses

Every bundle (`ALT_{L,R,P}.{sms,slp}`, `CoB_{L,R,P}.{sms,slp}`, `*-summary.json`) was verified both inside `ats` and by an independent Python script checking:
- `4x4` Brent tensor equations over `F2` on the input triple,
- exact factorizations `ALT_L * CoB_L == L`, `ALT_R * CoB_R == R`, `CoB_P * ALT_P == P`,
- rank `16` for all three CoB matrices and `47` distinct nonzero rows per leg,
- exact evaluation of all 6 `.slp` files with `0` unary negations,
- exact rational `C = 5/1` with `q_L = 47 - d_L`, `q_R = 47 - d_R`, `q_P = 2 * (47 - d_P)`.

| Class | Source / PLinOpt Match | `tri(L, R, P^T)` | `d = (d_L, d_R, d_P)` | `CORE = (q_L, q_R, q_P)` | `P^T` Peeled | `C` | `COB = (c_L, c_R, c_P)` | `ONE_SHOT_N4` | `beats PL166 from n` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C5`** | `PLinOpt 4x4x4_47_mod_2` (`170` std) | `(24, 24, 3)` | `(23, 23, 44)` | `24 + 24 + 6 = 54` | `3` | **`5/1`** | `20 + 20 + 77 = 117` | **`171`** | **`16`** (`-2.94%`) |
| **`AT47`** | `Tomar at47.txt` (Fawzi et al. 2022) | `(21, 21, 13)` | `(26, 26, 37)` | `21 + 21 + 20 = 62` | `10` | **`5/1`** | `26 + 26 + 74 = 126` | `188` | `64` (`-3.30%`) |
| **`C3`** | `PLinOpt 4x4x4_47_mod_2_166` (`166` std) | `(23, 23, 7)` | `(24, 24, 40)` | `23 + 23 + 14 = 60` | `7` | **`5/1`** | `29 + 29 + 70 = 128` | `188` | `64` (`-4.57%`) |
| **`KM47`** | `PLinOpt 4x4x4_47_mod_2_167` (`167` std) | `(23, 22, 5)` | `(24, 25, 42)` | `23 + 22 + 10 = 55` | `5` | **`5/1`** | `29 + 31 + 73 = 133` | `188` | `64` (`-3.90%`) |
| **`C4`** | `Tomar c4_47.txt` (absent in PLinOpt) | `(21, 21, 7)` | `(26, 26, 43)` | `21 + 21 + 8 = 50` | `4` | **`5/1`** | `49 + 47 + 91 = 187` | `237` | `1024` (`-1.86%`) |

*Note:* The five triangle-count multisets (`sum = 55, 53, 51, 50, 49`) are pairwise distinct and uniquely separate all five equivalence classes under `GL_4(F_2)^3` and leg permutation.

## Exact Triangle-Peeling Optimality on `P^T` (and Unconditional `d_M` Optimality)

All 15 legs across all 5 classes reach the exact maximum pure 3-row XOR triangle-DAG peeling count. The only two legs where `peeled < tri` are:
- **`AT47.P^T`** (`13` triangles → `10` peeled): decomposes into a 6-triangle component (`12` vertices, rank `6`, all `6` peeled) plus a single **Fano plane `PG(2, F_2)`** (`7` vertices, `7` triangles, rank `3`, max `7 - 3 = 4` peeled). Thus `d_P = 37` is exact optimal for pure triangle-DAG peeling (`log_4 37 ≈ 2.6047`).
- **`C4.P^T`** (`7` triangles → `4` peeled): consists of a single **Fano plane `PG(2, F_2)`** (`7` vertices, `7` triangles, rank `3`, max `4` peeled). Thus `d_P = 43` is exact optimal.

**Unconditional `d_M` minimality among all `C = 5` encodings:** Because all 47 rows of each leg are pairwise distinct over `F_2`, achieving zero slack `q_M = 47 - d_M` in `M_alt` (necessary for `C = 5`) requires all `d_M` basis inputs to appear directly as canonical rows of `M_alt` with zero helper gates. Therefore no arbitrary `M_cob in F_2^{d x 16}` containing auxiliary vectors outside the rows of `M` can achieve `C = 5` at a smaller `d_M`; the reported `d = (d_L, d_R, d_P)` triples are exact minima over *all* single-level `C = 5` factorizations (and by Tellegen transposition on `P^T`).

**Cyclic-permutation invariance and memory trade-off:** For any exact `C = 5` scheme where both `ALT` and `CoB` obey exact Tellegen transposition (`q_P = 2(47-d)` and `c_P = c_in + (d-16)`), swapping a leg between input and output satisfies $F_{\text{out}}(4^k) - F_{\text{in}}(4^k) = 47^k - 16^k$, independent of `d` and `c_in`. Placing the fewest-triangle leg on `P` minimizes `CORE` (`54` vs. `75` on `C5`) and keeps transformed inputs smaller (`23^k` vs. `44^k`), though it does not reduce total recursive XORs (beyond minor Boyar–Peralta variation). In full mixed recursion, intermediate output buffers scale as $n^{\log_4 d_P}$ (`d_P = 37..44`); square `d = (16, 16, 16)` encodings avoid this memory overhead.

## Exact Recursive Operation Count `F(4^k)` vs. PLinOpt `47_166` (`166` XORs, `C = 197/31`)

Using the exact recurrence $T_{\text{core}}(k) = 47 T_{\text{core}}(k-1) + \sum_M q_M d_M^{k-1}$ with $T_{\text{core}}(0) = 1$, plus $T_{\text{CoB}}(k) = \sum_M c_M \frac{d_M^k - 16^k}{d_M - 16}$:

| `k` | `n = 4^k` | Winning Class | vs. `PL166` | `AT47 / PL166` | `C3 / PL166` | `C5 / PL166` | `C4 / PL166` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4 | `PL166` | `0.00%` | `1.1033x` | `1.1033x` | `1.0235x` | `1.3333x` |
| 2 | 16 | **`C5`** | **`-2.94%`** | `1.0311x` | `1.0210x` | `0.9706x` | `1.2154x` |
| 3 | 64 | **`C5`** | **`-6.95%`** | `0.9670x` | `0.9543x` | `0.9305x` | `1.1108x` |
| 4 | 256 | **`C5`** | **`-9.67%`** | `0.9180x` | `0.9074x` | `0.9033x` | `1.0342x` |
| 5 | 1024 | **`C3`** | **`-12.41%`** | `0.8825x` | `0.8759x` | `0.8854x` | `0.9814x` |
| 6 | 4096 | **`C3`** | **`-14.51%`** | `0.8573x` | `0.8549x` | `0.8733x` | `0.9456x` |
| 7 | 16384 | **`AT47`** | **`-16.06%`** | `0.8394x` | `0.8405x` | `0.8648x` | `0.9208x` |
| 10 | 1048576 | **`AT47`** | **`-18.99%`** | `0.8101x` | `0.8165x` | `0.8483x` | `0.8786x` |
| 12 | 16777216 | **`AT47`** | **`-19.92%`** | `0.8008x` | `0.8079x` | `0.8404x` | `0.8619x` |

Asymptotically, `C -> 5.000` approaches `5 / (197/31) = 155/197 ≈ 0.7868x` (`-21.32%`) against PLinOpt's standard-basis `166`-XOR record, with `AT47` dominating for all $n \ge 16{,}384$ because of its lowest second-order exponent $\log_4 37 \approx 2.6047$.

## Reproduction

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release -p ats --no-default-features
./target/release/ats cob-exact-f2 \
  --prefix work/inputs/4x4-ref/tomar-canon/<NAME> \
  --trials 10000 --bp-runs 512 --threads 16 --seed 42 \
  --out-prefix work/results/4x4-f2/exact-c5-all5/<NAME>
```

Inputs are sourced from:
- `https://zenodo.org/api/records/23652770/files/mm444-f2-local-optimality-code-v2.0.zip/content` (`repo/schemes/{at47,km47,c3_47,c4_47,c5_47}.txt`),
- `https://github.com/jgdumas/plinopt` (`data/4x4x4_47_mod_2{,_166,_167}_{L,R,P}.sms`).

Note that `C5` (`PL_C5`) reaches `ONE_SHOT_N4 = 171` (`CoB_P = 77` even after `4096` BP runs at `--trials 20000`), just `1` XOR above PLinOpt's standard-basis `170` while cutting asymptotic `C` from `201/31 (6.484)` to exact `5/1 (5.000)`.

## `GL_4(F_2)^3` Isotropy Sweep (`C5-iso-170/`)

Using `ats cob-iso-f2` (commit `f6b3410`), we kept `ALT_{L,R,P}`, `d = (23, 23, 44)`, `CORE = 54 (24+24+6)`, and exact `C = 5/1` invariant while sweeping `GL_4(F_2)^3` isotropies on `CoB_{L,R,P^T}`:

| Run | Host / Seed | Elapsed / Isotropies | `COB (L+R+P)` | `ONE_SHOT_N4` | `best_nnz` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `c3cb540b` (stopped) | `gpum` 16T / `707` | `735.7s` / `539,728,559` (`733.7k/s`) | `116` (`20+20+76`) | **`170`** | `276` |
| **`295ebed2`** (`C5-iso-170/`) | `gpum` 32T / `708` | `1800.1s` / `1,063,859,585` (`591.0k/s`) | **`116` (`20+20+76`)** | **`170`** | `276` |
| `bc0683aa` (coord-descent) | `tensor` 16T / `910` | `1801.1s` / `120` restarts, `19,131,840` scored (`10.6k/s`) | `116` (`20+20+76`) | `170` | `276` |
| `2ed3ef1e` (coord-descent, `C5-iso`) | `tensor` 16T | `901.2s` / `54` restarts, `7,902,720` scored (`8.8k/s`) | `116` (`20+20+76`) | `170` | `276` |

- Independently verified in Python (`FACTOR=OK`, `BRENT=OK` RowMajor, all 6 `.slp` match `.sms`, `CORE=54`, `COB=116`, `ONE_SHOT_N4=170`).
- Matches PLinOpt's `arXiv:2609.12027` standard-basis `170` XORs already at `n = 4` while reducing asymptotic `C` from `201/31 (6.484)` to exact **`5/1 (5.000)`**.
- Both random/elementary walks (`1.6B` isotropies across seeds `707`/`708`) and `174` total random-restart exhaustive per-axis `GL_4(F_2)` coordinate-descent runs (`bc0683aa`: `120` restarts, `19.1M` scored; `2ed3ef1e`: `54` restarts, `7.9M` scored, `--bp-runs 256 --top-k 256` starting from `C5-iso`) consistently converged to the exact same **`COB = 116 (20+20+76)`, `ONE_SHOT_N4 = 170`, `nnz = 276`** floor for this fixed `(ALT_L, ALT_R, ALT_P)` triangle-DAG factorization. Further progress below `170` requires varying the peeled subset `S` jointly with `GL_4(F_2)^3` (or tightening Boyar–Peralta on `CoB_P` directly).
