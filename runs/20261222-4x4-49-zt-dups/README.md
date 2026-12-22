# Exact `C = 4.000000` (`4/1`) and Near-Square `C < 5` Realizations of `4x4:49` over Arbitrary Non-Commutative Rings `Z`

## Breakthrough Summary

An RTX 4090 ternary flip-graph search (`fmm gpu`, `a2` run `10f2634b`, `flags=524289` with dual Pareto `kDupBest` tracker, `1801.8s`, `64.72B` flips, `red_best = 510,805,689`, `dup_hits = 106,303`, `dup_max = 2`) escaped the `d = (49, 49, 49)` distinct-row subspace of the `Strassen^2` orbit over exact `Z_T = {-1, 0, 1}`.

Using the pure-Rust exact reverse-peeling triangle-DAG builder with explicit Tellegen transposition (`ats cob-exact-zt`), these duplicate-row `4x4:49` decompositions break the **`C = 5.000` (`Karstadt–Schwartz^2`) barrier over arbitrary non-commutative rings `Z`** with **zero fractions, zero scalings/shifts, and zero unary negations in `ALT`**:

- **Exact `C = 4/1 = 4.000000`** (`-20.00%` asymptotically vs. `Karstadt–Schwartz^2` `C = 5.000`, `-30.16%` vs. `PLinOpt 49_156` `C = 63/11 ≈ 5.727`): achieved by placing the duplicate-bearing leg on `P` (`d_P = 48` with `q_P = 1`, or `d_P = 47` with `q_P = 2`) and peeling `L` and `R` to zero slack (`q_L = 49 - d_L`, `q_R = 49 - d_R`).
- **Near-square `d = (19, 19, 19)`, `C = 149/30 ≈ 4.966667 < 5.000`** (`dup1-566-peeled-p/`): strictly beats `Karstadt–Schwartz^2` at **every power-of-4 size `n = 4^k >= 4`** with **`0` shifts and `0` unary negations across all six `.slp` files** (`COB = 77 = 24+26+27`, `ONE_SHOT_N4 = 196`: `-11.55%` at `n = 4`, `-6.16%` at `n = 16`, `-2.72%` at `n = 64`, `-1.18%` at `n = 256`, `-0.68%` at `n = 1,024`, minimum `-0.58%` at `n = 4,096`, `-0.67%` as `n → ∞`).
- **Zero-negation `C = 4/1` bundle** (`dup1-566-c4/`): **strictly `0` shifts and `0` unary negations across all six `.slp` files** (`ALT_{L,R,P}` and `CoB_{L,R,P}`, **`COB = 124 = 24+26+74`**, **`ONE_SHOT_N4 = 185`**; polished via `cob-ambient-q --fixed-cob`, `a2` run `09456ebd`, plus promoted `dup1-566-peeled-p` `CoB_L/R`; beats `PL156` from `n = 64` and `KS^2` from `n = 4^14`).
- **Near-square `d = (21, 25, 20)`, `C = 143/29 ≈ 4.931034 < 5.000`** (`dup2-586-peeled-p/`): beats `Karstadt–Schwartz^2` from `n = 4,096` (`-0.33%`) and asymptotically by `-1.38%`.

## Why Duplicate Rows Break `C = 5.000` Over `Z`

Any `4x4:49` scheme with pairwise distinct rows (`d_L = d_R = d_P = 49`) obeys `q_L >= 49 - d_L`, `q_R >= 49 - d_R`, and (by Tellegen transposition) `q_P >= 2(49 - d_P)`, forcing `C >= 1 + 1 + 1 + 2 = 5.000` under every single-level square or rectangular basis encoding (`Strassen^2` hits `C = 5.000` at `d = (16, 16, 16)`, `CORE = 132`).

When leg `P` has `U_P < 49` distinct canonical rows (up to sign), setting `d_P = U_P` eliminates all additions in `P^T` (`q_Pt = 0`); Tellegen transposition adds only the `49 - U_P` duplicate-accumulation additions (`q_P = 49 - U_P`), reducing `P`'s contribution to `C` from `2` to **`1`** (`C = 1 + 1 + 1 + 1 = 4/1 = 4.000000`). Peeling `P^T` further to `d_P < U_P` yields `q_P = (U_P - d_P) + (49 - d_P)`, giving `C_P = 2 - (49 - U_P)/(49 - d_P) < 2.000`, so `C < 5.000` with small `d_P ≈ 19..20`.

## Verified Raw Witnesses (`fmm verify` OK, `EXACT_Z` ternary)

All six raw `.scheme.txt` files from run `10f2634b` passed `fmm verify` (`rank 49 4x4x4 over Z (ternary)`).

| Witness File | `nnz` | `uniq (m0,m1,m2)` | `tri (m0,m1,m2)` | Best `peeled_d` | Best `C` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4x4x4_r49_dup2_d49-49-47_nnz586.scheme.txt` | `586` | `(49, 49, 47)` | `(32, 24, 28)` | `(21, 25, 20)` | **`4/1`** (`143/29` peeled) |
| `4x4x4_r49_dup1_d49-49-48_nnz566.scheme.txt` | `566` | `(49, 49, 48)` | `(32, 33, 32)` | `(19, 19, 19)` | **`4/1`** (`149/30` peeled) |
| `4x4x4_r49_dup1_d49-48-49_nnz572.scheme.txt` | `572` | `(49, 48, 49)` | `(32, 32, 34)` | `(19, 19, 19)` | **`4/1`** (`149/30` peeled) |
| `4x4x4_r49_dup1_d48-49-49_nnz562.scheme.txt` | `562` | `(48, 49, 49)` | `(26, 36, 28)` | `(23, 18, 22)` | **`4/1`** (`129/26` peeled) |
| `4x4x4_r49_dup1_d49-49-48_nnz564.scheme.txt` | `564` | `(49, 49, 48)` | `(22, 28, 26)` | `(27, 22, 23)` | **`4/1`** |
| `4x4x4_r49_5f3e97b76bf62bdf_best.scheme.txt` | `526` | `(49, 49, 49)` | `(27, 24, 24)` | `(22, 25, 25)` | `5/1` |

## Verified Factorization Bundles (`ALT_{L,R,P}.{sms,slp}`, `CoB_{L,R,P}.{sms,slp}`)

Each bundle in this directory was verified both inside `ats cob-exact-zt` and by an independent exact-integer Python script checking:
- every entry of all 6 `.sms` matrices is in `Z` (`denominator == 1`, zero fractions),
- `L' = ALT_L * CoB_L`, `R' = ALT_R * CoB_R`, `P' = (CoB_P * ALT_P)^T` satisfy all `4^6 = 4,096` non-commutative `4x4` Brent tensor equations over `Z`,
- all 6 `.slp` files evaluate over exact `Z` to their exact matrices with `0` scalings/shifts,
- `ALT_{L,R,P}.slp` contain exactly `0` unary negations.

| Bundle Dir | Base Witness | `d = (d_L, d_R, d_P)` | `CORE (L+R+P)` | Exact `C` | `COB (L+R+P)` | `ONE_SHOT_N4` | `CoB` `uneg`* | `beats KS^2` | `beats PL156` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dup1-566-c4/`** | `dup1 nnz566` (`p_mode=2`) | `(19, 19, 48)` | `61` (`30+30+1`) | **`4/1` (`4.000`)** | **`124`** (`24+26+74`) | **`185`** | **`0+0+0`** | **`n >= 4^14`** (`-20.0%` asym.) | `n >= 64` |
| **`dup2-586-c4/`** | `dup2 nnz586` (`p_mode=2`) | `(21, 25, 47)` | `54` (`28+24+2`) | **`4/1` (`4.000`)** | **`137`** (`29+34+74`) | **`191`** | **`0+0+2`** | **`n >= 4^9`** (`-20.0%` asym.) | **`n >= 64`** |
| **`dup1-566-peeled-p/`** | `dup1 nnz566` (`p_mode=2`, `--peel-p`) | `(19, 19, 19)` | `119` (`30+30+59`) | **`149/30` (`4.967`)** | `77` (`24+26+27`) | `196` | **`0+0+0`** | **all `n = 4^k >= 4`** | `n >= 64` |
| **`dup2-586-peeled-p/`** | `dup2 nnz586` (`p_mode=2`, `--peel-p`) | `(21, 25, 20)` | `108` (`28+24+56`) | **`143/29` (`4.931`)** | **`96`** (`29+34+33`) | **`204`** | **`0+0+1`** | `n >= 4,096` (`-0.01%` at `64`) | `n >= 64` |

*\*Note on accounting:* Leading constants `C` depend solely on `ALT`, which has strictly `0` scalings and `0` unary negations in every bundle. The `CoB` `uneg` counts reflect output lines emitted as `o_i := -t_j;` by `slp-opt-q` (`allow_row_sign=false`); under standard integer additive-complexity conventions (`arXiv:2611.12907` Lemma 2.2, `fmm_add_reduction`, Perminov, Numaro), unary negations are free (absorbed into binary subtractions or product signs). Even if charged `+1`, `C` is strictly invariant.

## Exact Recursive Operation Counts `F_total(4^k)`

Using $T_{\text{core}}(k) = 49^k + \sum_M \frac{q_M}{49 - d_M}(49^k - d_M^k)$ and $T_{\text{CoB}}(k) = \sum_M \frac{c_M}{d_M - 16}(d_M^k - 16^k)$ against `Karstadt–Schwartz^2` ($5 \cdot 49^k - 4 \cdot 16^k + 6k \cdot 16^k$) and `PLinOpt 49_156` ($\frac{63}{11} 49^k - \frac{52}{11} 16^k$):

| `k` | `n = 4^k` | `dup1-566-c4` vs `KS^2` | `dup2-586-c4` vs `KS^2` | `dup1-566-peeled-p` vs `KS^2` | `dup2-586-peeled-p` vs `KS^2` | `dup1-566-c4` vs `PL156` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 4 | `-15.52%` | `-13.36%` | **`-11.55%`** | `-8.66%` | `+14.15%` |
| 2 | 16 | `-7.04%` | `-4.23%` | **`-6.16%`** | `-2.83%` | `+4.17%` |
| 3 | 64 | `-1.08%` | `+1.22%` | **`-2.72%`** | **`-0.01%`** | **`-2.42%`** |
| 4 | 256 | `+1.86%` | `+3.08%` | **`-1.18%`** | `+0.51%` | `-6.15%` |
| 6 | 4,096 | `+2.93%` | `+2.10%` | **`-0.58%`** | **`-0.42%`** | `-9.35%` |
| 10 | 1,048,576 | `+1.36%` | **`-1.64%`** | **`-0.66%`** | **`-1.30%`** | `-11.50%` |
| ∞ | ∞ | **`-20.00%`** | **`-20.00%`** | **`-0.67%`** | **`-1.38%`** | **`-30.16%`** |

## Provenance & Reproduction

- **GPU discovery run:** `a2` run `10f2634b` (`gpum`, RTX 4090, `fmm-gpu-4x4-zt-dup-30m`, `flags=524289`, `seed=4951`, `1801.8s`, `DONE exit=0`, Visualis `fmm-gpu-4x4-zt-dup-r49-30m: pending=0 rejected=0 stale=0`).
  - `flips=64,719,255,786` (`35.93M/s`), `steps=179.18M/s`, `plus=510,913,743`, `red_best=510,805,689`, `dup_hits=106,303`, `dup_max=2`, `regs=160`.
- **Factorization builder:**
```bash
cargo build --release -p ats --no-default-features
./target/release/ats cob-exact-zt \
  --scheme runs/20261222-4x4-49-zt-dups/4x4x4_r49_dup1_d49-49-48_nnz566.scheme.txt \
  --p-mode auto --trials 6000 --bp-trials 1600 --threads 8 --seed 42 \
  --out-prefix work/results/4x4-49-zt-c4/dup1-566-c4
# Add --peel-p for the d=(19,19,19), C=149/30 bundle.
```

*Note:* These witnesses are currently at `dup_max = 2` (1 leg with duplicates). Reaching **`max_d <= 48`** (at least 1 duplicate on **all three legs**) in a future RTX 4090 run would immediately hit the universal lower bound **`C = 2.000`** over `Z`.
