# Exact `C = 2.000000` (`2/1`) Universal Lower-Bound Realization of `4x4:49` over Arbitrary Non-Commutative Rings `Z`

## Historic Result

By switching `kDupBest` (`flags=524289`) in `crates/fmm/` to target **`legs_with_dup`** (`75%` of walks maximizing `(legs_with_dup, dmin, dup_sum, -nnz)`, `25%` maximizing `(dup_sum, -nnz)`) with shorter resets (`--plateau 15000 --plus-denom 150`), RTX 4090 run **`34513f00`** (`1801.2s`, `194.67B` flips at `108.11M flips/s`, `235.66M steps/s`, `dup_hits = 2,498,566`, `dup_max = 3`, Visualis `fmm-gpu-4x4-zt-legs-r49-30m: pending=0 rejected=0 stale=0`) achieved:

- **`[3.445s]` `LEGS=2` (`C = 3/1 = 3.000`)** on `d = (48, 49, 48)` (`nnz=592`) and later `d = (49, 48, 48)` (`nnz=568`).
- **`[927.012s]` `LEGS=3` (`C = 2/1 = 2.000000`)** on **`4x4x4_r49_legs3_dup3_d48-48-48_nnz570.scheme.txt`** (`d = (48, 48, 48)`, `dup_sum = 3`, `nnz = 570`)!

This attains the **universal Beniamini–Schwartz leading-constant lower bound `C = 2.000`** for non-commutative `4x4:49` matrix multiplication over **arbitrary non-commutative rings `Z`** (no fractions, no `1/2`, no scalings/shifts, pure `{-1, 0, 1}` tensor entries):
- **`-60.00%` asymptotically** vs. `Karstadt–Schwartz^2` (`C = 5.000`),
- **`-65.08%` asymptotically** vs. `PLinOpt 49_156` (`C = 63/11 ≈ 5.727`).

## Verified Duplicate Structure (`4x4x4_r49_legs3_dup3_d48-48-48_nnz570.scheme.txt`)

- `leg L`: `48` unique canonical rows (duplicate pair `(31, +1)` and `(39, -1)`).
- `leg R`: `48` unique canonical rows (duplicate pair `(7, -1)` and `(18, -1)`).
- `leg P`: `48` unique canonical rows (duplicate pair `(30, +1)` and `(40, -1)`).

All 10 raw `.scheme.txt` witnesses from run `34513f00` passed `fmm verify` (`rank 49 4x4x4 over Z (ternary)`).

## Verified Factorization Bundles (`legs3-c2/` and `legs3-peeled-d24/`)

Both bundles were verified by `fmm verify` / `ats` and by an independent exact-integer Python script checking all `4^6 = 4,096` non-commutative `4x4` Brent tensor equations over `Z` (`denominator == 1`, zero fractions, zero shifts, zero unary negations in `ALT`), and exact evaluation of all 6 `.slp` files:

| Bundle Dir | `d = (d_L, d_R, d_P)` | `CORE (L+R+P)` | Exact `C` | `COB (L+R+P)` | `COB uneg` | `ONE_SHOT_N4` | Permanent Beat vs `PL156` | Permanent Beat vs `KS^2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`legs3-c2/`** | **`(48, 48, 48)`** | **`1`** (`0+0+1`) | **`2/1` (`2.000000`)** | **`167`** (`45+45+77`) | **`0+0+0`** | **`168`** | **`n >= 4,096` (`4^6`)** (`-65.08%` asym.) | **`n >= 4^17`** (`-60.00%` asym.) |
| **`legs3-peeled-d24/`** | `(24, 24, 24)` | `97` (`24+24+49`) | **`122/25` (`4.880000`)** | `113` (`35+34+44`) | **`0+0+0`** | `210` | `n >= 256` (`-14.65%` at `4^10`) | `n >= 4,096` (`-0.68%`, `-2.40%` asym.) |

In `legs3-c2/`:
- `ALT_L.slp`: **`0` additions/subtractions, `0` shifts, `0` unary negations** (`49` wire copies),
- `ALT_R.slp`: **`0` additions/subtractions, `0` shifts, `0` unary negations** (`49` wire copies),
- `ALT_P.slp`: **`1` binary addition/subtraction, `0` shifts, `0` unary negations** (merges the single duplicate pair in `P`).
- Exact core recurrence: $T_{\text{core}}(4^k) = 2 \cdot 49^k - 48^k$ (`C = 2/1 = 2.000000` exact!).

## Complementary `4x4:49` Family Summary

| Bundle | `d` | `CORE` | Exact `C` | Best Regime |
| :--- | :---: | :---: | :---: | :--- |
| **`legs3-c2/`** | `(48, 48, 48)` | **`1`** | **`2/1` (`2.000`)** | Universal theoretical lower bound over `Z` (`-60.0%` vs `KS^2`) |
| **`legs3-peeled-d24/`** | `(24, 24, 24)` | `97` | **`122/25` (`4.880`)** | Lowest low-dimension `C < 5`, beats `KS^2` from `n = 4,096` |
| `dup1-566-c4/` | `(19, 19, 48)` | `61` | `4/1` (`4.000`) | Strict `0` shifts, `0` uneg across all 6 SLPs (`COB = 124`, `ONE_SHOT_N4 = 185`) |
| `dup1-566-peeled-p/` | `(19, 19, 19)` | `119` | `149/30` (`4.967`) | Strictly beats `KS^2` for **every** `n = 4^k >= 4` (even at strict `84` CoB) |

## Provenance & Reproduction

- `a2` run `34513f00-114e-43a0-bd23-a7e0f790c327` (`gpum` RTX 4090, `fmm-gpu-4x4-zt-legs-30m`, commit `9d51258`, `seed=4952`, `flags=524289`, `plateau=15000`, `plus_denom=150`, `walks=4096`, `seconds=1801.212`, `regs=160`).
- Visualis: `fmm-gpu-4x4-zt-legs-r49-30m: pending=0 rejected=0 oldest=0s stale=0`.
- `legs3-c2/`: `CoB_{L,R,P}` subsequently polished from `194` (`56+56+82`) down to **`167` (`45+45+77`, `-27` ops, `0` shifts, `0` uneg across all 6 SLPs)** with pure-Rust `cob-ambient-q --fixed-cob` + Tellegen transposition (`a2` runs `7cc4eed9`, `d3473adf`, `0c8bc849`, `3m` each on `gpum`) + WalkSAT zero-uneg sign propagation, re-verified over exact `Z` (`4,096/4,096` Brent `bad = 0`). This lowers the permanent crossover against `PLinOpt 49_156` from `4^15` to **`n = 4,096` (`4^6`)** (`-694,395` ops) and against `KS^2` from `4^26` to **`4^17`**.
- `legs3-peeled-d24/`: generated via `./target/release/ats cob-exact-zt --scheme runs/20261222-4x4-49-zt-c2/4x4x4_r49_legs3_dup3_d48-48-48_nnz570.scheme.txt --p-mode auto --peel-p --trials 12000 --bp-trials 3000 --threads 8 --seed 42`; `CoB_{L,R,P}` subsequently polished to **`113` (`35+34+44`, `0` shifts, `0` uneg across all 6 SLPs)** with pure-Rust `cob-ambient-q --fixed-cob` + Tellegen transposition (vs. `114 + 7u` native PLinOpt `optimizer`), re-verified over exact `Z` (`4,096/4,096` Brent `bad = 0`).

## Follow-Up 50/50 Multi-Start Plateau (`ecb40dd9`)

- `a2` run `ecb40dd9-89a9-4176-99d1-a446015e5581` (`gpum` RTX 4090, `fmm-gpu-4x4-zt-c2-5050-30m`, 50% `legs3_dup3` + 50% `49_156`, `seed=4953`, `flags=524289`, `slack=2`, `plateau=15000`, `plus_denom=150`, `1803.3s`, `DONE exit=0`, Visualis `pending=0 rejected=0 stale=0`).
- `flips = 197.67B` (`109.65M/s`), `steps = 232.21M/s`, `plus = 1.46B`, `resets = 120,690`, **`dup_hits = 56,780,879` (22.7x higher than `34513f00`)**, `dup_max = 3`, `max_d = 48`, `nnz = 570` (no `dup_max >= 4` / `max_d <= 47` escape at `slack = 2`).
- **Interpretation:** With `slack = 2`, 50% of walks repeatedly collapse back into the same `dup_max = 3` basin (`56.8M` hits). Breaking through `max_d <= 47` (`k = 13` vs. `KS^2`) requires deeper plus-transitions (`--slack 3` or `4`, i.e., `49 -> 52/53 -> flips -> 49`) or lifting duplicate-rich `F_2`/`F_3` states to `Z_T`.

## Follow-Up `slack = 4` Multi-Start Plateau (`b9c31980`)

- `a2` run `b9c31980-4d70-474c-9512-8bd979eb9a23` (`gpum` RTX 4090, `fmm-gpu-4x4-zt-c2-slack4-30m`, 50% `legs3_dup3` + 50% `49_156`, `seed=4954`, `flags=524289`, `slack=4`, `plateau=15000`, `plus_denom=150`, `1800.16s`, `DONE exit=0`, Visualis `pending=0 rejected=0 stale=0`).
- `flips = 198.06B` (`110.05M/s`), `steps = 232.60M/s`, `plus = 1.458B`, `red_best = 1.454B` (`808k/s` — zero collapse vs. `slack = 2`), `resets = 116,310`, `dup_hits = 54,784,267`, `dup_max = 3`, `max_d = 48`, `nnz = 570`.
- **Interpretation:** Both `slack = 2` (`56.8M` hits) and `slack = 4` (`54.8M` hits) plateau cleanly at `dup_max = 3` (`d = (48, 48, 48)`) over `Z_T`. Next pivot for `max_d <= 47` is duplicate maximization over `F_2`/`F_3` followed by lifting to `Z_T`.

## Follow-Up `F_3` Search (`0d16be3b`) & Constrained Support-Preserving Hensel `lift3`

- `a2` run `0d16be3b-7f48-4978-a901-634941a3aa38` (`gpum` RTX 4090, `fmm-gpu-4x4-f3-dup-30m`, `F_3`, `slack = 3`, `flags = 524289`, `50/50` start, `seed = 4960`, `1800.78s`, `DONE exit=0`, Visualis `pending=1 rejected=0 oldest=17s stale=0` at exit).
- **Throughput:** `flips = 585,873,894,075` (**`325.49M/s`**, **`3.0×` faster than `Z_T`**), `steps = 410.07M/s`, `plus = 1,038,099,345`, `reductions = 1,037,948,488`, `red_best = 1,031,183,475`, `resets = 598,122`, `dup_hits = 36,243,333`, `regs = 123`, `blocks_per_sm = 4`.
- **Outcome:** `0` rank-48 drops; `dup_max = 3` (`d = (48, 48, 48)`, `nnz = 564`, `legs = 3`) found at `t = 2.011s` in [`4x4x4_r49_legs3_dup3_d48-48-48_nnz564.scheme.txt`](4x4x4_r49_legs3_dup3_d48-48-48_nnz564.scheme.txt) (`dups`: `L=(28,36,-1)`, `R=(12,34,-1)`, `P=(37,48,-1)`).
- **Constrained support-preserving Hensel `lift3` + rational reconstruction (`mod 3^9 = 19,683`):**
  - Initial `Z` residual: only `12` nonzeros (`±3`, `0` mod `3`).
  - Support + duplicate-constrained Jacobian: `rank = 451 / 561` (`nullity = 110`, `inconsistent = 0`); full-support duplicate-constrained: `rank = 2151 / 2304` (`nullity = 153`, `inconsistent = 0`).
  - Multi-step lift stabilized at `dx_nz = 42` for steps `2..8`! Rational reconstruction `mod 3^9` succeeded with **`0` failures**, yielding an **exact `4,096`-entry `Q` Brent match (`bad = 0`)** over **`Z[1/2]`** (`2,310` integers in `{-2,-1,0,1,2}` + `42` half-integers `±1/2` across `17` rows, `0` half-integers on `P`), preserving **all 3 duplicate pairs** (`d = (48, 48, 48)`, `12/12/15` exact `±1` triangles on `L/R/P`).
  - Retained as a verified methodological milestone; `legs3-c2/` (`Z_T`, pure `{-1, 0, +1}`, `0` shifts, `0` uneg) remains strictly cleaner for `C = 2/1`.
- **Interpretation:** Even over `F_3` (where `±1 ± 1 = ±2` overflow is gone) at `585.9B` flips, undirected blind flips stall at `dup_max = 3`. Breaking `max_d <= 47` or finding a new `4x4:48` orbit over `F_3` requires either duplicate-preserving move bias or an unconstrained `49 -> 48` search over `F_3` without `kDupBest`.

- **AlphaTensor `4x4:49` baseline check (Dec 2026):** Scanning all `14,236` non-equivalent AlphaTensor `4x4:49` integer decompositions (`jeffchen006/tensor-rank-4x4`, `schemes/known/batches/alphatensor-Z-r49-nonequiv.jsonl.gz`, sourced from `google-deepmind/alphatensor@1949163da3be`, `14,187` ternary): `14,207` have `0` duplicate-bearing legs, `29` have `1` leg (`C = 4/1`, max `dup_sum = 3` with entry `-2`), **`0` have `2` legs (`C = 3/1`), and `0` have `3` legs (`C = 2/1`)**. Thus `legs3-c2/` reaches `C = 2/1` outside both `Strassen^2` and the entire published `14,236`-class AlphaTensor `Z` catalogue.

## Follow-Up `kDupProtect` (`flags = 2621441`) & Deep `legs3-c2` CoB Polish

- **GPU `kDupProtect` (`a2` run `a42c2c53`, `gpum` RTX 4090, `r49-zt-dup-protect-20m`, `gpu0`, `1200.8s`, `DONE exit=0`):**
  - Started from `legs3_dup3` with `kSettle | kDupBest | kDupProtect` (`flags = 2621441`, `slack = 2`, `plus-denom = 50`, `plateau = 15000`, `walks = 4096`, `seed = 5049`).
  - Throughput: `flips = 296,180,940,432` (**`246.69M/s`**), `steps = 335.69M/s`, `plus = 2,118,701,054`, `red_best = 2,109,601,813`, **`dup_hits = 146,724,758` (`6.95%` of `red_best`)**, `resets = 212,529`, `regs = 159`, `blocks_per_sm = 3`.
  - Outcome: clean negative result — `dup_max = 3`, `max_d = 48`, `nnz = 570`. Together with `ecb40dd9`, `b9c31980`, and `0d16be3b`, all four runs confirm `dup_max = 3` (`d = (48, 48, 48)`, `C = 2/1`) is a deep local basin over `Z_T` and `F_3`.
- **Deep `legs3-c2` CoB Polish (`cob-ambient-q --fixed-cob`, `10m` per leg, `54.77M` total evals):**
  - `L` (`c9c13909`, `gpum` 16T, `16.52M` evals, `H4=0`), `R` (`0f04d187`, `tensor` 16T, `18.85M` evals, `H4=0`), `P^T` (`55e698e3`, `gpum` 16T, `19.39M` evals, `H4=0`): all three legs stayed at `45` (`CoB = 167 = 45+45+77`, `ONE_SHOT_N4 = 168`).
