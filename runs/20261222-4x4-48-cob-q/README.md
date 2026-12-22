# `4x4:48` `Z[1/2]` Alternative-Basis Search (`cob-q` on `48_201.L`)

## Structural Finding

Exact rational analysis of PLinOpt's `4x4x4_48_201` AlphaEvolve-orbit matrices shows a sharp asymmetry between input and output legs:
- **`P^T`** has `16` shift-free `±1` triangles, allowing zero-slack peeling down to `d_P = 32` (`q_P = 32`, `C_P = 2.000`, already achieved in `arXiv:2609.12027`).
- **`L` and `R`** have **`0` exact triangles over all of `Q`** (`total_Q_triangles = 0`), so no diagonal power-of-two scaling `D_L D_R D_P = I_48` can create triangles on `L` or `R`. Zero-slack triangle peeling cannot reduce `C_L` or `C_R` on this orbit point.
- Both `L` and `R` contain **`152` shared pair-sum vectors `H`** (`mult >= 2`, including `16` `H4` vectors with `mult = 4` covering all `48/48` rows). PLinOpt's `48_203-24CoB_L` (`q_L = 32`, `C_L = 4/3 ≈ 1.3333`) mixes `22` `L`-rows with `2` `H`-vectors.

## Completed `cob-q` Runs (`30m` each, signed Greedy-Intersections, no Boyar–Peralta)

Both runs exited `0` cleanly and produced independently verified exact `Q`/`Z[1/2]` factorizations (`ALT * CoB == 48_201_L` exactly; `.slp` evaluates to `ALT` up to absorbed row signs, with `0` shifts and `0` unary negations):

| Bundle Dir | `a2` Run ID | Host / Threads | `d` | `q_L (adds+shifts)` | `canon` | Exact `C_L` | `SLP` Row Signs | `evals` (log) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d24-gpum/`** | `006f1da4` | `gpum` / `28T` | `24` | **`34`** (`34 + 0`) | `24` | **`34/24` (`1.416667`)** | `39` exact, `9` negated | `10,511,361` at winner (`t=1127.1s`) |
| **`d32-tensor/`** | `dc5cdb10` | `tensor` / `16T` | `32` | **`25`** (`25 + 0`) | `30` | **`25/16` (`1.562500`)** | `44` exact, `4` negated | `19,811,043` (`11,006/s`, winner at `t=1112.1s`) |

## Reference Comparison & Limitation

- Against `arXiv:2609.12027` (`d_L = 24`, `q_L = 32`, `C_L = 4/3 = 1.3333`), pure signed Greedy-Intersections (`cob-q` without signed Boyar–Peralta) sits just **`2` additions above** at `d = 24` (`34` vs `32`).
- *Cosmetic bug note:* Run `006f1da4` printed `eval=3757` on its final summary line due to a `local_eval & 0xff` batch-increment skip on `continue` paths (fixed in `9d51258`).
- *Telemetry note:* The `d=24`/`d=32` runs predated Visualis integration into `cob-q`; both `d=16` runs below used full Visualis 30s telemetry (`pending=0 rejected=0 stale=0`).

## Completed Square `d = 16` Signed Boyar–Peralta Runs (`30m` each, Visualis 30s)

After adding `solve_once_signed_bp` (`--bp-mode`) and Visualis 30s telemetry (`9d51258`), both square `d = 16` runs matched `arXiv:2609.12027`'s square alternative-basis record (`44 + 44 + 85 = 173`, `C = 205/32 = 6.406250`) with **strictly `0` residual shifts/scalings** (vs. `171 + 2` shifts in `arXiv:2609.12027`) and **`0` unary negations** in `ALT`:

| Bundle Dir | `a2` Run ID | Host / Threads | Matrix (`d=16`) | `q (adds+shifts)` | `uneg` | `canon` | Exact `C_leg` | `evals` (`rate`) | Visualis |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`d16-gpum-l/`** | `160f7880` | `gpum` / `28T` | `48_201.L` | **`44`** (`44 + 0`) | `0` | `13` | `44/32` (`1.375000`) | `505,147,445` (`280.6k/s`, hit at `3.2s`) | `pending=0 rejected=0 stale=0` |
| **`d16-tensor-r/`** | `2c0083c6` | `tensor` / `16T` | `48_201.R` | **`44`** (`44 + 0`) | `0` | `14` | `44/32` (`1.375000`) | `507,449,645` (`563.8k/s`, hit at `1.1s`) | `pending=0 rejected=0 stale=0` |
| **`d16-tensor-pt/`** | `8370858d` | `tensor` / `16T` | `48_201.P^T` | **`53`** (`53 + 0`, `q_P=85`) | `0` | `15` | `53/32` (`1.656250`) | `1,466,928,651` (`814.9k/s`, hit at `445.7s`) | `pending=0 rejected=0 stale=0` |

All three legs of `48_201` at square `d = 16` (`44 + 44 + 85 = 173`, `C = 205/32 = 6.406250`) are now **directly and independently verified over exact `Q`** (`4,096/4,096` Brent `bad = 0`, **`0` residual shifts in `ALT`, `0` unary negations across all 6 `.slp` files**):
- **Promoted `CoB` SLPs (`cob-ambient-q --fixed-cob` + zero-uneg WalkSAT sign propagation):** **`32 (28+4) + 34 (30+4) + 35 (35+0) = 101`** (**`-8` vs. `arXiv:2609.12027`'s `109`**, **`-18` vs. native PLinOpt `optimizer`'s `119`**, **`-33` vs. initial `slp-opt-q`'s `134`**!).
  - `CoB_L`: `d16-gpum-l/48L-d16CoB.slp` (`30` adds + `2` exact `/2` shifts + `0` uneg = `32`).
  - `CoB_R`: `d16-tensor-r/48R-d16CoB.slp` (`32` adds + `2` exact `/2` shifts + `0` uneg = `34`).
  - `CoB_P`: `d16-tensor-pt/48P-d16CoB.slp` (`35` adds + `0` shifts + `0` uneg = `35`, Tellegen transpose of `48PT-d16CoB`).
  - `ONE_SHOT_N4 = 274` linear ops vs. `282` in `arXiv:2609.12027` (**strictly dominates `arXiv:2609.12027` by `-8 * k * 16^(k-1)` linear ops for every `n = 4^k >= 4`**: `-8` at `n = 4`, `-256` at `n = 16`, `-6,144` at `n = 64`, `-131,072` at `n = 256`, `-2,621,440` at `n = 1,024`, `-50,331,648` at `n = 4,096`).

## Follow-Up `d = 24` Signed-BP Run (`9c98798f`) & Critical Seed-Mismatch Finding

- **`9c98798f`** (`gpum` `28T`, `30m`, `DONE exit=0`, `250,505,583` evals at `139.2k/s`, Visualis `pending=0 rejected=0 stale=0`): reached **`q_L = 35 (adds=35, shifts=0, canon=23)`** at `t = 79.3s` (1 synthetic vector; `006f1da4` had `q_L = 34` with `canon = 24`).
- **Root cause found:** `4x4x4_48_203-24ALT_L * 48_203-24CoB_L != 48_201_L` (all 48 rows differ — `48_203` is a different orbit representative / row scaling than `48_201`!). Consequently `--cob-init 48_203-24CoB_L.sms` was skipped silently on both `006f1da4` and `9c98798f`, so both searched from scratch. Fixed in `151aa6b` (hard `--cob-init` verification + `sign_norm` fix in `factor_alt_fast_int`).

## Follow-Up `cob-ambient-q` Square `d = 16` Runs on `48_203.{L,R}` (`30m` each, Visualis 30s)

After introducing pure-Rust ambient-16D BP (`cob-ambient-q`, `57ddc62`, eliminating `ker(CoB^T)` freezing), both `30m` runs hit `44/32` (`canon = 16`, `0` shifts) in `<0.04s` and saw zero improvement across **`32.02M` evaluations**, cleanly closing square `d = 16` on `48_203.{L,R}`:

| `a2` Run ID | Host / Threads | Matrix (`d=16`) | `q (adds+shifts)` | `canon` | Exact `C_leg` | `evals` (`rate`) | Visualis |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`f1e796df`** | `gpum` / `28T` | `48_203.L` | **`44`** (`44 + 0`) | `16` | `44/32` (`1.375000`) | `13,065,081` (`7,258/s`, hit at `0.02s`) | `pending=0 rejected=0 stale=0` |
| **`7a9b33aa`** | `tensor` / `16T` | `48_203.R` | **`44`** (`44 + 0`) | `16` | `44/32` (`1.375000`) | `18,953,981` (`10,530/s`, hit at `0.03s`) | `pending=0 rejected=0 stale=0` |

- Note on earlier stopped `cob-q` runs (`107d91d2` `48_203.L d=24` `33/24`, `a6e78829` `48_203.L d=23` `34/25`): both stopped cleanly (`exit_code=75`) when superseded by `cob-ambient-q`, which achieved `d=18, q=40/30` (persisted in `runs/20261222-4x4-48-d18-18-32/`).
- Square `d = 16` on `48_201` (`44 + 44 + 85 = 173`, `0` shifts, `0` uneg) remains our best square-basis witness (`C = 205/32 = 6.406250`).

## Standard-Basis `48_201` Runs (`--fixed-cob`, `1b18b79`, `30m` each, Visualis 30s)

Verified baseline: PLinOpt's `4x4x4_48_201` already achieves `55 (53+2) + 57 (55+2) + 89 (89+0) = 201` (`0` uneg, exact Brent match, beating `rp440`'s `202`). Its two fractional cosets per input leg are weight-2 pairs (`L`: `(3,7),(9,13)`; `R`: `(1,3),(8,10)`), costing `4` ops total (`2` adds + `2` `/2`-shifts). A 20-vec sign sweep `(±, ±)` on `desktop` (`I_16 + {u1, u2, u1/2, u2/2}`) scored `q = 54 (+4 = 58)` across all 4 signs on `R` and `q = 52 (+4 = 56)` on `L`, strictly worse than/tied with `d = 18` (`q = 53` on `R`).

Using `--fixed-cob` and `0x400`-batched atomic eval counting (`16T` physical cores on `gpum` doubled throughput vs. `28T` SMT: **`14,981/s` vs. `7,258/s`**):

| `a2` Run ID | Host / Threads | Matrix / Fixed Basis | Best `q` (`total`) | `evals` (`rate`) | Visualis |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`efe4c5df`** | `gpum` / `16T` | `48_201.R` (`I_16+{y11,y12}`, `d=18`) | **`53`** (`+4 = 57`, ties PLinOpt) | `26,965,425` (`14,981/s`, hit `2.1s`) | `pending=0 rejected=0 stale=0` |
| **`3f09db1d`** | `tensor` / `16T` | `48_201.P^T` (`I_16`, `d=16`, `0` shifts) | **`58`** (ties `rp440`, `1` above PLinOpt `57`) | `12,885,695` (`7,159/s`, hit `27.6s`) | `pending=0 rejected=0 stale=0` |

## `4x4:48` `F_3` Orbit-Escape Attempt (`c15a2174`, RTX 4090, `30m`, Visualis 30s)

- **Seeds:** `48_201 mod 3` (`nnz = 696`, `d = (48, 48, 48)`) and `48_203 mod 3` (`nnz = 760`, `d = (48, 48, 48)`), both verified rank `48` over `F_3` (`2^-1 ≡ 2 mod 3`, exact unordered `F_3` de Groote invariant multiset `sorted([(48,0,((4,16),(3,16),(2,120),(1,1904))), (48,0,((4,16),(3,16),(2,120),(1,1904))), (48,48,((3,16),(2,12),(1,2184)))])`).
- **Tuning:** rigid rank-48 starts yielded `96.4%` misses at `plus_denom = 150` (`6.16M flips/s`); tuning `--plus-denom 2 --slack 4` lifted throughput **`35.2x`** (`216.7M/s` in probe, **`230.18M/s`** sustained).
- **Result (`DONE exit=0`, `1800.28s`, Visualis `pending=0 rejected=0 stale=0`):**
  - `flips = 414,257,936,200` (`230.18M/s`, `308.85M steps/s`), `plus = 70.78B`, `reductions = 70.78B`, `red_best = 66.15B` (~`6.26` flips/return), `resets = 10` (because `since` resets on return to rank `48`), `dup_hits = 0`, `dup_max = 0`, `0` rank-47 drops.
  - Final `4x4x4_r48_7b5e15b892955b04_best.scheme.txt` (`nnz = 696`) has the **exact same unordered `F_3` orbit invariant multiset** as `48_201_f3_start`.
- **Diagnostic takeaway:** `kDupBest` on rigid rank-48 `F_3` does not log non-duplicate new orbits with `nnz > 696`, and `plus_denom = 2` keeps walks in shallow `~6`-flip round-trips (`resets = 10`). Escaping AlphaEvolve requires logging/saving any rank-48 state whose unordered `(d, tri_hits, H_hist)` differs from AlphaEvolve (regardless of `nnz`) plus deeper plateau/reset dynamics.

## Standard-Basis `48_201` Structural Closure

- Exact comparison: `48_201.L` (`nnz=232, canon=6, non_canon=42, PLinOpt=55`, slack `+13`) vs. `48_201.R` (`nnz=216, canon=4, non_canon=44, PLinOpt=57`, slack `+13`) vs. `48_201.P^T` (`nnz=248, canon=10, non_canon=38, PLinOpt=57`, slack `+19`).
- All three legs have `4x4` matrix-rank histogram `[(1, 32), (2, 16)]`. The `57 vs 55` gap between `R` and `L` is strictly the `2`-row canonical asymmetry (`+13` slack on both legs).
- Exact scan over all single elementary `GL_4(Z)^3` shears with `max_num <= 1` and Brent verification found **`0` improving shears** (`48_201` = `201`, beating `rp440`'s `202`, is cleanly closed).

## `4x4:48` `F_3` Deep `kDelayedReduce` Run (`f7f0f2f3`, RTX 4090, `30m`, Visualis 30s)

After adding `kDelayedReduce = 1048576` (`flags = 1572865`, burst-3 `48 -> 51`, 40-flip reduction cooldown, overwrite-on-`dup=0` refresh) and host-side exact unordered `F_3` `(d, tri_hits)` scanning (`c48ad25`):

- **Preflight sweep (`4s` each):** `(slack=3, pd=2)` `632.6M/s` (`12.87M` returns/s, `49.1` flips/return); `(slack=3, pd=15)` `323.4M/s`; `(slack=4, pd=15)` `330.1M/s`; `(slack=4, pd=2)` `633.8M/s` (`regs = 124`, `4` blocks/SM).
- **Result (`DONE exit=0`, `1800.211s`, `kernel_s = 1721.376s`, `2,899` launches, Visualis `pending=0 rejected=0 stale=0`):**
  - `flips = 1,128,882,382,917` (**`655.80M/s`**, **`2.85x` faster than `c15a2174`**), `steps_per_s = 689.81M/s`, `plus = 74.79B`, `reductions = 74.79B`, **`red_best = 22.77B`** (`49.57` flips/return), **`resets = 386`** (vs. `10` in `c15a2174`).
  - `dup_hits = 0`, `dup_max = 0`, `0` rank-47 drops, `0` `NEW_ORBIT` hits across `2,899 x 256 = 742,144` independent exact `(d, tri_hits)` host checks; final best retains `7b5e15b892955b04` (`48_201_f3_start`, `nnz = 696`).
- **Caveat:** `dup_sum >= 1` and rank `47` lock permanently on GPU (zero overwrite loss across all `22.77B` returns); `dup_sum == 0` `NEW_ORBIT` checks sampled `256/4096` walks per launch (`742,144` checks total). Escaping AlphaEvolve at `burst = 3` (touching `6` terms) likely hits the larger orbit distance noted in `arXiv:2609.13596` (`12` terms over `C`).
