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

All three legs of `48_201` at square `d = 16` (`44 + 44 + 85 = 173`, `C = 205/32 = 6.406250`) are now **directly and independently verified over exact `Q`** (`ALT * CoB == M` exact; `.slp` evaluates to `ALT` up to absorbed row signs, **`0` residual shifts, `0` unary negations**).
- Unoptimized-for-CoB `CoB` SLP check (`slp-opt-q`, `4000` trials): `49 (L: 39+9+1) + 44 (R: 38+6+0) + 41 (P: 37+0+4) = 134` strict (vs. `109` in `arXiv:2609.12027`, which uses `171 + 2` residual shifts).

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
