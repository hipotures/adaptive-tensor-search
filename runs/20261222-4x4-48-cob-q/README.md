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
| **`d16-tensor-pt/`** | `8370858d` | `tensor` / `16T` | `48_201.P^T` | **`53`** (`53 + 0`, `q_P=85`) | `0` | `15` | `53/32` (`1.656250`) | `1,466,928,651` (`814.9k/s`, hit at `445.7s`) | `pending=0 rejected=0 stale=0` |

Both factorizations were independently verified over exact `Q` (`ALT * CoB == M` exact; `.slp` evaluates to `ALT` up to absorbed row signs, `0` shifts, `0` unary negations). *Note:* `48_201.R` was not run separately in this pair (it is structurally symmetric to `L` in the AlphaEvolve orbit; verify `48_201.R` directly before claiming a full 3-leg `48_201` zero-shift triple).
