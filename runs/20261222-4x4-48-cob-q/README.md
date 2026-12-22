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
- *Cosmetic bug note:* Run `006f1da4` printed `eval=3757` on its final summary line due to a `local_eval & 0xff` batch-increment skip on `continue` paths (fixed in `crates/ats/src/slp_q.rs`).
- *Telemetry note:* These two runs predated Visualis integration into `cob-q`; Visualis 30s telemetry should be added to `cob-q` (and `cob-iso-f2`) before launching the next sustained CPU batch.
