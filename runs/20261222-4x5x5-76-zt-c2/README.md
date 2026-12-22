# Exact `C_cube = 2/1` (`2.000000`), `C_cube = 7/2`, and `C_cube = 2422/587` DRB Realizations of `⟨4,5,5:76⟩` over Arbitrary Non-Commutative Rings `Z`

## Result Summary

From the pure ternary `Z_T = {-1, 0, 1}` rank-76 scheme **`4x5x5_m76_ZT.json`** (`github.com/dronperminov/FastMatrixMultiplication`, `schemes/known/alpha_tensor/4x5x5_m76_ZT.json`, cyclic `ω_0 = 3·log(76)/log(100) ≈ 2.821127`), we extracted and independently exact-`Z`-verified **three** rectangular decomposed recursive bilinear (DRB) regimes over **arbitrary non-commutative rings `Z`** (no fractions, no `1/2`, zero scalings/shifts):

- **Universal Beniamini–Schwartz lower bound `C_cube = 2/1 = 2.000000`** (`at455-c2/`): `d = (76, 76, 58)` (`d_cube = 335,008 < 438,976 = 76^3`, `d_c/R_c = 0.7632`), `q_fwd = (0, 0, 0)`. Under 3-level cyclic symmetrization `T₁ ⊗ T₂ ⊗ T₃`, **permanently beats** `dronperminov`'s best reduced `4x5x5:76` baseline (`cr256`, `256` ops, `C_cube ≈ 5.466935`) **from `k = 1` (`n = 100`, `-2.36%`; `-16.50%` at `k = 2`; `-42.56%` at `k = 5`; `-63.42%` asymptotically)** and classical `2n^3 - n^2` from `k = 2`.
- **Hybrid `C_cube = 7/2 = 3.500000`** (`at455-hybrid-w/`): peeling `W` (`58 → 40`, `18` exact `±1` triangles) while keeping `U, V` unpeeled (`76, 76`), `d_cube = 231,040` (`d_c/R_c = 0.5263`). Permanently beats `cr256` from **`k = 1` (`n = 100`, `-7.27%`; `-20.58%` at `k = 2`; `-35.98%` asymptotically)**.
- **Full-peel `C_cube = 2422/587 ≈ 4.126065`** (`at455-peeled/`): peeling all three modes along exact `±1` triangles (`d = (38, 54, 40)`, `d_cube = 82,080`, `d_c/R_c = 0.1870`), `q_fwd = (38, 22, 18)`. Permanently beats `cr256` from **`k = 1` (`n = 100`, `-5.81%`; `-20.69%` at `k = 2`; `-24.53%` asymptotically)**.

## Verified Bundles (`10,000 / 10,000` Exact `Z` Cyclic Brent + All 27 SLPs AST-Verified + Tellegen Exact)

Using the exact 3-level cyclic cube recursion `T_cube = T₁ ⊗ T₂ ⊗ T₃` (`N = 4·5·5 = 100`, `R_c = 76³ = 438,976`, `d_c = d_L·d_R·d_P`):

| Bundle | `d = (d_L, d_R, d_P)` | `d_c / R_c` | `q_fwd` | Exact `C_cube` | `CoB (L+R+P)` | `CoB uneg` | `perm vs cr256` | `k = 1` vs `cr256` | `k = 2` vs `cr256` | `asym vs cr256` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`at455-c2/`** | **`(76, 76, 58)`** | `0.7632` | `(0, 0, 0)` | **`2/1` (`2.000000`)** | `230` (`78+87+65`) | `(0, 0, 0)` | **`k = 1`** (`n=100`) | **`-2.36%`** | **`-16.50%`** | **`-63.42%`** |
| **`at455-hybrid-w/`** | **`(76, 76, 40)`** | `0.5263` | `(0, 0, 18)` | **`7/2` (`3.500000`)** | `221` (`78+87+56`) | `(0, 0, 0)` | **`k = 1`** (`n=100`) | **`-7.27%`** | **`-20.58%`** | **`-35.98%`** |
| **`at455-peeled/`** | **`(38, 54, 40)`** | `0.1870` | `(38, 22, 18)` | **`2422/587` (`4.126065`)** | `187` (`54+77+56`) | `(0, 0, 0)` | **`k = 1`** (`n=100`) | **`-5.81%`** | **`-20.69%`** | **`-24.53%`** |

### `CoB` Polish Provenance (`a2` + Visualis `cob-polish-20-25-all`, `0` Shifts, `0` `uneg`, Exact Row Equality)

| Job | Run ID | Matrix | Greedy Baseline | Polished (`cob-ambient-q --fixed-cob`) |
| :--- | :--- | :---: | :---: | :---: |
| `at455-c2-l` | `14206c2d` | `76×20` | `89` (`4` uneg) | **`78`** (`0` uneg) |
| `at455-c2-r` | `75863faa` | `76×25` | `100` (`9` uneg) | **`87`** (`0` uneg) |
| `at455-c2-p` | `9b0c8dbf` | `58×20` | `78` (`6` uneg) | **`65`** (`0` uneg) |
| `at455-peeled-l` | `8057b49d` | `38×20` | `59` (`0` uneg) | **`54`** (`0` uneg) |
| `at455-peeled-r` | `1c205e64` | `54×25` | `85` (`4` uneg) | **`77`** (`0` uneg) |
| `at455-peeled-p` | `918799f7` | `40×20` | `62` (`3` uneg) | **`56`** (`0` uneg) |

*Baseline reference:* `4x5x5_m76_cr256_cn673_ZT_reduced.json` verified cyclic `bad_cyc = 0 / 10,000`, `q = (64, 72, 120)` (`sum = 256`), `q_fwd = (64, 72, 64)`, `used_w = 76/76`, `C_cube ≈ 5.466935`. All 27 `.slp` files have `0` shifts and exact `ALT_X · CoB_X = X` and `ALT_XT = ALT_X^T` over `Z`.

*Literature note:* `⟨4,5,5:73⟩` is **not** present in `dronperminov/FastMatrixMultiplication` as of Dec 20, 2026; `4x5x5_m76_ZT.json` is the current verified `Z_T` rank SOTA for `4×5×5`.
