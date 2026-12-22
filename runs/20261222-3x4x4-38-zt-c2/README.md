# Exact `C_cube = 2/1` (`2.000000`), `C_cube = 38947/10286`, and `C_cube = 21509/4678` DRB Realizations of `⟨3,4,4:38⟩` over Arbitrary Non-Commutative Rings `Z`

## Result Summary

From the pure ternary `Z_T = {-1, 0, 1}` rank-38 scheme **`3x4x4_tensor.mpl`** (`github.com/dronperminov/FastMatrixMultiplication`, `schemes/known/tensor/3x4x4_tensor.mpl`, cyclic `ω_0 = 3·log(38)/log(48) ≈ 2.819568`), we extracted, polished (`CoB` via `ats cob-ambient-q --fixed-cob` on `tensor` and `gpum`, `0` shifts, `0` `CoB` unary negations), and independently exact-`Z`-verified **three** rectangular decomposed recursive bilinear (DRB) regimes over **arbitrary non-commutative rings `Z`** (no fractions, no `1/2`, zero scalings/shifts):

- **Universal Beniamini–Schwartz lower bound `C_cube = 2/1 = 2.000000`** (`m344-c2/`): `d = (35, 38, 35)` (`d_cube = 46,550 < 54,872 = 38^3`, `d_c/R_c = 0.8483`), `q_fwd = (0, 0, 0)`. Under 3-level cyclic symmetrization `T₁ ⊗ T₂ ⊗ T₃`, **permanently beats** `dronperminov`'s best reduced `3x4x4:38` baseline (`cr123`, `123` ops, `C_cube ≈ 5.462030`) **from `k = 1` (`n = 48`, `-0.75%`; `-9.87%` at `k = 2`; `-63.38%` asymptotically)** and classical `2n^3 - n^2` from `k = 2` (`n = 2,304`).
- **Hybrid `C_cube = 38947/10286 ≈ 3.786409`** (`m344-hybrid-v/`): keeping `L, P` unpeeled at their duplicate-reduced counts (`35, 35`) and peeling `V` (`38 → 28`, `10` exact `±1` triangles), `d_cube = 34,300` (`d_c/R_c = 0.6251`). Permanently beats `cr123` from **`k = 1` (`-3.84%`; `-13.51%` at `k = 2`; `-30.68%` asymptotically)**.
- **Full-peel `C_cube = 21509/4678 ≈ 4.597905`** (`m344-peeled/`): peeling all three modes along exact `±1` triangles (`d = (17, 28, 17)`, `d_cube = 8,092`, `d_c/R_c = 0.1475`), `q_fwd = (18, 10, 18)`. Permanently beats `cr123` from **`k = 1` (`-2.21%`; `-13.35%` at `k = 2`; `-15.82%` asymptotically)**.

## 3-Level Cyclic Cube DRB Formula

A single cyclic scheme `T₁ = (U, V, W)` of shape `(n₁, n₂, n₃)` and rank `R` satisfies `∑_r U[r,(i,j)] V[r,(j',k)] W[r,(k',i')] = δ_{i,i'} δ_{j,j'} δ_{k,k'}` over `Z` (`bad_cyc = 0 / 2,304`). Forming the 3-level cyclic Kronecker cube `T_cube = T₁ ⊗ T₂ ⊗ T₃` (with `T₂ = (V, W, U)`, `T₃ = (W, U, V)`) yields a square **`⟨N, N, N : R³⟩`** algorithm (`N = n₁·n₂·n₃ = 48`, `R_c = 38³ = 54,872`, `d_c = d_L·d_R·d_P`) where:
- Mode `A`: `U_alt ⊗ V_alt ⊗ W_alt` (all forward; `Q_A = min_π [q_{π0} d_{π1} d_{π2} + q_{π1} R d_{π2} + q_{π2} R²]`),
- Mode `B`: `V_alt ⊗ W_alt ⊗ U_alt` (`Q_B = Q_A`),
- Mode `C`: `W_alt^T ⊗ U_alt^T ⊗ V_alt^T` (`q^T_i = q_i + (R - d_i)`, `Q_C = min_σ [q^T_{σ0} R² + q^T_{σ1} R d_{σ0} + q^T_{σ2} d_{σ0} d_{σ1}]`),
- Total ops at depth `k` (`n = N^k`):
  $$F(k) = R_c^k + \frac{2 Q_A + Q_C}{R_c - d_c}(R_c^k - d_c^k) + \frac{2 c_A + c_C}{d_c - N^2}(d_c^k - N^{2k}),$$
  so **$C_{\text{cube}} = 1 + \frac{2 Q_A + Q_C}{R_c - d_c}$** whenever $d_c < R_c$ (even one duplicate on a single mode yields exact $C_{\text{cube}} = 2/1$ because the `CoB` term is $O(d_c^k) = o(R_c^k)$!).

## Verified Bundles (`2,304 / 2,304` Exact `Z` Cyclic Brent + All 27 SLPs AST-Verified + Tellegen Exact)

| Bundle | `d = (d_L, d_R, d_P)` | `d_c / R_c` | `q_fwd` | Exact `C_cube` | `CoB (L+R+P)` | `CoB uneg` | `perm vs cr123` | `k = 1` vs `cr123` | `k = 2` vs `cr123` | `asym vs cr123` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`m344-c2/`** | **`(35, 38, 35)`** | `0.8483` | `(0, 0, 0)` | **`2/1` (`2.000000`)** | `102` (`30+41+31`) | `(0, 0, 0)` | **`k = 1`** (`n=48`) | **`-0.75%`** | **`-9.87%`** | **`-63.38%`** |
| **`m344-hybrid-v/`** | **`(35, 28, 35)`** | `0.6251` | `(0, 10, 0)` | **`38947/10286` (`3.786409`)** | `95` (`30+34+31`) | `(0, 0, 0)` | **`k = 1`** (`n=48`) | **`-3.84%`** | **`-13.51%`** | **`-30.68%`** |
| **`m344-peeled/`** | **`(17, 28, 17)`** | `0.1475` | `(18, 10, 18)` | **`21509/4678` (`4.597905`)** | `70` (`16+34+20`) | `(0, 0, 0)` | **`k = 1`** (`n=48`) | **`-2.21%`** | **`-13.35%`** | **`-15.82%`** |

### `CoB` Polish Provenance (`a2` + Visualis, `0` Shifts, `0` `uneg`, Exact Row Equality)

| Job | Session | Run ID | Matrix | Greedy Baseline | Polished (`cob-ambient-q --fixed-cob`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `m344-c2-l` | `b-cob-polish-gpum` | `7b582504` | `35×12` | `33` (`5` uneg) | **`30`** (`0` uneg) |
| `m344-c2-p` | `b-cob-polish-gpum` | `2289ca6c` | `35×12` | `33` (`2` uneg) | **`31`** (`0` uneg) |
| `m344-c2-r` | `b-cob-polish-tensor` | `f252f4d9` | `38×16` | `44` (`5` uneg) | **`41`** (`0` uneg) |
| `m344-peeled-r` | `b-cob-polish-tensor` | `3d039ed9` | `28×16` | `35` (`3` uneg) | **`34`** (`0` uneg) |
| `m344-peeled-l` | `b-cob-polish-tensor` | `942b74dd` | `17×12` | `17` (`0` uneg) | **`16`** (`0` uneg) |
| `m344-peeled-p` | `b-cob-polish-tensor` | `30fcad08` | `17×12` | `20` (`0` uneg) | `20` (`0` uneg, tie kept) |

*Baseline reference:* `3x4x4_m38_cr123_cn306_ZT_reduced.json` verified cyclic `bad_cyc = 0 / 2,304`, `q = (28, 36, 59)` (`sum = 123`), `q_fwd = (28, 36, 33)`, `used_w = 38/38`, `C_cube ≈ 5.462030`. All promoted `.slp` files have `0` shifts and exact `ALT_X · CoB_X = X` and `ALT_XT = ALT_X^T` over `Z`.
