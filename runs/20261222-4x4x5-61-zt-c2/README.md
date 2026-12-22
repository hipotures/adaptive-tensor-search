# Exact `C_cube = 2/1` (`2.000000`), `C_cube = 302762/64981`, and `C_cube = 849854/173521` DRB Realizations of `⟨4,4,5:61⟩` over Arbitrary Non-Commutative Rings `Z`

## Result Summary

From the pure ternary `Z_T = {-1, 0, 1}` rank-61 scheme **`4x4x5_m61_mod0.json`** (`github.com/dronperminov/FastMatrixMultiplication`, `schemes/known/alpha_evolve/4x4x5_m61_mod0.json`, cyclic `ω_0 = 3·log(61)/log(80) ≈ 2.814718`), we extracted, polished (`CoB_L` via `ats cob-ambient-q --fixed-cob` on `gpum`, `0` shifts), and independently exact-`Z`-verified **three** rectangular decomposed recursive bilinear (DRB) regimes over **arbitrary non-commutative rings `Z`** (no fractions, no `1/2`, zero scalings/shifts):

- **Universal Beniamini–Schwartz lower bound `C_cube = 2/1 = 2.000000`** (`ae445-c2/`): `d = (61, 60, 60)` (`d_cube = 219,600 < 226,981 = 61^3`, `d_c/R_c = 0.9675`), `q_fwd = (0, 0, 0)`. Under 3-level cyclic symmetrization `T₁ ⊗ T₂ ⊗ T₃`, **permanently beats** `dronperminov`'s best reduced `4x4x5:61` baseline (`cr214`, `214` ops, `C_cube ≈ 5.926422`) **from `k = 2` (`n = 6,400`, `-1.11%`; `-7.26%` at `k = 5`; `-66.25%` asymptotically)** and classical `2n^3 - n^2` from `k = 2`.
- **Hybrid `C_cube = 302762/64981 ≈ 4.659239`** (`ae445-hybrid-u/`): peeling `U` (`61 → 45`, `16` exact `±1` triangles) while keeping duplicate-reduced `V, W` (`60, 60`), `d_cube = 162,000` (`d_c/R_c = 0.7137`). Permanently beats `cr214` from **`k = 2` (`-4.93%`; `-21.38%` asymptotically)**.
- **Full-peel `C_cube = 849854/173521 ≈ 4.897701`** (`ae445-peeled/`): peeling all three modes along exact `±1` triangles (`d = (45, 33, 36)`, `d_cube = 53,460`, `d_c/R_c = 0.2355`), `q_fwd = (16, 27, 24)`. Permanently beats `cr214` from **`k = 1` (`n = 80`, `-6.05%`; `-14.46%` at `k = 2`; `-17.36%` asymptotically)**.

## Verified Bundles (`6,400 / 6,400` Exact `Z` Cyclic Brent + All 27 SLPs AST-Verified + Tellegen Exact)

Using the exact 3-level cyclic cube recursion `T_cube = T₁ ⊗ T₂ ⊗ T₃` (`N = 4·4·5 = 80`, `R_c = 61³ = 226,981`, `d_c = d_L·d_R·d_P`):

| Bundle | `d = (d_L, d_R, d_P)` | `d_c / R_c` | `q_fwd` | Exact `C_cube` | `CoB (L+R+P)` | `CoB uneg` | `perm vs cr214` | `k = 1` vs `cr214` | `k = 2` vs `cr214` | `asym vs cr214` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ae445-c2/`** | **`(61, 60, 60)`** | `0.9675` | `(0, 0, 0)` | **`2/1` (`2.000000`)** | `181` (`60+60+61`) | `(0, 0, 0)` | **`k = 2`** (`n=6,400`) | `+1.01%` | **`-1.11%`** | **`-66.25%`** |
| **`ae445-hybrid-u/`** | **`(45, 60, 60)`** | `0.7137` | `(16, 0, 0)` | **`302762/64981` (`4.659239`)** | `172` (`51+60+61`) | `(0, 0, 0)` | **`k = 2`** (`n=6,400`) | `+1.42%` | **`-4.93%`** | **`-21.38%`** |
| **`ae445-peeled/`** | **`(45, 33, 36)`** | `0.2355` | `(16, 27, 24)` | **`849854/173521` (`4.897701`)** | `130` (`51+37+42`) | `(0, 0, 0)` | **`k = 1`** (`n=80`) | **`-6.05%`** | **`-14.46%`** | **`-17.36%`** |

### `CoB` Polish Provenance (`a2` + Visualis, `0` Shifts, `0` `uneg`, Exact Row Equality)

| Job | Visualis Session | Run ID | Matrix | Greedy Baseline | Polished (`cob-ambient-q --fixed-cob`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `ae445-c2-l` | `b-cob-polish-gpum` | `88f091fc` | `61×16` | `68` (`1` uneg) | **`60`** (`0` uneg, dropped `perm` **`k=5 → k=2`**!) |
| `ae445-c2-r` | `cob-polish-20-25-all` | `06cb1a1a` | `60×20` | `65` (`19` uneg) | **`60`** (`0` uneg) |
| `ae445-c2-p` | `cob-polish-20-25-all` | `0d7d99a8` | `60×20` | `63` (`10` uneg) | **`61`** (`0` uneg) |
| `ae445-peeled-l` | `b-cob-polish-gpum` | `5c7ec537` | `45×16` | `55` (`0` uneg) | **`51`** (`0` uneg) |
| `ae445-peeled-r` | `cob-polish-20-25-all` | `525183c5` | `33×20` | `38` (`6` uneg) | **`37`** (`0` uneg) |
| `ae445-peeled-p` | `cob-polish-20-25-all` | `cac5dfc0` | `36×20` | `46` (`4` uneg) | **`42`** (`0` uneg) |

*Baseline reference:* `4x4x5_m61_cr214_cn573_ZT_reduced.json` verified cyclic `bad_cyc = 0 / 6,400`, `q = (58, 55, 101)` (`sum = 214`), `q_fwd = (58, 55, 60)`, `used_w = 61/61`, `C_cube ≈ 5.926422`. All 27 `.slp` files have `0` shifts and exact `ALT_X · CoB_X = X` and `ALT_XT = ALT_X^T` over `Z`.
