# Exact `d = (18, 18, 32)` Mixed Rectangular Witness for `4x4:48` over `Z[1/2]` (`C = 17/3`)

## Result Summary

By exploiting the exact `10 × H_4` algebraic knee of the AlphaEvolve orbit (`48_203.L` and `48_203.R` each have `0` triangles even under arbitrary `2^e` row scaling, `16` `H_4` blocks, and `H_>=5 = 0`, `Type A = Type B = 0`, `Scaled H >= 5 = 0`, `{s ± m : s in S4, m in M} ∩ H(M) = 0`), **`ats cob-ambient-q`** (`57ddc62`, zero `ker(CoB^T)` freezing) lowered the input encoding dimension from `d = 24` (`arXiv:2609.12027`) down to the **exact `H_4`-packing minimum `d = 18`** on both `L` and `R` (`d_L = d_R = 18`, `d_P = 32`):

- **Same exact leading constant:** `C = 17/3 = 5.666667` (`CORE = 40 + 40 + 32 = 112`, **0 residual shifts and 0 unary negations** across all 3 `ALT` circuits!).
- **Lower total `CoB` ops AND 0 unary negations across ALL 6 `.slp` files:**
  - `L`: `ALT_L = 40` (`0` shifts, `0` uneg), `CoB_L = 39` (`35` adds + `4` shifts, `0` uneg; `canon = 9/10` in `CoB_L`).
  - `R`: `ALT_R = 40` (`0` shifts, `0` uneg), `CoB_R = 37` (`32` adds + `5` shifts, `0` uneg; `canon = 10/10` in `CoB_R`).
  - `P`: `ALT_P = 32` (`0` shifts, `0` uneg), `CoB_P = 63` (`0` shifts, `0` uneg; reused from `arXiv:2609.12027` / PLinOpt `4x4x4_48_203-32{ALT,CoB}_P.slp`).
  - **Total `CoB = 39 + 37 + 63 = 139`** (vs `39 + 39 + 63 = 141` in `arXiv:2609.12027`).
- **Apples-to-apples on `ats slp-opt-q`:** `24CoB_L` / `24CoB_R` = `73` (`61 + 12` shifts) vs **`L18 = 39` (`-46.6%`)** and **`R18 = 37` (`-49.3%`)**.
- **Transformed input memory:** `n^{log_4 18} ≈ n^{2.085}` vs `n^{log_4 24} ≈ n^{2.292}` (**`3.16×` less memory at `n = 256`**, **`5.62×` less at `n = 4096`**).

## Exact Comparison vs `arXiv:2609.12027` (`d = (24, 24, 32)`)

| `k` | `n = 4^k` | `F_ours` (`d=(18,18,32)`) | `F_arXiv26` (`d=(24,24,32)`) | Diff | Pct |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `4` | `299` | `285` | `+14` | `+4.9123%` |
| `2` | `16` | `15,752` | `15,616` | `+136` | `+0.8709%` |
| **`3`** | **`64`** | **`724,464`** | **`732,032`** | **`-7,568`** | **`-1.0338%`** |
| **`4`** | **`256`** | **`33,073,376`** | **`33,565,696`** | **`-492,320`** | **`-1.4667%`** |
| `5` | `1,024` | `1,531,690,944` | `1,550,950,400` | `-19,259,456` | `-1.2418%` |
| `6` | `4,096` | `71,885,224,832` | `72,511,062,016` | `-625,837,184` | `-0.8631%` |
| `7` | `16,384` | `3,403,666,861,824` | `3,422,105,894,912` | `-18,439,033,088` | `-0.5388%` |
| `8` | `65,536` | `162,022,144,626,176` | `162,533,805,654,016` | `-511,661,027,840` | `-0.3148%` |
| `9` | `262,144` | `7,737,060,769,496,064` | `7,750,706,203,197,440` | `-13,645,433,701,376` | `-0.1761%` |
| `10` | `1,048,576` | `370,170,162,091,046,912` | `370,524,174,067,695,616` | `-354,011,976,648,704` | `-0.0955%` |

## Verification & Provenance

- **Exact `4^6 = 4,096`-entry rational (`Fraction`) Brent identity:** **`bad = 0`**, with row-sign adjustments from `ALT_L · CoB_L` and `ALT_R · CoB_R` absorbed at zero cost into the columns of `P`.
- **All 6 `.slp` files strictly audited** (`0` shifts in `ALT_L`, `ALT_R`, `ALT_P`, `CoB_P`; `0` unary negations in ALL 6 `.slp` files).
- **Source attribution:** `48_203-d32-ALT_P.slp` and `48_203-d32-CoB_P.slp` are unchanged from Dumas et al. (`arXiv:2609.12027` / PLinOpt `data/4x4x4_48_203-32{ALT,CoB}_P.slp`).
- **Structural depth-2 obstruction on `48_203.{L,R}` (and `48_201.{L,R}`):**
  - Exact `±1` triangles: `0` (also `0` under arbitrary `2^e` row scaling).
  - `H = {±m_i ± m_j}` multiplicity histogram: `[(4, 16), (3, 16), (2, 120), (1, 1904)]` (identical on all 4 matrices).
  - `H_>=5 = 0`, `Type A = 0`, `Type B = 0`, `Type A scaled (2/½) = 0`, `Type A (S4±S3) = 0`, `Scaled H (1x/2x) >= 5 = 0`.
  - `{s ± m : s in S4, m in M} ∩ H_k(M) = 0` for all `k ∈ {1, 2, 3, 4}` (all `mult >= 3` hits are exact tautologies `w ∈ M`).
