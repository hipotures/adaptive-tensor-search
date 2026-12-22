# Exact `d = (18, 18, 32)` Mixed Rectangular Witness for `4x4:48` over `Z[1/2]` (`C = 17/3`)

## Result Summary

By exploiting the exact `10 × H_4` algebraic knee of the AlphaEvolve orbit (`48_203.L` and `48_203.R` each have `0` triangles even under arbitrary `2^e` row scaling, `16` `H_4` blocks, and `H_>=5 = 0`, `Type A = Type B = 0`, `Scaled H >= 5 = 0`, `{s ± m : s in S4, m in M} ∩ H(M) = 0`), **`ats cob-ambient-q`** (`57ddc62`, zero `ker(CoB^T)` freezing) lowered the input encoding dimension from `d = 24` (`arXiv:2609.12027`) down to the **exact `H_4`-packing minimum `d = 18`** on both `L` and `R` (`d_L = d_R = 18`, `d_P = 32`):

- **Same exact leading constant:** `C = 17/3 = 5.666667` (`CORE = 40 + 40 + 32 = 112`, **0 residual shifts and 0 unary negations** across all 3 `ALT` circuits!).
- **Lower total `CoB` ops AND 0 unary negations across ALL 6 `.slp` files:**
  - `L`: `ALT_L = 40` (`0` shifts, `0` uneg), `CoB_L = 31` (`29` adds + `2` exact `/2` shifts, `0` uneg; pure-Rust `cob-ambient-q --fixed-cob` over rank-2 half-integer cosets `I_18`, down from `36` on PLinOpt `optimizer`).
  - `R`: `ALT_R = 40` (`0` shifts, `0` uneg), `CoB_R = 30` (`28` adds + `2` exact `/2` shifts, `0` uneg; pure-Rust `cob-ambient-q --fixed-cob` over rank-2 half-integer cosets `I_18`, down from `35` on PLinOpt `optimizer`).
  - `P`: `ALT_P = 32` (`0` shifts, `0` uneg), `CoB_P = 63` (`0` shifts, `0` uneg; reused from `arXiv:2609.12027` / PLinOpt `4x4x4_48_203-32{ALT,CoB}_P.slp`).
  - **Total `CoB = 31 + 30 + 63 = 124`** (vs `39 + 39 + 63 = 141` in `arXiv:2609.12027`; **`ONE_SHOT_N4 = 236` linear ops vs `237`**, `284` total ops vs `285`!).
- **Transformed input memory:** `n^{log_4 18} ≈ n^{2.085}` vs `n^{log_4 24} ≈ n^{2.292}` (**`3.16×` less memory at `n = 256`**, **`5.62×` less at `n = 4096`**).

## Exact Comparison vs `arXiv:2609.12027` (`d = (24, 24, 32)`)

Strictly dominates `arXiv:2609.12027` for **every power-of-4 size `n = 4^k >= 4`**:

| `k` | `n = 4^k` | `F_ours` (`d=(18,18,32)`) | `F_arXiv26` (`d=(24,24,32)`) | Diff | Pct |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | **`4`** | **`284`** | **`285`** | **`-1`** | **`-0.3509%`** |
| **`2`** | **`16`** | **`15,242`** | **`15,616`** | **`-374`** | **`-2.3950%`** |
| **`3`** | **`64`** | **`711,444`** | **`732,032`** | **`-20,588`** | **`-2.8124%`** |
| **`4`** | **`256`** | **`32,777,576`** | **`33,565,696`** | **`-788,120`** | **`-2.3480%`** |
| `5` | `1,024` | `1,525,383,504` | `1,550,950,400` | `-25,566,896` | `-1.6485%` |
| `6` | `4,096` | `71,755,962,272` | `72,511,062,016` | `-755,099,744` | `-1.0414%` |
| `7` | `16,384` | `3,401,088,477,504` | `3,422,105,894,912` | `-21,017,417,408` | `-0.6142%` |

## Verification & Provenance

- **Exact `4^6 = 4,096`-entry rational (`Fraction`) Brent identity:** **`bad = 0`**, with row-sign adjustments from `ALT_L · CoB_L` and `ALT_R · CoB_R` absorbed at zero cost into the columns of `P`.
- **All 6 `.slp` files strictly audited** (`0` shifts in `ALT_L`, `ALT_R`, `ALT_P`, `CoB_P`; `0` unary negations in ALL 6 `.slp` files).
- **Source attribution:** `48_203-d32-ALT_P.slp` and `48_203-d32-CoB_P.slp` are unchanged from Dumas et al. (`arXiv:2609.12027` / PLinOpt `data/4x4x4_48_203-32{ALT,CoB}_P.slp`).
- **Structural depth-2 obstruction on `48_203.{L,R}` (and `48_201.{L,R}`):**
  - Exact `±1` triangles: `0` (also `0` under arbitrary `2^e` row scaling).
  - `H = {±m_i ± m_j}` multiplicity histogram: `[(4, 16), (3, 16), (2, 120), (1, 1904)]` (identical on all 4 matrices).
  - `H_>=5 = 0`, `Type A = 0`, `Type B = 0`, `Type A scaled (2/½) = 0`, `Type A (S4±S3) = 0`, `Scaled H (1x/2x) >= 5 = 0`.
  - `{s ± m : s in S4, m in M} ∩ H_k(M) = 0` for all `k ∈ {1, 2, 3, 4}` (all `mult >= 3` hits are exact tautologies `w ∈ M`).
