# Exact `C = 2/1` (`2.000000`), `C = 11/3`, and `C = 500/111` DRB Realizations of `5x5:93` over Arbitrary Non-Commutative Rings `Z`

## Historic Result

From the pure ternary `Z_T = {-1, 0, 1}` rank-93 `5x5` scheme **`k66ce4c614c48bda5-555-93-mod0.exp`** (`github.com/dronperminov/FastMatrixMultiplication`, `omega_0 = log_5(93) ≈ 2.816262`), we extracted and independently exact-`Z`-verified **all three** rectangular decomposed recursive bilinear (DRB) regimes over **arbitrary non-commutative rings `Z`** (no fractions, no `1/2`, zero scalings/shifts):

- **Universal Beniamini–Schwartz lower bound `C = 2/1 = 2.000000`** (`k66-c2/`): `d = (88, 86, 87)` (`max_d = 88 < 93`), **`CORE = 6 (0 + 0 + 6)`**, polished `CoB` (`96 + 90 + 153 = 339`, **`ONE_SHOT_N5 = 345`**, down from `441`!)! Permanently beats `dronperminov`'s best reduced `5x5:93` baseline (`cr331`, `331` ops, `C = 399/68 ≈ 5.868`) from **`n = 5^2 = 25`** (`-0.01%`; **`-3.81%` at `5^3`**; **`-65.91%` asymptotically**) and classical `2n^3 - n^2` from **`n = 5^4 = 625`** (`-17.27%`).
- **Hybrid `C = 11/3 ≈ 3.666667`** (`k66-c4/`): peeling `L` and `R` along exact `±1` triangles (`d = (57, 57, 87)`, `CORE = 66 = 31 + 29 + 6`, polished `CoB = 80 + 73 + 153 = 306`) beats `cr331` from **`n = 5^3 = 125`** (`-5.69%`, `-37.51%` asymptotically) and classical from **`n = 5^4 = 625`** (`-20.39%`).
- **Low-dimension `C = 500/111 ≈ 4.504505 < 5.000`** (`k66-peeled/`): peeling all three legs (`d = (57, 57, 56)`, `CORE = 128 = 31 + 29 + 68`, polished `CoB = 80 + 73 + 102 = 255`) beats `cr331` from **`n = 5^3 = 125`** (`-6.78%`, `-23.22%` asymptotically) and classical from **`n = 5^4 = 625`** (`-21.91%`).

All three bundles beat the naive `5x5:93` baseline (`843` ops, `C = 911/68 ≈ 13.397`) for **every `n = 5^k >= 5`**.

## Verified Structure & Bundles (`15,625 / 15,625` Exact `Z` Brent Equations)

Source `k66ce4c614c48bda5-555-93-mod0.exp` satisfies the cyclic trace identity `tr(ABC)` over exact `Z_T` (`bad_cyc = 0 / 15,625`). Transposing `W` (`P_std = W^T`) converts it to standard Brent convention `C = A B` (`bad_std = 0 / 15,625`) with:
- `U` (`L`): `88` unique canonical rows (`5` duplicates), `33` exact `±1` triangles (`31` peeled → `d_L = 57`),
- `V` (`R`): `86` unique canonical rows (`7` duplicates), `30` exact `±1` triangles (`29` peeled → `d_R = 57`),
- `W^T` (`P`): `87` unique canonical rows (`6` duplicates), `33` exact `±1` triangles (`31` peeled → `d_P = 56`).

| Bundle Dir | `d = (d_L, d_R, d_P)` | `CORE (L+R+P)` | Exact `C` | `CoB (L+R+P)` | `ONE_SHOT_N5` | `perm vs cr331` | `perm vs classic` | `asym vs cr331` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k66-c2/`** | **`(88, 86, 87)`** | **`6`** (`0+0+6`) | **`2/1` (`2.000000`)** | **`339`** (`96+90+153`) | **`345`** | **`5^2` (`25`)** | **`5^4` (`625`)** | **`-65.91%`** |
| **`k66-c4/`** | **`(57, 57, 87)`** | **`66`** (`31+29+6`) | **`11/3` (`3.666667`)** | **`306`** (`80+73+153`) | **`372`** | **`5^3` (`125`)** | **`5^4` (`625`)** | **`-37.51%`** |
| **`k66-peeled/`** | **`(57, 57, 56)`** | **`128`** (`31+29+68`) | **`500/111` (`4.504505`)** | **`255`** (`80+73+102`) | **`383`** | **`5^3` (`125`)** | **`5^4` (`625`)** | **`-23.22%`** |

*Note on `C` and unary negations:* Leading constants `C` use binary additions/subtractions with strictly `0` shifts across all 18 `.slp` files (`CoB` matrices are now polished over exact `Z` via `cob-ambient-q` `Vec32`, `0` shifts, exact Tellegen transpose for `P`). Unary negations (`ALT uneg` reflects row-sign canonicalization against `CoB`) are absorbed free over `Z` and do not affect `C`.

## Exact Recursive Operation Counts `F_total(5^k)` vs `cr331` (`331` ops, `C = 399/68`) & Classical (`2n^3 - n^2`)

Using $T_{\text{core}}(k) = 93^k + \sum_M \frac{q_M}{93 - d_M}(93^k - d_M^k)$ and $T_{\text{CoB}}(k) = \sum_M \frac{c_M}{d_M - 25}(d_M^k - 25^k)$:

| `k` | `n = 5^k` | `k66-c2` vs `cr331` | `k66-c4` vs `cr331` | `k66-peeled` vs `cr331` | `k66-c2` vs classic | `k66-peeled` vs classic |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5 | `+3.30%` | `+9.67%` | `+12.26%` | `+94.67%` | `+111.56%` |
| 2 | 25 | **`-0.01%`** | `+1.48%` | `+1.85%` | `+55.76%` | `+58.66%` |
| 3 | 125 | **`-3.81%`** | **`-5.69%`** | **`-6.78%`** | `+14.81%` | `+11.27%` |
| 4 | 625 | **`-7.64%`** | **`-11.12%`** | **`-12.83%`** | **`-17.27%`** | **`-21.91%`** |
| 5 | 3,125 | **`-11.32%`** | **`-15.07%`** | **`-16.78%`** | **`-40.75%`** | **`-44.40%`** |
| 6 | 15,625 | **`-14.79%`** | **`-17.95%`** | **`-19.26%`** | `-57.61%` | `-59.84%` |
| 8 | 390,625 | **`-21.11%`** | **`-21.78%`** | **`-21.75%`** | `-78.27%` | `-78.45%` |
| 10 | 9,765,625 | **`-26.63%`** | **`-24.27%`** | **`-22.68%`** | `-88.81%` | `-88.21%` |
| 15 | `5^15` | **`-37.61%`** | **`-28.28%`** | **`-23.18%`** | `-97.83%` | `-97.33%` |
| 20 | `5^20` | **`-45.47%`** | **`-30.92%`** | **`-23.23%`** | `-99.57%` | `-99.39%` |

*`CoB` polish provenance (`cob-polish-20-25-all`, `0` shifts, exact row equality + exact Tellegen transpose for `P`):*
- `k66-c2-l` (`6022a0d3`, `88×25`: `146 → 96`, `0` uneg), `k66-c2-r` (`b3dbb0e0`, `86×25`: `117 → 90`, `0` uneg), `k66-c2-pt` (`3917fdd0`, `87×25`: `PT=91` → Tellegen `P: 172 → 153`, `2` uneg).
- `k66-peeled-l` (`6447e1ad`, `57×25`: `156 → 80`, `0` uneg), `k66-peeled-r` (`9659c917`, `57×25`: `113 → 73`, `0` uneg), `k66-peeled-pt` (`9a74acda`, `56×25`: `PT=71` → Tellegen `P: 129 → 102`, `3` uneg).

## Independent Check on `4x4:49` Comparison & Alternate Source Notes

- In the same `dronperminov` repo (Dec 20, 2026), **`5x5x5_m93_fd4a53d2..._ZT.json`** (`uniq = [89, 87, 87]`, `tri = [32, 31, 36]`, `peeled = [31, 30, 34]`) also achieves `C = 2/1` (`max_d = 89`, `CORE = 4`) and peeled `C = 4.569` — `k66` strictly beats `fd4a` on both `max_d` (`88` vs `89`) and peeled `C` (`4.505` vs `4.569`).
- Note that `⟨4,5,5:73⟩` is **not** present in `dronperminov/FastMatrixMultiplication` as of Dec 20, 2026 (current `4x5x5` SOTA over `Z_T` is rank `76`, `buds = (0, 0, 18)` → `C = 4/1`).
