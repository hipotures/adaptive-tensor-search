# 4x4:47 F2 Alternative-Basis (CoB) Results — 2026-12-22

Verified square (`d = 16`) and rectangular (`d = 32`) alternative-basis factorizations and straight-line programs (SLPs) for the PLinOpt mod-2 rank-47 scheme `4x4x4_47_mod_2_166` (`https://github.com/jgdumas/plinopt`, `data/4x4x4_47_mod_2_166_{L,R,P}.sms`).

## Provenance

- ATS commit: `a95c27d` (native Zen 4 AVX-512 builds on `AMD Ryzen 9 7950X3D`, `RUSTFLAGS="-C target-cpu=native"`, `opt-level=3`, `lto="thin"`, `codegen-units=1`, `debug=0`).
- Verification: every checkpoint passed exact matrix-factorization checks (`ALT_L * CoB_L == L`, `ALT_R * CoB_R == R`, `CoB_P * ALT_P == P`), exact `<4,4,4:47>` Brent tensor check over `F_2` (RowMajor), and symbolic evaluation of all 6 SLPs both inside `ats cob-f2` and via an independent Python verifier (`FACTOR=OK BRENT=OK`).
- Zero unary negations, zero scalings (all operations are binary XORs over `F_2`).

## Summary

| Variant | Host / Run ID | Elapsed / Bases | Core (`L+R+P`) | Exact `C` | CoB (`L+R+P`) | One-shot `n=4` | Distinct-row floor |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `arXiv:2609.12027` (std) | external ref | — | 170 | `201/31` (`6.483871`) | — | 170 | 124 |
| PLinOpt `47_mod_2_166` (std) | external ref | — | 166 (`44+48+74`) | `197/31` (`6.354839`) | — | 166 | 156 fixed |
| **`d16-c5-154/` square CoB** (`C5`) | `gpu` 28T / `a3fb90b4` | hit `937.5s` / `7,879,872` (`1800s` total) | **154** (`38+38+78`, `Pt=47`) | **`185/31` (`5.967742`)** | **49** (`13+14+22`) | **203** | 124 (`+30`) |
| **`d16-at47-156/` square CoB** (`AT47`) | `gpu` 16T / `97e80359` (stopped `736s`) | hit `306.1s` / `2,102,784` | 156 (`40+40+76`, `Pt=45`) | `187/31` (`6.032258`) | 52 (`17+17+18`) | 208 | 124 (`+32`) |
| `AT47` square CoB (`tensor` check) | `tensor` 16T / `e203ee34` | hit `1248.0s` / `10,481,664` (`1800s` total) | 156 (`40+40+76`, `Pt=45`) | `187/31` (`6.032258`) | 53 (`16+17+20`) | 209 | 124 (`+32`) |
| **`d16-c5/` square CoB** (`C5`) | local 16T | hit `40.3s` / `211,968` (`60s` total) | 155 (`38+38+79`, `Pt=48`) | `6/1` (`6.000000`) | 54 (`17+14+23`) | 209 | 124 (`+31`) |
| **`d16/` square CoB** (`C3`) | `gpu` 32T / `3af311b3` | hit `165.7s` / `1,273,344` (`600s` total) | 155 (`39+46+70`, `Pt=39`) | `6/1` (`6.000000`) | 67 (`21+26+20`) | 222 | 124 (`+31`) |
| **`d32/` rect CoB** | `tensor` 16T / `6c063070` | hit `138.4s` / `13,233,664` (`600s` total) | **64** (`15+19+30`, `Pt=15`) | **`79/15` (`5.266667`)** | 131 (`39+40+52`) | 195 | 60 (`+4`, `R` only) |
| **`d32-std/` rect CoB** (`47_mod_2`) | `gpu` 32T / `4a995358` | hit `107.8s` / `6,990,848` (`600s` total) | **66** (`15+15+36`, `Pt=21`) | **`27/5` (`5.400000`)** | **112** (`30+32+50`) | **178** | 60 (`+6`, `P` only) |

## Reproduction

```bash
# On Zen 4 CPU with PLinOpt 4x4x4_47_mod_2_166_{L,R,P}.sms staged locally:
RUSTFLAGS="-C target-cpu=native" cargo build --locked --release -p ats --no-default-features
./target/release/ats cob-f2 --prefix <path>/4x4x4_47_mod_2_166 --d 16 --time-budget-s 600 --threads 32 --swaps 600 --bp-runs 128 --seed 101 --out-prefix out/47_166
./target/release/ats cob-f2 --prefix <path>/4x4x4_47_mod_2_166 --d 32 --time-budget-s 600 --threads 16 --swaps 96 --bp-runs 128 --seed 202 --out-prefix out/47_166
```

## Notes

- For `d = 16`, conversion overhead scales as `(CoB/16) n^2 log_4 n = (67/16) n^2 log_4 n`.
- For `d = 32`, `log_4 32 = 2.5 < log_4 47 ≈ 2.7773`, so conversion cost is sub-leading asymptotically, matching the mixed/rectangular leading-constant formula `C = 1 + q_L/(R-d_L) + q_R/(R-d_R) + q_P/(R-d_P)`.
- Both `L = 15` and `P = 30` (`Pt = 15`) in `d32/` already attain the exact theoretical floor `R - d = 15` (`2*(R-d) = 30` for `P`); only `R = 19` retains `+4` XORs above `15`.
