# ATS sk10 Visualis display check

On 2026-12-28 A2 test `50f26d0e-c916-46d7-9fcd-173f1aa87467` exited 0 on an RTX 4090 with no OOM. The source reported zero rejected or pending measurements for `ats-cd564e218e7a4c34b9ab7ff7332ca3f4`. See [reproduction and settings](../../docs/HARVEST.md) at revision `24efb0339744539d8c785635e5bffa7b69a7f5d6`. The user observed the original two-column display. The updated layout was checked offline against these data.

The fixed 60 s setting yielded 94.94 s of trial wall time, 8.64 s in GPU kernels and 97 s total including shutdown. Epochs 5 and 8 took 35.65 s and 51.62 s respectively with only 0.54 s and 0.72 s in kernels. Publication checks at epoch boundaries missed their intended five-second cadence. Profile synchronous batch prechecks before a larger run. The logs do not isolate their cost.

Of 682 admitted candidates, 101 completed testing and 98 verified over the ternary alphabet at rank 418. The remaining 581 were untested at shutdown. The trial did not reach rank 417. The [sparsest verified lift](sk10_r418_ae7e661096b70ac8_zt.scheme.txt) has 5156 nonzeros versus 5413 in the input. The standalone FMM structural verifier reported zero mismatches. Catalog publication was disabled for the smoke test.

Local logs and intermediate witnesses remain under `work/a2-sessions/ats-sk10-visualis-smoke-20261228/work/runs/ats-d7ac98b57a294df1a42e20cd4cb07696`. Worker scheduling can change completion order and counts. Check the retained witness with `target/release/fmm verify-struct sk 10 runs/20261228-sk10-visualis-smoke/sk10_r418_ae7e661096b70ac8_zt.scheme.txt`.
