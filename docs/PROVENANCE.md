# Imported source provenance

* FMM: hipotures/rad at 1a7d283f26b32b102424ba71a9ee1e5cfb405533, matrix-multiplication-flip-graph/code/fmm. The imported source remains in crates/fmm; original Cargo metadata identifies its license.
* ML primitives: hipotures/tensor-rank-lower-bounds at 6cbd23bb90dbf171e399337467b7449966e8b8a6, crates/frontier-orch/src/ml.rs. The SAT-specific orchestration is not imported. Discounted Thompson sampling and horizon validation are adapted in the new policy code.
* Telemetry: hipotures/machina-visualis at 15fd43dcae3227206e36a70ebde14b25757947c5 (v0.1.14). Protocol, validator, examples, and producer skill are pinned. The existing SAT producer is a design reference, not a dependency.
* Historical seeds: see benchmarks/provenance.json. Only higher-rank seed files are imported; no target witnesses are included.
