# Adaptive Tensor Search

Use English for all repository artifacts and commit messages. Rust is the primary language; CUDA is used for kernels. Do not introduce Python, notebooks, a dedicated telemetry server or frontend. Keep the imported FMM engine independently testable. Read the producer skill in skills/experiment-telemetry and the pinned protocol before editing telemetry.

Maintain strict separation of exact characteristic-zero witnesses, finite-field witnesses, and heuristic progress. Verify every published improvement independently of the policy. Preserve negative results and failed/censored trials. No target-witness leakage, shared adaptive state between comparison arms, or hidden training budgets. Use equal per-trial wall budgets, report kernel time, verification and training overhead separately, and distinguish smoke tests from statistical results.

Run CPU tests with cargo test --workspace --no-default-features, then GPU tests on a real CUDA host. Preserve source revisions, configurations, seeds, device and compiler provenance. Keep large logs, checkpoints and model states in work/ or runs/local/; publish compact manifests, summaries and verified witnesses deliberately. Commit and push scoped changes. Never rewrite history.

Use the existing Machina Visualis spool only; producer must never call collector APIs, handle tokens, or sample host resources. Emit immutable definitions and measurements every 30 seconds; validate with mv-protocol. A stopped collector must not stop search.
