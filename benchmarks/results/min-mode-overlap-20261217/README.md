# Min Mode Overlap portfolio experiment

Completed on 2026-12-18 at 05:31 UTC after 6 h 44 min on an RTX 4090, CUDA 13.5, Rust 1.99.1, revision `f1a6359d755207bfdcfce4257f3ca2581db13ea1`. Session `session-9eec86831d924b7193edd38f0c6c5987`. Search publication was disabled to isolate timing. Lower verified characteristic-zero rank is better.

## Historical flag utilization

47 completed archived trials (19 Static Advanced, 14 Random Joint, 14 active Paired Ridge). No excluded trials. Flags are counted by configured bit in decisions and attributed kernel seconds; multiple bits may be set concurrently. Static has just one fixed choice per trial. The historical trials are heterogeneous and these percentages are descriptive.

| Flag | Random decisions / kernel | Learned decisions / kernel |
|---|---:|---:|
| Cyclic Probing | 38.8% / 35.8% | 64.3% / 49.5% |
| Sparse Plus | 52.2% / 52.1% | 81.2% / 70.7% |
| Overlap Plus | 40.3% / 37.2% | 76.2% / 57.4% |
| Anchor Drift | 36.6% / 38.0% | 73.6% / 56.3% |
| Min Mode Overlap | 0% / 0% | 0% / 0% |

All 18 flags are included in `summary.json`.

## Matched flag ablation

32 matched groups, eight per family (`kk5`, `sw4`, `ul5`, `ug5`), seeds starting at 1000, 4096 walkers. Compare masks 1597 and 9789 with slack 4 and plateau 20000, using fresh states, identical inputs and seeds, and nested horizons. Each group also collects the other seven arms. The resulting 288 rollouts cost 1166.342 wall seconds and 1120.423 kernel seconds. The next group starts from the best original-arm witness, with periodic resets. Groups within a chain and nested horizons are dependent.

| Horizon | Expanded wins / ties / losses | Mean rank difference (expanded minus original) |
|---|---:|---:|
| 0.5 s | 3 / 28 / 1 | -0.1875 |
| 1 s | 5 / 27 / 0 | -0.1875 |
| 2 s | 7 / 21 / 4 | -0.1875 |
| 4 s | 4 / 25 / 3 | -0.03125 |

The standalone flag effect is small and concentrated at short horizons in this sample.

## Joint policy comparison

128 completed trials, 16 matched seeds (2000–2015) for each of two held-out formats and four cells, rotating order within each seed. All four cells in every block share a start hash. Each search has 180 wall seconds, 4096 persistent walkers, four durations (0.5–4 s). The original portfolio has 32 actions; the expanded portfolio has 36. Both learned policies fit from the same collected dataset, with the original portfolio restricted to its original eight arms. All 64 learned trials accepted the model and made model-driven selections. Independent `fmm verify` succeeded for all 128 final witnesses. All reached the configured target; no trials were censored. Eight additional 2-second smoke trials are excluded from statistical summaries.

| Format | Random original | Random expanded | Learned original | Learned expanded |
|---|---:|---:|---:|---:|
| ww5 | 65.7500 | 65.8125 | 65.6875 | 64.8750 |
| uu6 | 50.9375 | 50.8750 | 51.0000 | 51.0000 |

On ww5, expansion in the learned policy produced 8 wins, 7 ties and 1 loss, mean difference -0.8125. Expanded learned versus expanded random produced 11 wins, 3 ties and 2 losses, mean difference -0.9375. The paired difference-in-differences was -0.875 rank. All expanded learned ww5 runs reached rank 65 or 64 (14 and 2 respectively). On uu6 the learned expansion produced 2 wins, 11 ties and 3 losses, mean difference 0. The difference-in-differences was +0.0625. No broad generalization is warranted from two held-out formats.

| Format | Expanded mode | New arm decision share | New arm kernel share | Model selections of new arm / total model selections |
|---|---|---:|---:|---:|
| ww5 | random | 11.7% | 11.6% | — |
| ww5 | learned | 80.9% | 58.5% | 2991 / 3078 |
| uu6 | random | 11.6% | 11.7% | — |
| uu6 | learned | 2.4% | 5.7% | 0 / 3083 |

Search costs total 23040.746 wall seconds, 22018.562 kernel seconds, 1.684 seconds fitting, 0.243 seconds in reported search verification. Separate data collection costs are above; standalone verification and setup add to end-to-end campaign time. Both models passed transfer validation, with normalized validation score 0.7468 in the original portfolio and 0.7301 in the expanded portfolio (different action denominators).

Decision: retain Min Mode Overlap as an opt-in ninth arm. The family-specific learned selection and ww5 result justify evaluating on additional independently held-out families before changing defaults. The uu6 and matched ablation results are retained. Bulk logs, exact verified witnesses and model states remain under `work/` locally. The compact JSON omits local campaign paths.
