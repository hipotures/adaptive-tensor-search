# Which F₂ moves deserve more search time in sk9 and sk10?

29 December 2026 · Static audit of the [six-trial ATS campaign](../../../runs/20261228-sk10-sk9-zt-180m/README.md) · [Reproduction](#reproduction) · [Exact counts](results.txt)

**Try changing the span of input products at the incumbent length before shortening.** Only about 2% of the directed ordinary flips available at the final starts introduce an input product outside that span. Of these 4,630 moves, 4,620 pass a necessary ternary sign test. A global algebraic shortcut immediately attains the two F₂ targets, but **all 590,837 deletion choices in the tested families fail** that same test. This gives a concrete distinction between modular progress and progress toward a ternary scheme.

The study implements offline diagnostics. It changes no production search policy. There was no new timed GPU campaign. A searched length is an upper bound on tensor rank. The [RaD integer row-sum construction](https://github.com/hipotures/rad/blob/3457ae09eda2b441170cf40e8d65b0b365592fab/matrix-multiplication-flip-graph/runs/20261221-sk-rowsum-theorem/report.md) already gives lengths 276 and 375 for sk9 and sk10 and reduces modulo two. The examples below answer a question about the **specific ternary-derived starts**. The campaign's verified ternary bounds remain 306 and 416.

## What the last 100 minutes missed

[Step 05](../../../runs/20261228-sk10-sk9-zt-180m/results/05-sk10-selected.md) and [step 06](../../../runs/20261228-sk10-sk9-zt-180m/results/06-sk9-selected.md) recorded 243,658,740,443 and 174,617,490,360 flips in 3,600.108 and 2,400.011 search seconds, respectively. Their kernel times were 3,482.993 and 2,316.203 seconds. Neither reached the threshold for even one lift test. Both observations are censored at their budgets. They cannot estimate the probability of a successful lift at the next length.

[The pair-span scan](pair_span.rs) verified every input. For each of the three possible pairs of modes it checked direct linear dependencies and every directed ordinary flip on a shared third factor that strictly decreases the pair matrix rank. It rebuilt and verified the resulting F₂ identities. Only the AB matrix contributed. The other two pair matrices were full column rank throughout the starts and had no rank-lowering flip. Every original output factor had trace zero.

| Bank | Starts | Already dependent | Additional starts after one flip | Shortened | Example |
|---|---:|---:|---:|---:|---|
| sk9 initial, 310 | 61 | 36 | 17 | 53 | 309 |
| sk10 initial, 418 | 15 | 9 | 5 | 14 | 417 |
| sk9 final, 306 | 2,301 | 2,110 | 191 | 2,301 | [305 over F₂](examples/sk9_r305_00001_f2.scheme.txt) |
| sk10 final, 416 | 335 | 133 | 136 | 269 | [415 over F₂](examples/sk10_r415_00001_f2.scheme.txt) |

The two final banks took about 0.39 and 0.09 seconds to scan, respectively, in a single warm CPU invocation each without export. Those times describe a different operation from a random walk. The default export takes the first shortest candidate per source and the last relation index as pivot. Rescanning all 2,570 exports found no second shortening by the same rule. These are counts by source, with no cross-source deduplication.

### A drop and a change of span are different events

Write a scheme as a sum of aᵢ ⊗ bᵢ ⊗ cᵢ. Let P have columns pᵢ = aᵢ ⊗ bᵢ, and C have columns cᵢ. The output slices are the columns of PCᵀ. A binary relation Pλ = 0 permits the update cᵢ ← cᵢ + λᵢ z for any output vector z. Choosing z = cⱼ at a relation index j removes term j. The [CPU walker](../../../crates/fmm/rs/walk.rs) and [CUDA kernel](../../../crates/fmm/cuda/walk_kernel.cuh) use local equalities and shared-factor groups. The relations here can involve hundreds of terms.

An ordinary flip sharing A or B preserves the AB column space by an invertible column addition. For a directed flip on cᵢ = cⱼ, apply aᵢ ← aᵢ + aⱼ and bⱼ ← bⱼ + bᵢ. Then P becomes P + ufᵀ where u = aⱼ ⊗ bᵢ and f = eᵢ + eⱼ.

* If u is outside the column space, the new space contains a direction outside the old one. Its dimension grows by one if f is nonzero on the kernel of P. Otherwise the dimension stays constant. This follows by restricting the new map to ker f, where it equals P, then adjoining one image outside the old space.
* If u = Pλ and f annihilates ker P, the update acts on im P by a rank-one perturbation of the identity. It drops a dimension exactly when fᵀλ = 1. In that case the update kills u and fixes the hyperplane induced by ker f.
* If u is inside and f does not annihilate ker P, the updated image contains u by applying the new map to a kernel vector. Adding u back recovers all old columns. The span is unchanged.

A packed elimination builds P once per mode pair. Each directed flip then reduces one outer product against the basis. Tests compare the drop criterion with explicit spans for 729 small ordered triples and six orientations each. [directions.rs](directions.rs) groups the results by span change. Here one directed move counts once, independent of how often the GPU would select it.

| Final bank | All ordinary moves | C-shared | Same AB space | Smaller | Same dimension, new direction | Larger | New directions passing sign parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| sk9 | 178,926 | 5,238 | 1,202 | 382 | 2,452 | 1,202 | 3,644 / 3,654 |
| sk10 | 49,404 | 1,112 | 0 | 136 | 822 | 154 | 976 / 976 |

Only 2.04% and 1.98% of these moves introduce a new AB direction. The denominator includes both orientations of each legal pair, ignoring lane placement. This is a geometric census at initialization. A ranking policy could still perform worse if it rejects useful preparatory moves, undoes itself or pays too much for elimination. For example, the two published sk9 witnesses have zero shared-C pairs. Keep ordinary A/B flips and plus transitions available.

## An exact negative result for the specified deletion families

For each direct relation and each flip that strictly reduces AB rank, the resulting AB matrix has nullity one. For **fixed A and B**, any other C representing the same binary tensor is C + zλᵀ. As all existing factors are nonzero, a deletion forces z to be one of the cⱼ on the relation. This enumerates every deletion of this form. It does not cover prior rank-preserving flips, complementary changes of basis, multiple simultaneous input changes or arbitrary new decompositions.

A ternary lift has exactly the given binary support. Write each sign as (−1) raised to a bit. At a tensor entry with m active terms and signed integer target t, the XOR of all contributing sign bits must be (m − t)/2 modulo two. This follows by reducing the signed sum modulo four. An inconsistent system excludes every ternary signing on that support, even with unlimited Hensel time. A consistent system can still fail exact equality. General lifts allowing even nonzero coefficients have different constraints.

[sign_tree.rs](sign_tree.rs) branches on the bits of z. All pivot choices with a common prefix impose the same sign equations for those output coordinates. It eliminates the corresponding rows once, prunes a contradictory prefix, and rewinds only the newly installed pivots. It fixes the first A and B signs of each term to +1 by transferring their signs to C. The signed target is reconstructed directly in the upper-triangle basis. The [FMM sign solver](../../../crates/fmm/rs/lift.rs) independently checked all 2,712 input files, the default pivot on each route, and every positive prediction.

| Bank | Direct choices | Passing | Choices after rank-lowering C flip | Passing | Sources with any pass |
|---|---:|---:|---:|---:|---:|
| sk9 initial | 7,446 | 308 | 3,990 | 192 | 11 |
| sk10 initial | 2,644 | 0 | 1,740 | 16 | 1 |
| sk9 final | 433,801 | 0 | 78,487 | 0 | 0 |
| sk10 final | 38,840 | 0 | 39,709 | 0 | 0 |

Counts include different pivots, sources and orientations that might lead to the same support. FMM checked 2,761 final pivot cases and 585 initial cases. All agreed. For the 516 positive initial choices one deterministic sign assignment per choice (budget 1, seed 1) yielded no exact lifts. This last result is inconclusive about existence.

### Can a single ordinary flip repair the damage?

[neighbours.rs](neighbours.rs) enumerates both orientations of every ordinary flip on eight matched pairs of schemes per format. The sample is the first four successful direct exports and first four flip-assisted exports in filename order. Every neighbor was verified over F₂. The original starts passed sign parity on 1,172/1,178 sk10 moves and 561/594 sk9 moves. After shortening the counts fell to **0/1,158** and **0/606**, respectively. These 16 matched starts are a deterministic diagnostic sample.

For the narrower class of C-shared moves the census covered **all** default exports. None of the 550 sk10 or 2,526 sk9 directed C flips passed. These counts overlap the preceding sample. Every such move changed the AB space, so novelty by itself is insufficient.

### Keep the signs when they are already known

One fresh FMM sign assignment per feasible C-shared neighbor of the final starts gave zero exact successes. For a separate positive control, use the four signed [campaign witnesses](../../../runs/20261228-sk10-sk9-zt-180m/results/) and enumerate every directed binary flip on every mode. If the shared signed factors satisfy cᵢ = s cⱼ for s = ±1, try aᵢ ← aᵢ + t aⱼ and bⱼ ← bⱼ − st bᵢ for t = ±1. Reject coefficients outside {−1,0,1}. The two extra products cancel. Check the full integer identity of each accepted update.

The signed update succeeded for **426/474** directed flips, counting at most one success per orientation. The four counts are 138/160, 140/152, 72/80 and 76/82 in the file order in [results.txt](results.txt). The C-shared subset accounts for 4/8. This preserves length and supplies ready-to-use signed neighbors. The fresh-sign test and the transported-sign control use different populations and budgets. No speedup or probability of subsequent rank reduction follows from the ratio.

## How diverse are the starts?

[geometry.rs](geometry.rs) compares unordered terms with their three modes kept in order. With N starts of length r and occurrence counts f, the exact mean intersection fraction over distinct pairs is Σ f(f−1) / (N(N−1)r). The same calculation on (A,B) pairs measures input-product overlap. The code checks that no two terms in a scheme agree on two modes. A different triple can still implement the same input product with a different output vector.

| Bank | Shared triples | Shared AB products | Terms in every start | Median nonzeros | Split into multiple blocks | Certified blocked |
|---|---:|---:|---:|---:|---:|---:|
| sk9 initial | 51.11% | 76.27% | 18 | 4,092 | 1/61 | 0 |
| sk9 final | 76.80% | 88.69% | 159 | 3,879 | 1,158/2,301 | 474 |
| sk9 default exports | 20.78% | 88.42% | 29 | 4,418 | 2,299/2,301 | 1,101 |
| sk10 initial | 61.34% | 80.81% | 141 | 5,560 | 0/15 | 0 |
| sk10 final | 77.45% | 87.39% | 228 | 5,246 | 0/335 | 0 |
| sk10 default exports | 18.41% | 87.47% | 52 | 6,033 | 3/269 | 0 |

Deleting a product often rewrites hundreds of output factors. This makes the exported pool look substantially more diverse by triples while leaving much of the input structure intact. Pool sizes also differ for sk10. A scheme fingerprint is useful for deduplication but a weak measure of distance.

### A certificate about ordinary moves

Start with one block per term. Merge two blocks whenever their factor spans intersect nontrivially in **any** corresponding mode, and repeat to closure. All surviving blocks have pairwise zero intersection in each mode. They need not form a direct sum collectively.

An ordinary flip within a block only uses linear combinations from that block. A first cross-block ordinary flip would need a common nonzero vector, contradicting disjointness. Each block's tensor sum stays fixed. The same argument applies to shared-factor reductions using only vectors inside a block. Thus if every block has tensor rank equal to its current length, this restricted move set cannot produce a strict reduction. A global relation, a plus transition or a more general rewrite may escape. This is a local statement about a decomposition.

For small blocks the code compresses each mode to its row span on term indices. A flattening of rank q yields a lower bound q. If the tensor had rank q, the associated q-dimensional matrix slice space would have a rank-one basis. Enumerate its nonzero binary matrices by Gray code, retain rank-one matrices and check their span. A deficit proves a lower bound q+1. The test stops at block size 17, slice dimension 12 for enumeration, and 128 bits per packed slice. Larger or unresolved blocks yield no certificate. A single block does not prove the existence of a successful path. See also [Yang, finite-field CP decomposition, §3.1](https://arxiv.org/pdf/2505.09824#page=9).

In the 1,158 split sk9 final starts the median number of singleton blocks is 237. On pairs from different blocks, a plus can create a factor already present in another block when an endpoint XOR equals an existing factor in that mode. Such a match occurs on 2,206,675/32,226,531 singleton–singleton pairs (6.85%), 1,440,720/19,041,908 mixed pairs (7.57%) and 305,385/2,599,819 pairs from two larger blocks (11.75%). These are potential connections. A surviving change on return to the incumbent length is a better endpoint for an experiment.

## Implications for ATS

1. **Try new AB directions before committing to a rank drop.** At startup and on a bounded sample of equal-length returns, form the packed AB basis on CPU. Keep the original, one candidate that replaces or enlarges the AB space, and an exploration sample if available. Prefer transferable signs from a verified parent. For modular-only branches filter proposed *ternary submissions* by sign parity, keeping freedom to walk through inconsistent states. When no C-pair exists, use A/B flips or a plus transition to create one. Penalize immediate inverses. Measure change of span after the next return. Computing a complete basis on every GPU flip is untested and likely expensive.
2. **Preserve multiple lineages at a new rank.** [runner.rs](../../../crates/ats/src/runner.rs#L548-L559) initializes the whole bank at epoch zero and subsequently restarts from a single incumbent on a strict verified reseed. This cannot explain the last two trials, which had zero reseeds. It matters in building the next bank. Reserve some entries for low AB overlap and different block profiles, even when slightly denser. Evaluate offline on recent equal-length returns before changing the walk. The [GPU host](../../../crates/fmm/cuda/walk_host.cu#L182-L204) assigns starts by walker index modulo bank size. Rotate a seeded permutation across repeats so the extra 1,795 sk9 and 76 sk10 walkers do not always go to the same filenames.
3. **Test plus proposals with an external match.** On split sk9 states, oversample pairs from larger blocks with a matching third factor in one mode. Compare against uniform proposals and keep the number of proposals fixed. [The existing kernel](../../../crates/fmm/cuda/walk_kernel.cuh#L1070-L1243) already has an external-witness variant with additional follow-up behavior. Separate proposal scoring from undo suppression. [The flag definitions](../../../crates/fmm/cuda/walk_common.cuh#L56-L73) put this and return sampling above the [ATS validation limit](../../../crates/ats/src/core.rs#L67-L85). Explicitly expose and test each bit for 128-bit masks before any production comparison. Do not silently relax validation for all high bits.
4. **Defer learned arm selection until the control is comparable.** [ATS validation](../../../crates/ats/src/runner.rs#L769-L777) currently requires a single cold static case for extra starts or verified reseeding. The default portfolio omits the campaign arm. The [reduction feature](../../../crates/ats/src/runner.rs#L626-L632) multiplies the rate by 1,000, then [context](../../../crates/ats/src/core.rs#L103-L112) clips it at 1. In the retained local observation logs all 5,142 post-initial rows hit that cap. These trials were static, so this cannot be a learned-policy explanation of their plateau. Version the feature schema before testing a monotone transform such as x/(1+x).

[Harvester evaluation](../../../crates/ats/src/harvester.rs#L599-L620) currently checks general mod 4 even in ternary-only mode before solving the sign equations. A fast sign rejection could bypass the general test for a purely ternary objective. Count skipped general tests separately. Preserve the general path for integer and rational objectives. This optimization would have had no effect in steps 05 and 06 because the queue was empty.

### Suggested comparison, still unrun

Use the [frozen launcher](../../../runs/20261228-sk10-sk9-zt-180m/run.sh) as the baseline. Its settings are static flags 199791, slack 12, plateau 3000, 4,096 walkers, launch steps 2,500, quantum 2, harvest every 20, eight lift threads and four Hensel attempts. Keep the same worker mode within each format. Compare the baseline against equal-length randomized replacement, then against replacement selected by new AB direction. The two replacement arms must use the same parent sample, proposal budget, sign checks and restart frequency. Keep a separate signed-transport ablation. A matched random replacement is essential to isolate the effect of geometry.

For a small screen, use 3 independent paired seeds per format, 3 arms and 300 seconds per trial (90 minutes total). Rotate arm order. Charge all host preprocessing, candidate construction and lifting to the wall budget. Collect per-trial wall and kernel time, time and censoring to the first F₂ and independently verified ternary improvement, unique parity-passing supports per second, AB novelty at return, nonzeros, and skipped or untested queue entries. The primary endpoint is verified Z_T at most 305 or 415. If all trials censor, report that outcome and treat intermediate counts as diagnostics. Three pairs are a screen only. Keep the rank reference and sign class explicit in A2 and Visualis.

A lower-effort control is a one-flag change within the static baseline. 134255 shortens large plus bursts, 68719 disables equal-rank anchor drift, 207983 changes overlap scoring, and 199807 enables shuffling. The lane constraint alone initially hides 702/24,702 sk10 and 2,529/89,463 sk9 equal-factor pairs. The current [drift rule](../../../crates/fmm/cuda/walk_kernel.cuh#L716-L754) saves only non-increasing nonzero counts on its enabled walkers. Evaluate these controls separately before combining them.

## Relation to published work

* [Kauers and Moosbauer](https://www.algebra.uni-linz.ac.at/people/mkauers/publications/kauers22i.pdf) give the flip-graph framework. [Khoruzhii, Gelß and Pokutta, §4](https://arxiv.org/pdf/2511.10786#page=5) maintain a large same-rank pool for structured multiplication, then lift. Their expensive dependency checks concern groups sharing a factor. The global product-space diagnostic here runs on snapshots.
* [Medley et al., §6.2 and Figure 6](https://arxiv.org/pdf/2609.17533#page=18) report a mean time of 39.64 versus 77.65 seconds with and without generalized flips for dense 4×4 multiplication on an H200. They also report a size-dependent drop in useful dependencies. Neither the speedup nor the move frequencies transfer directly to structured sk9/sk10 on a 4090.
* [Perminov, §4.5](https://arxiv.org/pdf/2603.02398#page=7) separates stagnation since reduction from stagnation since a new best and uses recent improvements for restarts. This suggests comparing return quality separately from raw reduction counts.
* For exact patch repair, compress a small residual and try the slice-space criterion above. When the flattening rank is one below the patch length, a spanning rank-one basis gives an explicit shorter decomposition by linear inversion. Otherwise a restricted SAT repair can keep most factors fixed, following [Heule, Kauers and Seidl, §3.2](https://arxiv.org/pdf/1903.11391). Any replacement needs full identity and sign verification.

## Reproduction

The archived inputs and FMM CPU source are in ATS at `f6d4f21fdf6d37948874d6542416bb715a47f037`. The original walk used `a9339898a34538b6cf71d7736077fe580cb00317`. The offline diagnostics use the later CPU solver. Rust 1.99.1, Linux x86-64, Ryzen 9 7950X3D. A fresh checkout containing this review needs Rust, Bash, GNU core utilities, tar, gzip and xz. From the repository root choose a fresh name under work.

```bash
docs/reviews/20261229-f2-search/reproduce.sh work/f2-audit-replay
```

[The script](reproduce.sh) checks 335 and 2,301 extracted input hashes, runs eight unit tests, verifies both example files against regenerated bytes and the FMM verifier, and compares deterministic results with [results.txt](results.txt). It preserves the exports and source maps under the new directory. No CUDA, network, external sign archive or live service is needed. The input order in the geometry and direction tables is initial sk10, initial sk9, final sk10, final sk9, short sk10, short sk9. The sign tree uses the first four banks. The flags and runtime suggestions above are outside this static reproduction.

The context saturation diagnostic uses six local observation files excluded from Git. For each trial, running `jq -s '[length, (map(select(.context[13]==1)) | length)]' observations.jsonl` gives 556/555, 563/562, 557/556, 580/579, 1735/1734 and 1157/1156 in total/capped order. The archived epoch CSVs alone cannot reproduce this auxiliary diagnostic.

The CPU workspace suite passed 130 tests. The two existing GPU unit tests for multi-start/anchor drift and priority/return sampling also passed on the RTX 4090 with the cached CUDA library (SHA-256 `e786a39ddccdad35d29aeb33fd74b7e1fafb20a2764e355eea92738333fcb657`). The latter exercises 4x4x4 and kw5. These are validity checks with no measurement of the proposed policy on sk9 or sk10.
