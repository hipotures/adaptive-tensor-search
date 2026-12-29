# Exact signed parents for the AB comparison

These files preserve the original ternary signs for the two final starting banks of the [December 28 campaign](../../20261228-sk10-sk9-zt-180m/README.md). Every parent has the same length and term order as its archived binary counterpart. The binary supports and their individual SHA-256 digests are already versioned in the [earlier seed directory](../../20261228-sk10-sk9-zt-180m/seeds/).

| Bank | Rank | Pairs | Signs | Compressed bytes | Source of signed parents |
|---|---:|---:|---:|---:|---|
| sk9 | 306 | 2,301 | 8,936,081 | 1,002,448 | Selected signed parents from steps 02 and 04 |
| sk10 | 416 | 335 | 1,756,583 | 214,728 | Verified lifts from steps 01 and 03 |

## Restore and verify

From the repository root, give the script a fresh directory under an existing parent. The CPU-only reproduction requires Rust 2024, Bash, GNU coreutils, tar, gzip and xz. The recorded check used rustc 1.99.1 and XZ Utils 5.8.3.

```bash
mkdir -p work
runs/20261229-ab-bank-90m/inputs/restore.sh work/paired-parents
```

For each format, use the `binary/` subdirectory of `work/paired-parents/sk9/` or `work/paired-parents/sk10/` as the F₂ bank, and its sibling `signed/` as the ZT bank. The signed files reuse the binary basenames including the `_f2.scheme.txt` suffix for exact pairing. Their headers specify `# field=ZT`. Each signed header names the original signed file from the earlier campaign.

The script checks [the compressed tables](SHA256SUMS) and the earlier binary manifests. It verifies all F₂ and integer tensor identities using the CPU FMM library, compares each term's unsigned support in all three modes, and checks that every serialized signed scheme reads back identically. Final checks compare the sorted output manifest hashes to [manifests.sha256](manifests.sha256). The original signed harvest directories are unnecessary for restoration.

## Encoding and provenance

Each decompressed table has one row per binary basename in bytewise filename order, followed by a tab and one ASCII bit per nonzero. A one denotes a negative coefficient. For compression, the stream visits terms in stable lexicographic order of the three binary masks, then A, B and C, then each set bit from least to most significant. Decoding writes the signs into the original term slots. The stream retains all coefficient signs including gauge choices. Only scheme metadata is regenerated.

During packing, [signs.rs](signs.rs) looked up the signed filename in each binary input's source header and checked matching copies for agreement. It verified every signed input and checked equality after encoding and decoding. To audit or repack using the original signed directories, run the following Bash commands after restoration. Set `sk9_sources` to the selected sk9 source directory and `sk10_step01` and `sk10_step03` to the respective sk10 harvest lift directories.

```bash
set -euo pipefail
out=work/paired-parents
here=runs/20261229-ab-bank-90m/inputs
"$out/signs" pack "$out/sk9/binary" "$sk9_sources" | xz -T1 -6 > "$out/repacked9.xz"
"$out/signs" pack "$out/sk10/binary" "$sk10_step01" "$sk10_step03" | xz -T1 -6 > "$out/repacked10.xz"
for n in 9 10; do
    cmp <(xz -dc "$out/repacked$n.xz") <(xz -dc "$here/sk$n.signs.xz")
done
```
