---
name: experiment-telemetry
description: Instrument scientific or engineering experiments for Machina Visualis using immutable versioned JSON definitions, ECharts options, and atomic per-measurement files. Use when asked to add live telemetry or publish a static experiment dashboard.
---

# Experiment telemetry

Read the canonical [protocol](../../protocol/README.md), its
[schemas](../../protocol/schemas/) and the three [examples](../../protocol/examples/).
If using a skill installed outside the repository, obtain those exact versioned
files from https://github.com/hipotures/machina-visualis before implementation.
Do not guess a protocol or invent fields.

## Workflow

1. Understand the experiment, its objective, baseline, meaningful progress and
   diagnostics. Choose useful measurements; avoid vanity metrics. Preserve the
   original experiment, correctness checks and scientific evidence.
2. Determine the producer's existing language and hot path. Instrument there
   without adding another dashboard, runtime framework, database or HTTP client.
   Use native file and JSON facilities in the existing language. Do not introduce
   Python into a non-Python project. Keep the cost out of critical loops.
3. Generate an experiment ID and version 1 definition. Choose stable dataset and
   dimension IDs, exact units, types, domains, bounds and quantization when known.
   Do not invent bounds. Use exact strings plus an explicitly approximate view
   dimension for large integers/high precision values. Decide append vs snapshot.
4. Define panels and widgets in the definition. Use standard ECharts 6.1.0
   option JSON, not a bespoke visualization language. Map every series with
   datasetIndex and encode. Use independent axes for unlike units, proper
   ranges, log axes only for positive values, step only for state-like metrics,
   and null gaps rather than fabricated zeroes. Layout expresses grouping and
   preferred column counts; Machina Visualis owns CSS, colors and responsiveness.
   No HTML, inline scripts, custom renderItem, remote images, or formatter code.
5. Publish the immutable definition before any measurement referring to it.
   Emit one immutable JSON file per measurement, typically every 30 seconds.
   Use atomic same-directory temporary file + rename, flush and sync as required
   by the protocol. Preserve IDs across retries; use fresh IDs across runs.
   Never append or update an existing measurement, call ACK, or delete pending
   files. Source daemon handles delivery; the producer never needs networking.
6. Emit terminal status in a final measurement on normal completion/failure
   when possible. A killed process may leave no final measurement; do not
   fabricate one. Version the definition when adding widgets/datasets; preserve
   existing dataset semantics. Validate every generated file against the
   protocol and check the static viewer with a small deterministic fixture.
7. For integration, use an operator-configured spool root, not a hardcoded home
   path. Run source and central services separately. Report emitted file paths,
   representative definitions, units, cadence, overhead, tests and remaining
   limitations. Follow the repository's commit/push workflow.

## What not to build

Do not build a dedicated dashboard, use JSONL offsets/locks, install Trackio,
introduce Vega-Lite, add a bespoke server to the experiment, change the existing
solver architecture just for telemetry, or auto-publish private data.

## Acceptance

- Definition and measurement examples satisfy schema and semantic constraints.
- UI uses meaningful axes, grouping and units, including discrete/log cases.
- A stopped collector does not stop computation; files remain pending.
- A restart creates no reused measurement IDs or rewritten definitions.
- Existing correctness checks still pass; telemetry overhead is measured.
- No secrets or private source addresses in published definitions.

## From a solver to a definition

Start with the exact question, unit, sampling population and success condition.
For example, measure the best *verified* objective separately from candidates
explored, rejection reasons and a rate per elapsed second. Record configuration
and seed in a small snapshot table. Distinguish cumulative work from rates and
wall time from CPU time. Explain denominators and window sizes in widget titles
or descriptions. Emit null when a sample is unavailable or a denominator is
zero and declare that dimension nullable. A blank sample between intervals
makes an outage visible in a line. Keep raw scientific evidence independently.

When a metric attributes work to earlier time buckets only after jobs finish,
its newest buckets may still be missing work from in-flight jobs. Publish
those buckets as null until the producer can settle them, using a long enough
lookback to account for late completions. Recompute the unsettled tail with
snapshot measurements. Keep directly measured live signals in separate series
and describe the lag on the chart.

Copy the nearest complete definition from the examples. Assign a unique
experiment ID per independent run or target. Keep the same ID when resuming
that run. For each dataset specify the following.

- Use append mode for independent observations, including timestamped events.
  Always include a UTC time dimension for time plots. The measurement's
  observed_at orders samples but does not inject a row dimension.
- Use snapshot mode for the full latest set of bins, branches, features or
  islands. Omitting that dataset retains it. Sending an empty array clears it.
- A row has exactly one value per dimension. Use integer through ±9007199254740991,
  number for finite approximate values, string for exact decimals or unbounded
  integers. Include explicit labels and units. For a quantity recorded in
  multiples of 0.05, declare quantization 0.05 and the actual origin. Precision
  changes only displayed digits. Use scientific notation for small residuals.
- On resume, compare the definition with the existing version. Reuse an identical
  one. For a layout or series change publish the next numbered definition first,
  then point new measurements at that version. Use new dataset IDs for changed
  dimensions, even for an added column. Retain all earlier definitions.

A widget references one or more datasets in a fixed order. Bind each native
ECharts series with encode by dimension ID and datasetIndex (zero by default).
Use a category axis for ordered bins and supply them sorted. Use a value axis
with minInterval 1 for integer ticks, a positive log domain for magnitudes,
step end for held state, and markLine on the series bound to the relevant axis
for a fixed target. Add yAxisIndex and an explicit right position for independent
units, then an offset for a third axis. Use encode.tooltip for extra fields.
For a changing target or baseline emit another dataset and series. Never
rewrite a definition per sample. For an event stream use an append table
or a sparse scatter series, keeping event labels in tooltip dimensions.

Group related widgets in a panel with columns 1–4, place a standalone chart
alone and order the panels inside a section. Reference every widget exactly
once. Keep titles short and axis names distinct. Put the objective, bottleneck
and latest status before drill-down diagnostics. Use latest-value KPI widgets
for counters. Sum only additive interval amounts. Reductions apply to the
viewed rows, so publish lifetime totals explicitly.

## Integration and verification

At a checkpoint, copy counters cheaply after correctness checks, then release
solver resources before writing. Use elapsed monotonic time for rate calculations
and cadence. Use actual UTC observations for timestamps, including the final
status. Keep file generation off the hot path. Bound queued work and report
backpressure and disk failures. Benchmark the same representative input with
telemetry enabled and disabled, comparing solver results, elapsed time, bytes
and peak pending file count. Monitor free spool space through long outages.

Use a trusted private spool and a non-JSON temporary suffix. Validate against
the exact version before publication. Use a no-replace rename primitive such
as Linux renameat2 with RENAME_NOREPLACE, sync file and directory, and treat
collisions as errors. Use a fresh UUID per sample, including after restarts.
Preserve the exact ID and payload if retrying a failed publication. A successful
rename transfers ownership to the source even if the file disappears immediately.
Keep each document within 1 MiB. Never split one snapshot across measurements.

Run this example on Linux from the Machina Visualis workspace with jq and
coreutils. It uses synthetic checkpoint times, a fresh experiment and an empty
spool. The [complete publisher](publish-example.sh) validates each file, builds
the directory tree and exercises the same publication sequence as a producer.
Port that sequence into the experiment's language.

```bash
set -euo pipefail
cargo build --locked -p mv-protocol -p mv-source
sandbox=$(mktemp -d)
export MV_SPOOL="$sandbox/spool"
mkdir "$MV_SPOOL"
run=$(bash skills/experiment-telemetry/publish-example.sh)
target/debug/mv-protocol "$run/definitions/00000001.json" "$run"/pending/*.json
jq -s '{protocol_version:1,experiment_id:.[0].experiment_id,
        definitions:[.[0]],measurements:.[1:]}' \
  "$run/definitions/00000001.json" "$run"/pending/*.json > "$sandbox/archive.json"
target/debug/mv-protocol "$sandbox/archive.json"
node scripts/check-renderer.mjs
```

For a private preview copy only dashboards/index.html, dashboards/gallery.js,
renderer and vendor/the-mechanics into a temporary site preserving paths.
Put the synthetic archive at dashboards/test/archive.json there. Run
`bash scripts/catalog.sh "$site/dashboards"` with site set to that temporary
root. Serve only that directory on loopback with an available static server.
Open /dashboards/ in Light, Dark and Coffee at desktop and phone widths.
Inspect real values against the fixture, including gaps, precise strings,
tooltips, zoom, labels and table scrolling.

For an existing source, obtain its MV_SPOOL and producer write permissions
from the operator. Publish beneath that root. The daemon discovers new
experiment directories automatically. Never start a second consumer. For a
new isolated test daemon use the existing mv-source executable with MV_SPOOL,
MV_SOURCE_BIND (default 127.0.0.1:8790) and a private MV_SOURCE_TOKEN
(32–256 printable non-space ASCII characters, e.g. generated by openssl rand
-hex 32). Use a protected service environment. Register the reachable base URL
and matching token once in the central Sources form. Keep tokens out of
experiment processes, definitions, shell history, URLs and logs. Verify source
health, central sample counts, empty pending after successful delivery, and
that a malformed sample is reported and retained while a valid neighbor arrives.
Use the isolated repository smoke and recovery scripts for destructive tests.

See [reference coverage](references.md) for mappings from both research
dashboards to these same files and widgets.
