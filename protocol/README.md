# Machina Visualis protocol v1

The producer is language-independent. It publishes immutable JSON files; it never
contacts the collector and does not depend on a running source daemon. The source
daemon is a read-only HTTP transport except for acknowledged-file deletion.
The central server owns history and source configuration. Static publication
uses the same definitions, measurements and browser renderer.

## Spool

```text
<spool>/<experiment_id>/
  definitions/00000001.json
  definitions/00000002.json
  pending/<measurement_id>.json
```

Use UTF-8 JSON with unique object keys. Each definition or measurement is at
most 1 MiB, both on disk and when serialized for transport. Give temporary files
a suffix other than .json so the daemon cannot discover them prematurely.
Identifiers match ASCII letters, digits, hyphens and underscores (1–80 chars).
Experiment IDs and measurement IDs must be globally unique in their respective
scopes (UUIDs recommended). Never reuse an ID on restart. The directory ID must
equal the JSON ID. Definition filenames use eight zero-padded decimal digits.
Publish each complete file through a unique temporary file in the same directory,
flush it, then atomic rename without replacing a published file. For power-loss
durability fsync the file before rename and fsync the containing directory after.
Do not append, rewrite, lock, or delete a published measurement. Do not remove
definitions while a run may still be discovered. The producer emits a measurement
at a useful cadence (typically 30 s), not on every hot-loop iteration.
One measurement file can contain multiple dataset rows, e.g. a histogram.
No dependency on a particular language, SDK, database, or daemon process.

## Definitions

A definition is one immutable, versioned JSON document: experiment identity,
title, typed dataset dimensions, widgets, ordered sections and panels.
The JSON Schemas under schemas/ specify wire shape; this document specifies
additional cross-reference and semantic constraints.

* Optional `session` metadata groups new experiments without rewriting archives:
  `{"id":"session-id","title":"ML Engine Evaluation","group_id":"group-id","group_title":"Incumbent screening"}`.
  IDs use the normal identifier rules; titles are nonblank and at most 256 UTF-8 bytes.
  Membership is immutable across definition versions. A missing session means
  unassigned; do not infer one from titles or dates. A group is scoped to its session.
  An optional `planned_trials` integer from 1 to 1000000 declares the total
  number of planned trials across the session, including all groups. It is
  immutable and should be identical in all definitions belonging to that
  session. The browser uses it as the fixed progress denominator; absent the
  field, it uses existing campaign plans or registered trials. The list still
  contains only observed experiments; an idle session is not necessarily finished.
* Versions are positive, monotonically increasing integers. A measurement points
  to its exact definition version. Never replace a definition under the same
  version. A version change may alter layout without changing data.
* Dataset and dimension IDs are unique in their scope. The names
  `__proto__`, `prototype`, and `constructor` are reserved for these IDs. Dataset IDs and dimension
  semantics are immutable across versions; add new IDs if units, meaning, type,
  or history mode change. New dimensions require a new dataset ID in v1.
  Earlier compatible data remains available to a new layout.
* Rows are objects keyed by dimension ID. Every dimension must be present
  (nullable values use JSON null). No undeclared dimensions. All rows are
  validated before acknowledgment.
* Types: time (RFC 3339 UTC), integer (safe JSON integer), number (finite JSON
  number), string, boolean. Numeric bounds are inclusive; null means unknown/
  unbounded. Quantization, when present, is a positive step from origin (default
  zero); tolerate normal float round-off, never silently round data.
  Discrete vs continuous describes the mathematical domain, not an automatic
  interpolation rule. Exact large integers/decimals must use strings; publish
  a separate explicitly approximate numeric dimension for plotting if needed.
  Numeric dimensions accept display-only `precision` (0–15 digits after the
  decimal point) and `notation` (standard or scientific). Neither changes
  validation, stored data or scientific calculations.
* History mode append accumulates rows in timestamp/measurement order; snapshot
  replaces the dataset as a whole when present in a newer measurement, including
  an empty array. Omission is not deletion. Thus distributions, graphs and
  matrices need not accumulate obsolete states. The renderer uses the newest
  snapshot at the selected time cutoff. Order by UTC epoch millisecond,
  then by ASCII measurement ID for ties.
* A chart widget has dataset IDs in its datasets array. The renderer injects
  ECharts dataset objects in this order; series.datasetIndex and encode refer
  to their dimensions. No source data or dataset property inside option.
  ECharts 6.1.0 is the reference version. Native JSON options for the supported dataset-driven series (line, bar, scatter, heatmap, pie, boxplot, candlestick, effectScatter; multiple axes,
  step, log, visualMap, markLine, etc.) are used; no function strings, custom
  renderItem, HTML tooltips, arbitrary URLs or code. The platform owns theme,
  sizing, tooltip safety, zoom controls and responsive layout. Definitions
  are data, never executable code. Bind extra tooltip dimensions using
  series.encode.tooltip. Do not supply tooltip components, dataZoom, media,
  baseOption or options. Use field and reduce only on KPI widgets and option
  only on charts.
* KPI widgets select a dimension of a dataset and a reduction (last/min/max/sum).
  Table widgets display their dataset. Section and panel arrays define order;
  panel columns is the preferred desktop count, reduced responsively.
  Each widget is placed exactly once. A one-widget panel is a standalone chart.
* The platform validates cross-references, type/range/quantization constraints,
  compatibility, chart dataset bindings and supported ECharts options in addition
  to JSON Schema. Do not infer arbitrary units or clamp invalid data.

Check files offline from the workspace before enabling the source. These
commands reject ambiguous JSON, check references and semantics, and report
failure with nonzero exit status. Check filename/ID correspondence separately.

```sh
cargo run --locked -p mv-protocol -- protocol/examples/demo-tensor/{definition,measurement}.json
cargo run --locked -p mv-protocol -- dashboards/demo-tensor/archive.json
```

## Source API (v1)

All routes other than health require a configured bearer token. Use private
networks or TLS for credentials; never expose this destructive ACK API publicly.
The central server is the sole consumer of a spool. Source configuration supplies
the spool path and listener; it is not embedded in experiment files.

| Method and path | Response |
| --- | --- |
| GET /health | 200 when source can access its spool |
| GET /api/v1/experiments | {experiments:[{id,versions:[1,2]}],rejected:0} |
| GET /api/v1/experiments/{id}/definitions/{version} | exact definition |
| GET /api/v1/experiments/{id}/measurements?limit=100 | {measurements:[...],rejected:0,next_after:null} |
| POST /api/v1/experiments/{id}/ack | request {ids:[...]}; response {acknowledged:[...]} |

Limit is 1–1000 candidate names per page, default 100. The response is at
most 16 MiB. The bundled daemon pages at 2 MiB. Continue with `?limit=100&after=<next_after>` whenever next_after
is non-null, **even on an empty page**. This is the last examined measurement
ID, exclusive, in ASCII order. It lives only for this sweep. Each subsequent
poll starts from the beginning, including any late publications. No file
index, persistent cursor or spool metadata is stored.

The source counts invalid names and unreadable, malformed, oversized or
identity-mismatched files in rejected, logs diagnostic details and leaves them
in place. It rejects symlinks, invalid identifiers and path traversal. A GET
never mutates the spool. Inventory reports rejected entries separately.
ACK is idempotent: already absent IDs are acknowledged as absent/removed.
Only exact requested IDs in that experiment's pending directory may be deleted.
A partial failure must not report failed deletions as successful. Return errors
and retry; unknown IDs are harmless because producers never reuse them.

The source may include optional `resources` on a measurement it serves. This
contains `sampled_at` (UTC, no later than `observed_at`), host CPU and RAM
percentages, one-minute load average, used RAM in GiB, and a map of observed
NVIDIA devices with utilization percent and used VRAM in MiB. Missing readings
are null or omitted as allowed by the schema. Producers do not need to
declare resource datasets or widgets. The bundled source takes these readings
from bounded in-memory history and never rewrites the producer's file.

## Collector transaction

Poll registered source URLs independently. Discover definitions first; validate
and persist them. Download bounded batches; validate against the exact definition.
Recheck every version even for a known source. If a version conflicts or is
unavailable, retain its measurements while importing other verified versions.
Validate each measurement independently. Never acknowledge a rejected item.
Commit definitions and measurements to SQLite with UNIQUE(experiment_id,
measurement_id). Retried identical producer payloads are successful. A reused
ID with different producer content is an error that prevents ACK. Source
resource readings are retained from the first successful commit.
Send ACK for committed IDs only after durable SQLite commit
(WAL + synchronous=FULL on local storage). If ACK
is lost, repeat it after deduplication. No source-side deletion before commit.
This is at-least-once delivery with idempotent storage, not exactly-once
transport. Invalid data is retained at the source, surfaced as an error.
Disconnecting a source stops polling but preserves its archive and definitions.
Source URL, credentials and polling state are private runtime configuration.
An offline source is not proof of experiment completion.

## Static archives and browser contract

Archive JSON contains protocol_version, experiment_id, definitions and measurements
as defined by schemas/archive.schema.json. The same object is served by
GET /api/v1/archives/{experiment_id} in a live deployment (optional since_ms and before_ms inclusive UTC epoch-millisecond bounds,
limit 1–10000). A window includes the original predecessor measurement for
each snapshot dataset when available; the renderer omits predecessor append
rows. An unwindowed request is the complete archive, subject to explicit
response limits. With `latest_snapshots=true`, the server returns the original
measurements that own each latest snapshot at the cutoff and all measurements
with active append datasets in the window. Older snapshot-only documents are
available in the full export. The X-MV-Cursor header identifies the latest SQLite arrival in
the read snapshot. Supply its value as after_seq on the next request for new
arrivals, including late observations. Merge by ID and re-sort by observation
time. Reset the cursor and request a full window when broadening the interval.
Definitions are always returned. GET /api/v1/exports/{experiment_id} streams
the entire archive from a consistent read transaction. Discard interrupted or
invalid JSON downloads. Never silently truncate an export. Browser renderer receives the
archive and chooses the latest definition; historic compatible datasets are
collected across versions. Static archives can be exported explicitly, reviewed,
redacted, and published on Pages. Never publish source URLs, tokens, private
metadata, raw logs or private measurements automatically.

## Boundaries

v1 covers finite numeric/categorical/time data, grouped panels, charts, KPI and
tables. Existing bespoke canvas/SVG mathematical figures stay independent.
No message broker, websockets, Python, custom chart DSL, or runtime JS supplied
by the producer. JSON Schemas do not alone guarantee semantic validity.
The fixtures in examples/ are synthetic and normative examples of shape, not
scientific findings. The implementation and deployment status is recorded in
../crates/README.md and ../.homestack/README.md.
