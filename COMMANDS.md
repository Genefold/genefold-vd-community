# COMMANDS.md

CLI reference for the `genefold_vd` binary (0.62.x line). Surface:
`build` / `append` / `ingest` / `remove` / `query` / `run` / `list` / `verify` / `gc`.
Commands below use the shared calibrated dataset from `tests/data/` and the
hyperparameters the test suite builds it with. They are the canonical versions
exercised by the persistence protocol (AGENTS.md).

Logs go to stderr; stdout is machine-readable (plain or `--json`).
Python snippets use [`uv`](https://docs.astral.sh/uv/) (`uv run --with pyarrow`).

## Exit codes

| rc | meaning |
|----|---------|
| 0  | success (including typed no-ops: re-flag, vacuum with nothing to compact) |
| 1  | generic failure (build/append/ingest/remove/query/run/list/gc storage errors; append-lock contention) |
| 2  | usage error (clap) |
| 3  | DB or dataset missing (`no metadata exists` / unknown `--dataset`) |
| 4  | DB corrupt or partial (P6b: artifact missing, shape mismatch, unreadable metadata with no sibling) |
| 5  | query completed but returned no results |

## Dataset

`tests/data/eigenmaps_controlled.parquet` — 1000 items x 128 dims, 3 orthonormal
clusters of increasing sparsity (dense, medium, sparse), wide `col_0..col_127`
layout, unit-norm rows (pyarrowspace-calibrated, seed 11; see tests/data/README.md).

## Build

```sh
# Canonical build with the tests/data-calibrated hyperparameters
genefold_vd build \
  --data-path tests/data/eigenmaps_controlled.parquet \
  --out-dir ./db \
  --name genefold_vd \
  --eps 0.5 --sigma 0.5 --k 12 --topk 3 --p 2.0 \
  --tau-mode median \
  --clustering-seed 3407 --deterministic \
  --recompute-strategy "ratio 0.1"   # persisted for later appends (#37): ratio <f> / count <n> / manual
```

Note (arrowspace 0.30, #167): the CLI defaults remain calibrated to the
0.5-4.0 eps regime — `eps=0.5`, `k=12`, `topk=min(k,6)` — so a no-flag build
of this unit-norm fixture is healthy. Before 0.28 the default `eps=1e-3` only
produced a connected graph because of a scrambled DenseMatrix buffer; on the
corrected layout it collapses the bootstrap graph to adjacency nnz=0 and every
lambda degenerates (the Lance writer then rejects the empty collection). For
pyarrowspace parity pin `eps=0.5 sigma=0.5 k=12 topk=3` explicitly. Other
defaults: p=2.0, tau-mode=median, normalise=false, seed unset.

Notes:

- Builder pins (#33-A): sampling is pinned to 1.0 (full dataset; the upstream
  default `Simple(0.6)` subsamples) and dims reduction is pinned off —
  `--reduce-dim` / `--rp-eps` parse but are inert.
- Build writes `<out-dir>/<name>_<uuid>_metadata.json` plus the four artifacts:
  `rawinput`, `adjacency`, `laplacian`, `lambdas` (lance).
- Storage layout (#46, 0.61+): artifacts are genegraph-storage **named
  collections** written registry-free — `rawinput` is a vector-space
  collection linked to its graph (`properties.graph = "laplacian"`,
  RFC #81-P4), `adjacency`/`laplacian` are edge-list graph collections with
  schema-declared f64 weights (bit-exact CSR round-trips; adjacency saves
  assert the kernel's (0, 1] weight range, #51), and `lambdas` is a
  kind-stamped scalar collection. The metadata JSON stays the single commit
  pointer (artifacts first, metadata LAST). Pre-0.61 DBs fail typed on graph
  reads (strict read, #108) — **rebuild required**.

## Append records (#33)

```sh
# Append new records (same feature count) to a built DB. Each new row gets a
# λτ computed against the current Laplacian and is immediately queryable.
genefold_vd append \
  --db ./db \
  --data-path ./new-records.parquet

# Flags
genefold_vd append --db ./db --data-path ./new.parquet \
  --recompute-strategy "count 100"  # per-invocation strategy override (#37)
  --recompute                       # force a full rebuild after appending
  --recompute-ratio 0.1             # legacy: recompute when pending >= ceil(ratio * committed) (default 0.1)
  --allow-degenerate                # store rows whose λτ ~0 instead of failing
  --dataset <name_id>               # explicit dataset when the dir holds several
```

Recompute strategies (#37):

- `ratio <f>` (default `0.1`): recompute when `pending >= ceil(f * committed)`.
- `count <n>`: recompute when `pending >= n` (absolute threshold).
- `manual`: never auto-recompute; only `--recompute` triggers.

The strategy is chosen at **build time** (`build --recompute-strategy <s>`,
default `ratio 0.1`) and persisted in the metadata; every later `append`
consults it. `append --recompute-strategy <s>` overrides the persisted
strategy for that invocation; `--recompute` forces a rebuild regardless of
strategy (`--force-recompute` is the legacy alias). The legacy
`--recompute-ratio` flag still overrides when it differs from its default.

Behaviour:

- **Transactional generations** (#93, RFC #81-P5): every append mints the
  next immutable generation `{dataset}__g{N+1}` and commits it by atomically
  publishing the generation's metadata file — the single commit pointer. A
  pre-commit crash leaves the previous generation fully queryable and the
  orphan invisible; re-running the same `append` sweeps the orphan and
  applies the batch exactly once. GC keeps the last two committed
  generations; the unsuffixed legacy build set is gen 0.
- **Below the gate** the graph artifacts are copied unchanged into the new
  generation; only `rawinput` + `lambdas` are recomputed (λτ per new row).
- **At the gate** (or with `--recompute`) the full dataset
  (old+new rows) is rebuilt with the persisted builder config + pins: the
  feature graph, the spectrum, and the λτ normalisation stats are refreshed
  from the larger corpus, and the pending counter resets.
- Row indices are stable until the next recompute; discovery resolves the
  highest generation per logical dataset (immune to `created_at` skew).
- **Cross-process lock (P7)**: the whole read-modify-write runs under an
  advisory flock on `{logical}_metadata.lock`. Two racing appends never mix:
  at least one commits, any loser fails **fast** (rc 1, `another append is
  in flight: lock ... is held`). `remove`/`--compact` contend on the same
  lock, so an append and a remove also exclude each other.
- **Tombstones (#remove-records)**: appends carry flagged rows forward
  (they stay filtered); appended rows land at the next free index — the
  live row count after a compaction (#50).

Output:

```text
added 10 records to m33_38d4d5ed: nrows 1010, pending 10 (recompute at 100)
added 100 records to m33_38d4d5ed: nrows 1110 — spectrum recomputed (#1)
```

## Ingest records (#52)

```sh
# Bulk-store records from a file without choosing the verb up front.
# An empty --db directory bootstraps the canonical build; an existing
# dataset appends through the transactional generation protocol.
genefold_vd ingest --vectors ./records.parquet --db ./db --name mydata \
  --eps 0.5 --k 12 --topk 3 --clustering-seed 3407 --deterministic

# Flags
genefold_vd ingest --vectors ./more.parquet --db ./db \
  --recompute-strategy "count 100"  # strategy override (append) / persisted (bootstrap) (#37)
  --recompute                       # force a full rebuild after appending
  --recompute-ratio 0.1             # legacy: append gate (default 0.1)
  --allow-degenerate                # store rows whose λτ ~0 instead of failing
  --dataset <name_id>               # explicit dataset when the dir holds several
  --create-only                     # fail instead of appending to an existing dataset
  --append-only                     # fail instead of bootstrapping an empty directory
```

Behaviour:

- **Bootstrap**: no dataset exists under `--db` → the canonical build over
  the file (builder pins #33-A apply; `--name` is the logical dataset name,
  the build knobs `--eps/--k/--topk/--p/--sigma/--normalise/--tau-mode/
  --clustering-seed/--deterministic` pass through).
- **Append**: a dataset exists (latest, or `--dataset <id>` selected) →
  every record goes through the existing transactional append RMW — λτ vs
  the current Laplacian, recompute gate, artifacts-first commit pointer,
  `{logical}_metadata.lock`, GC keep-2. Tombstones are carried forward;
  after `remove --compact` (#50) appended rows land at the live count.
- **Guards**: `--create-only` refuses an existing dataset, `--append-only`
  refuses an empty directory — both typed errors rc 1, nothing minted.
- Typed errors are reused wholesale (rc 1): empty file (`no records in
  ...`), feature-count mismatch, degenerate λτ, lock contention. A corrupt
  directory (unreadable metadata with no sibling) stays rc 4 — it is never
  silently bootstrapped over.

Output:

```text
ingested 150 records: bootstrapped dataset mydata_<uuid> (150 rows)
ingested 10 records into mydata_<uuid>__g1: nrows 160 (generation 1)
```

## Remove records (#remove-records, #50)

```sh
# Soft delete (default): flag rows out of the search space. `--rows` takes
# comma-separated 0-based indices and inclusive ranges, resolved against the
# current generation's row order.
genefold_vd remove --db ./db --rows 3,7,10-12
# flagged 5 records removed on <dataset>__g1: 5 of 1000 rows tombstoned
#   (generation 1)

# Physical compaction (#50, hard delete): rebuild the spectrum over live
# rows only — the exact machinery of the gate-tripped append recompute.
genefold_vd remove --db ./db --rows 3,7 --compact  # flag + compact at once
genefold_vd remove --db ./db --compact             # vacuum existing tombstones
# compacted 5 tombstoned rows out of 1000: 995 live rows renumbered on
#   <dataset>__g2 (generation 2)
```

Behaviour:

- **Soft delete** mints a generation whose metadata carries the extended
  tombstone list; the four artifacts are copied unchanged. The query path
  filters flagged indices (a flagged row never occupies a result slot a
  live row could fill), tombstones persist across spawns and are carried
  forward by later appends. All rows tombstoned in a lambda window → the
  query answers empty (rc 5), never flagged rows.
- **Compaction** mints a generation holding **live rows only**: `removed`
  resets to empty (physically gone), `appended_since_recompute = 0`,
  `recompute_count += 1`. Commit protocol, lock and GC keep-2 are identical
  to append — the pre-compaction generation stays queryable by gen-qualified
  `--dataset <id>` (rollback-able).
- **Renumbering contract (#50)**: after compaction old row `j` becomes
  `j − (tombstoned rows below it)`; consumers holding external index
  references must treat compacted generations as re-identified. A live row's
  OLD vector self-hits at its NEW index.
- Typed outcomes: malformed/out-of-bounds specs fail rc 1 without minting
  (`--rows out of bounds: [..] (index has <nrows> rows, 0-based)`);
  re-flagging already-flagged rows is a typed no-op rc 0 with no generation
  (`no new records to flag: ...`); `--compact` with no tombstones anywhere is
  a typed no-op rc 0 (`nothing to compact: no tombstones on ...`); an
  all-tombstoned compaction fails rc 1 (`compaction would leave 0 live
  rows ...`), mirroring the nnz=0 rejection.

## list / verify

```sh
# Enumerate datasets in a directory (deterministic order)
genefold_vd list ./db

# Protocol invariants as a command: every artifact exists and loads (P6b),
# and hashing artifacts before/after the reads proves reads never mutate (P5).
genefold_vd verify ./db
genefold_vd verify ./db --dataset <name_id>
```

Expected verify output (rc 0):

```text
verified genefold_81f1aade21b74352a9d4f8fde9a4d485: 4/4 artifacts OK, hashes stable
  lambdas    OK [len=1000] sha256=de7970f37febbf75
  laplacian  OK [128x128 nnz=740] sha256=6a50d1e1ac9c6508
  adjacency  OK [128x128 nnz=612] sha256=359dd1ecec60b404
  rawinput   OK [1000x128] sha256=b098f83ddeaaddda
```

A partial DB (artifact moved aside, P6b emulation) fails with rc 4 and a detail
naming the missing artifact.

## gc (orphan sweep)

```sh
# Report artifact stems with no metadata for the stem or its logical dataset
genefold_vd gc ./db --dry-run

# Delete them (lance artifact dirs only; metadata files are never touched)
genefold_vd gc ./db
```

`gc` removes the residue of crashed builds: `{stem}_{rawinput,adjacency,laplacian,lambdas}.lance`
groups whose dataset id never committed a metadata file. A directory with no
committed dataset at all (failed first build) is scanned as well: recognized
orphan sets are swept, and a note reports that nothing live remains.
`MissingDb` (rc 3) is reserved for a missing or empty directory. It is
conservative by design — committed datasets are never removed, and the
uncommitted staging of a *live* logical dataset (a concurrent append's
`{dataset}__g{N+1}`) is left to the next `append`'s own transactional sweep
(#93). Do not run `gc` while a build is writing into the same directory.

## Multi-dataset directories

Heals (P6b) and repeated builds leave more than one dataset in one `--out-dir`.
Resolution is deterministic: without a selector the **newest** dataset wins
(tie-break by name_id) and a warning lists every candidate. Use:

```sh
genefold_vd list ./db                                  # see what's there
genefold_vd query --db ./db --dataset <name_id> ...    # be explicit
```

`--dataset` is accepted by `query`, `run`, `verify`, `append` and `remove`.
A **gen-qualified** id (`<dataset>__g<N>`) pins that exact committed
generation (e.g. to query a pre-compaction state); a logical name rides its
newest generation.

## Query (P1 — spawn & query, fresh process)

```sh
# Extract a query vector (row 0 of the fixture) as JSON.
# Handles both the `vector` FixedSizeList layout and the wide col_* layout.
uv run --with pyarrow python - << 'PY'
import pyarrow.parquet as pq, json
t = pq.read_table('tests/data/eigenmaps_controlled.parquet')
if 'vector' in t.column_names:
    row0 = t.column('vector').to_pylist()[0]
else:
    row0 = [t.column(f'col_{i}').to_pylist()[0] for i in range(t.num_columns)]
json.dump(row0, open('query.json', 'w'))
PY

# Query the built DB. Top-k goes to stdout; expect `index=0, score=1.000000`
# for a row-0 self query.
genefold_vd query --db ./db \
  --query-vec "$(cat query.json)" --tau 0.9
```

Output (plain):

```text
Top result: index=0, score=1.000000
  rank 2: index=42, score=0.919238
  rank 3: index=7, score=0.904411
```

- `--tau` blends cosine vs lambda-tau proximity (default 0.62); `--tau 1` recovers
  pure cosine. `--alpha` still parses as an alias (arrowspace's Rust API names the
  same weight "alpha"). Tau must be finite and within `[0, 1]` — the blend is
  convex; outside that interval every surface (CLI, REPL, library, server)
  answers the typed `tau must be finite and within [0, 1]` error.
- `--db` names the DB directory; `--data-path` still parses as an alias.
- `--json` emits `{"dataset":..., "n":..., "took_ms":..., "results":[{"index":...,"score":...}]}`.
- `--check` validates the DB (spawn + artifacts, no scoring) — CI-friendly: rc 0 ok, rc 3 missing, rc 4 partial.
- `--banded` uses the banded exact search (#57-B prototype): rows are walked
  outward from the query lambda and only the λ-band is scored. The top-k
  equals the scan bit-for-bit (strict stop on the score bound); worst case
  is the full scan. The scan stays the default.
- Empty result sets exit rc 5 (`NoResults`).
- P2: run the same query in a second fresh process — the output must be byte-identical.

## Interactive reload (P3)

```sh
printf 'adjacency\nlaplacian\nlambdas\ninfo\nexit\n' \
  | genefold_vd run --db ./db --mode interactive 2>/dev/null
```

Expect (no `Error:` lines) the true persisted shapes and a lambda count equal
to `nrows`. For this fixture the graphs persist as the 128 x 128 feature graph:

```text
Adjacency matrix: 128 x 128, nnz = 612
Laplacian matrix: 128 x 128, nnz = 740
Loaded 1000 eigenvalues
```

REPL commands: `info`, `adjacency`, `laplacian`, `lambdas`, `files`, `stats`,
`query <json-array> [tau]`, `help`, `exit`. The REPL `query` prints the same
plain top-k block as the CLI — repeated queries in one process reuse the
loaded artifacts and the per-instance Laplacian cache (#57-A/C):

```sh
printf 'query %s 0.7\nquery %s 0.7\nexit\n' "$(cat query.json)" "$(cat query.json)" \
  | genefold_vd run --db ./db --mode interactive 2>/dev/null
```

Both blocks must match the P1 output byte-identically (protocol P1b).
Server mode (`--mode server`) runs the event loop for the instance lifetime
and answers commands (including `DBCommand::Query`) through the in-process
`ServerHandle`; it stops on Ctrl+C or a `Shutdown` command. For external
clients use the `server` subpackage binary — `genefold-vd-server --db
./db --port 8080` — a TCP newline-JSON transport over the same dispatch
(README "Server" section).

## Artifact immutability (P5)

`genefold_vd verify ./db` automates the invariant (loads every artifact, hashes
before/after, exits non-zero on drift). The manual equivalent:

```sh
find ./db -type f -not -name '*_metadata.json' | sort \
  | xargs shasum -a 256 > /tmp/before.sha
shasum -a 256 ./db/*_metadata.json >> /tmp/before.sha

# ... run a query ...

find ./db -type f -not -name '*_metadata.json' | sort \
  | xargs shasum -a 256 | shasum -c /tmp/before.sha
shasum -a 256 ./db/*_metadata.json
```

Every line must print `OK` (no `FAILED`, no re-created files).

## Process drop (P6a — kill a serving instance)

```sh
printf 'adjacency\nlambdas\n' | genefold_vd run --db ./db --mode interactive &
RUN_PID=$!
sleep 0.2
kill -9 $RUN_PID                 # no graceful shutdown
wait $RUN_PID 2>/dev/null
```

Afterwards: `genefold_vd verify ./db` still passes, a fresh query returns the P1
top result byte-identical, and a new `run` session re-establishes.

## Crash & damage recovery (P6b, P8)

Since the #45 seed-order flip the commit pointer lands **last**: a builder
crash can only leave nothing, or artifacts WITHOUT metadata — an invisible
orphan discovery cannot resolve (never a partial dataset that steals
resolution). Emulate and recover:

```sh
mv ./db/<id>_metadata.json /tmp/meta.bak       # orphan state (crashed build)
genefold_vd query --db ./db --query-vec "$(cat query.json)" --tau 0.9
#   rc 3 — database missing: no metadata exists
genefold_vd gc ./db                            # sweeps the orphaned set
genefold_vd build --data-path tests/data/eigenmaps_controlled.parquet \
  --out-dir ./db --name genefold_vd \
  --eps 0.5 --sigma 0.5 --k 12 --topk 3 --p 2.0 \
  --tau-mode median \
  --clustering-seed 3407 --deterministic       # heal: new dataset id minted
genefold_vd query --db ./db --query-vec "$(cat query.json)" --tau 0.9
#   same P1 top result as before the crash
```

A *committed* DB that is genuinely corrupt (external damage: metadata
present, an artifact missing) stays rc 4 — typed, never a panic:

```sh
mv ./db/<id>_lambdas.lance /tmp/lambdas.lance.bak
genefold_vd verify ./db
#   rc 4 — Error: database corrupt: ... Failed to load lambdas ...
```

**Discovery tolerance (P8)**: metadata that tears or vanishes between
listing and reading (a GC window, a concurrent rewrite) is skipped when a
sibling generation of the same logical dataset is readable — the query
still answers rc 0 and warns on stderr (`skipping unreadable metadata ...
superseded`). rc 4 is reserved for unreadable metadata with **no** sibling
(`unreadable metadata at ...`).

## Full basic test

End-to-end walk of the protocol against the shared fixture
(`tests/data/eigenmaps_controlled.parquet`, 1000 x 128, calibrated params
`eps=0.5 sigma=0.5 k=12 topk=3`). Every step must pass before the DB is
considered releasable.

```sh
set -e
INPUT=tests/data/eigenmaps_controlled.parquet
DB=./db-check
NAME=basic_check

# 1. Build with the calibrated hyperparameters (seed 3407)
genefold_vd build --data-path "$INPUT" --out-dir "$DB" \
  --name "$NAME" \
  --eps 0.5 --sigma 0.5 --k 12 --topk 3 --p 2.0 \
  --tau-mode median \
  --clustering-seed 3407 --deterministic

# 2. Extract the query vector (row 0; wide col_* layout)
uv run --with pyarrow python - << 'PY'
import pyarrow.parquet as pq, json
t = pq.read_table('tests/data/eigenmaps_controlled.parquet')
row0 = [t.column(f'col_{i}').to_pylist()[0] for i in range(t.num_columns)]
json.dump(row0, open('/tmp/query.json', 'w'))
PY

# 3. P1 — fresh-process query on stdout: expect `Top result: index=0, score=1.000000`
genefold_vd query --db "$DB" --query-vec "$(cat /tmp/query.json)" --tau 0.9 2>/dev/null

# 4. P2 — repeat in a second fresh process: byte-identical output
genefold_vd query --db "$DB" --query-vec "$(cat /tmp/query.json)" --tau 0.9 2>/dev/null

# 5. list + verify — datasets enumerated; 4/4 artifacts OK, hashes stable
genefold_vd list "$DB" 2>/dev/null
genefold_vd verify "$DB" 2>/dev/null

# 6. P3 — reload artifacts interactively (true persisted shapes + eigenvalue count)
printf 'adjacency\nlaplacian\nlambdas\ninfo\nexit\n' \
  | genefold_vd run --db "$DB" --mode interactive 2>/dev/null | grep -E 'matrix|eigenvalues'

# 7. P5 — reads never mutate (verify again after the read workload)
genefold_vd query --db "$DB" --check 2>/dev/null
genefold_vd verify "$DB" 2>/dev/null | head -1

# 8. Append 10 rows below the gate (1000 -> 1010, threshold 100): the added
#    rows must be queryable immediately from a fresh process.
uv run --with pyarrow python - << 'PY'
import pyarrow.parquet as pq, pyarrow as pa, json
t = pq.read_table('tests/data/eigenmaps_controlled.parquet')
cols = {f'col_{i}': [t.column(f'col_{i}').to_pylist()[900+j] + 0.01*(j+1) for j in range(10)] for i in range(128)}
pq.write_table(pa.table(cols), '/tmp/append.parquet')
json.dump([cols[f'col_{i}'][0] for i in range(128)], open('/tmp/append_q.json', 'w'))
PY
genefold_vd append --db "$DB" --data-path /tmp/append.parquet 2>/dev/null
genefold_vd query --db "$DB" --query-vec "$(cat /tmp/append_q.json)" --tau 0.9 2>/dev/null
# expect: `Top result: index=1000, score=1.000000`

# 9. P9 — soft delete: flagged rows never occupy a result slot
uv run --with pyarrow python - << 'PY'
import pyarrow.parquet as pq, json
t = pq.read_table('tests/data/eigenmaps_controlled.parquet')
for tag, i in [('q3', 3), ('q4', 4)]:
    row = t.take([i]).to_pylist()[0]
    json.dump([row[f'col_{c}'] for c in range(128)], open(f'/tmp/{tag}.json', 'w'))
PY
genefold_vd remove --db "$DB" --rows 3,7,10-12 2>/dev/null
# expect: "flagged 5 records removed on <id>: 5 of <nrows> rows tombstoned"
genefold_vd query --db "$DB" --query-vec "$(cat /tmp/q3.json)" --tau 0.9 2>/dev/null
# expect: rc 0 and row 3 ABSENT from the top-k (it was a 1.000000 self-hit
#         before flagging)

# 10. P9c — compaction (#50): live rows only, indices renumbered
genefold_vd remove --db "$DB" --compact 2>/dev/null
# expect: "compacted 5 tombstoned rows out of <nrows>: <nrows-5> live rows
#          renumbered on <id> (generation <N+1>)"
genefold_vd query --db "$DB" --query-vec "$(cat /tmp/q4.json)" --tau 0.9 2>/dev/null | head -1
# expect: `Top result: index=3, score=1.000000` — old row 4 (one tombstoned
#         row below it) self-hits at its NEW index
genefold_vd verify "$DB" 2>/dev/null | head -1
genefold_vd remove --db "$DB" --compact 2>/dev/null
# expect: "nothing to compact: no tombstones on ..." (rc 0, no generation)

echo "basic test complete"
```

Passing criteria: steps 3 and 4 print `Top result: index=0, score=1.000000`
identically, step 5 reports `4/4 artifacts OK, hashes stable`, step 6 reports
the persisted graph shapes (for this fixture `128 x 128`, stored as f64
edge-list collections) and `Loaded <nrows> eigenvalues`, step 7 exits 0
after the read workload, step 8 shows the appended row (index 1000) ranking
first with `score=1.000000`, step 9 keeps flagged rows out of every result
slot, and step 10 proves the compaction contract: a live row's OLD vector
self-hits at its NEW (renumbered) index and the recompaction is a typed
no-op.
