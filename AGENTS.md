# GeneFold-VD Community

Spectral vector datastore: dispersion models for search and graph analysis.
Eigen-only since the 0.26 line (energy pipeline removed; energy lives in arrowspace).

## Repository boundary

This repository contains the Apache-2.0 ArrowSpace database.
Keep private research, unpublished implementation details, credentials and
internal reports out of its files, history and pull requests.
Historical issue numbers in the imported code refer to earlier development.

## Build & verify

- `cargo test --workspace --release` — full suite (two crates: lib +
  `server`); always run tests with the `--release` flag (debug builds of
  the lance stack are slow); run full suite only at the end; most of the
  time run a subset of test cases.
- `cargo clippy --workspace --all-targets -- -D warnings` — must be clean
  before every commit.
- `cargo fmt` — run before committing.
- Use `uv` for Python work and one `.venv` at the repository root.
- Do not use perl: use `uv run python`, `sed`, `awk` and plain bash commands.

## Testing rules

- TDD strict: failing test first, including reproduction tests for every bug fix.
- Random seed **3407** for NEW tests; legacy fixtures keep 42/9999/123.
- Test dirs: `crate::tests::tmp_dir()` returns `tempfile::TempDir` — hold the guard
  for the whole test; never let it drop while a DB handle points inside.
- Tests are DAMP over DRY: each test reads as a standalone specification.

## Persistence protocol

Run these checks before any release and after any storage/query/runner
change. They exercise the full database lifecycle against a real build
(not just in-process tests): build -> spawn/query -> reload -> shut down
-> restart -> verify artifacts are immutable. A DB that does not survive
this protocol is not releasable.

Platform policy (#59): the system is POSIX-based. The cross-process
artifact lock (flock) that makes the minting flows
(append/remove/compact/ingest/gc) transactional exists only on POSIX —
**Windows is not supported**. Lock-dependent tests stay `#[cfg(unix)]`
unless a support decision explicitly adopts the upstream `LockFileEx`
route (tuned-org-uk/genegraph-storage#124). Completeness rule: a POSIX-
only test is one whose execution can reach `cmd_append` or `cmd_remove`
(directly, through the ingest append mode, or through the binary in the
process harness); every such test carries the gate and never runs on
Windows. Pre-lock fast-fail paths (clap parsing, discovery probe errors)
stay cross-platform. Audit by grepping test bodies for the two mutator
entry points. Windows CI runs basic checks only (fmt, build, tests) to
keep the tree compiling. Clippy and platform-sensitive lint checks run on
Linux. macOS is not a deployment target and does not run in CI.
Release notes, docs, and issue bodies must state
non-support plainly, never "deferred".

Builder pins (#33-A): every build and every recompute uses sampling 1.0
(`Simple(1.0)`) and dims reduction off (`with_dims_reduction(false, None)`);
the `--reduce-dim`/`--rp-eps` flags are inert.

Append (`genefold_vd append`, #33) is transactional via artifact generations
(#93, RFC #81-P5): every append mints the next immutable generation
`{dataset}__g{N+1}` and commits it by atomically publishing the generation's
metadata file — the single commit pointer (duva-style segmented log + commit
index). A pre-commit crash leaves the previous generation fully queryable and
the orphan invisible to discovery; re-running the same `append` sweeps the
orphan and applies the batch exactly once. GC keeps the last two committed
generations; the unsuffixed legacy build set counts as generation 0 and is
swept when it leaves the window. Below the recompute gate the graph artifacts
are copied unchanged into the new generation; at the gate the whole spectrum
rebuilds from old+new rows with the persisted builder config. The recompute
gate is a build-time-persisted strategy (#37): `ratio <f>` (default 0.1),
`count <n>`, or `manual`; `append --recompute-strategy <s>` overrides per
invocation and `append --recompute` forces a rebuild regardless of strategy
(`--force-recompute` is the legacy alias). Appending stats
(`appended_since_recompute`, `recompute_count`) are shared atomics (`Arc`) on
the metadata — clones observe the same counters; discovery resolves the
highest generation per logical dataset, immune to `created_at` skew.

Requires a seeded DB. Quick setup with the CLI:

```sh
# 1. Build a DB from any supported input (parquet or lance).
#    Since arrowspace 0.28 the CLI defaults are calibrated (eps=0.5, k=12,
#    topk=min(k,6)) inside the documented 0.5-4.0 eps regime; a no-flag build
#    is healthy. --eps/--k/--topk below pin the test-suite fixture
#    hyperparameters explicitly for determinism. (Pre-0.28 the default
#    eps=1e-3 masked a #167 layout bug; on corrected signals 1e-3 collapses
#    the bootstrap graph to adjacency nnz=0, which the lance writer rejects.)
genefold_vd build --data-path <input.parquet> \
  --out-dir <db-dir> --name persistence_check --clustering-seed 3407 \
  --eps 0.5 --k 5 --topk 3

# 2. Write a query vector (here: a row of the input, e.g. via pyarrow).
#    Column layout varies per input — take row 0 across the feature
#    columns (eigenmaps_controlled.parquet: col_0..col_N, no 'vector').
uv run python - << 'PY'
import pyarrow.parquet as pq, json
t = pq.read_table('<input.parquet>')
row = t.take([0]).to_pylist()[0]
json.dump([row[name] for name in t.column_names], open('<query.json>', 'w'))
PY
```

### P1 — Spawn & query (fresh process)

```sh
genefold_vd query --db <db-dir> \
  --query-vec "$(cat <query.json>)" --tau 0.7 2>/dev/null
```

Expect exit 0, stdout starting `Top result: index=0, score=1.000000` when
`<query.json>` is row 0. Since #35 the top-k prints to stdout by default
(`--alpha`/`--data-path` still parse as aliases); the old
`RUST_LOG=trace | grep 'Top result: ...'` pipeline also still works — the
stdout line is the grep contract.
This is the exact path that regressed in 0.28/0.29 (`spawn()` left
`ArrowSpace.data` empty and search panicked on the matrix view).

### P1b — Long-lived query & banded exactness (#57)

```sh
genefold_vd query --db <db-dir> \
  --query-vec "$(cat <query.json>)" --tau 0.7 --banded 2>/dev/null

printf 'query %s 0.7\nquery %s 0.7\nexit\n' \
  "$(cat <query.json>)" "$(cat <query.json>)" \
  | genefold_vd run -r <db-dir> --mode interactive 2>/dev/null
```

Both must print the P1 top-k block byte-identical. `--banded` walks rows
outward on the λ-distance bound: exact top-k, fewer rows scored; equal
output with the scan is the contract. The REPL lines prove the long-lived
query path: queries inside one process reuse the loaded artifacts (the
Laplacian is cached per instance) and repeated queries return identical
results.

### P2 — Re-spawn / repeated reload

Run P1 again in a second fresh process. The top result must be byte-identical.
Identical reads across processes prove no in-process state leaks into results
and artifact reads are deterministic.

### P3 — Reload artifacts via `run` interactive

```sh
printf 'adjacency\nlaplacian\nlambdas\ninfo\nexit\n' \
  | genefold_vd run -r <db-dir> --mode interactive 2>&1
```

Expect (no `Error:` lines) the adjacency and laplacian to report the true
persisted shapes and the lambdas count to equal `nrows`.

```text
Adjacency matrix: 32 x 32, nnz = N
Laplacian matrix: 32 x 32, nnz = M
Loaded <nrows> eigenvalues
```

### P4 — Shutdown + restart

Exit the `run` instance (P3), then run P1 again in a new process. Same top
result required. This is the full instance-lifetime cycle:
build -> read -> exit -> read again.

### P5 — Artifact immutability

Reads must never mutate artifacts. Since #35 `genefold_vd verify <db-dir>`
automates the check (cross-checks every artifact's stamped schema footer
against its registry entry, loads every artifact, hashes before/after,
exits rc 4 on drift, stamp mismatch, or missing artifacts). The manual
equivalent — hash everything, run P1, hash again:

```sh
find <db-dir> -type f -not -name '*_metadata.json' | sort \
  | xargs shasum -a 256 > /tmp/before.sha   # case: lance dirs hold files
shasum -a 256 <db-dir>/*_metadata.json >> /tmp/before.sha
# ... run P1 ...
find <db-dir> -type f -not -name '*_metadata.json' | sort \
  | xargs shasum -a 256 | shasum -c /tmp/before.sha
shasum -a 256 <db-dir>/*_metadata.json
```

Every line must print `OK` (no `FAILED`, no re-created files).

### P6 — Disaster recovery (instance drop + re-spawn)

An instance can drop at any moment: a serving `run`/`query` process killed
with SIGKILL mid-session, or a `build` process killed between metadata-seed
and artifact persistence. Re-spawn must never panic or corrupt; a dropped
writer must heal via rebuild.

P6a — Serving-process drop (killed mid-read):

```sh
printf 'adjacency\nlambdas\n' | genefold_vd run -r <db-dir> --mode interactive &
RUN_PID=$!
sleep 0.2
kill -9 $RUN_PID                 # no graceful shutdown, no Drop finalization
wait $RUN_PID 2>/dev/null
```

Then immediately assert recovery before anything else has touched the DB:

```sh
# 1. No artifact drift from the killed session (reuse the P5 hash list):
#    every line still prints OK.
# 2. Fresh spawn + query returns the P1 top result byte-identical.
# 3. A new `run` interactive session re-establishes (info/files/... work).
```

P6b — Builder crash (artifacts mid-write, metadata not yet published).
Contract (seed-order flip, #45: artifacts first, the metadata commit
pointer LAST — duva discipline):

- `seed()` writes the four `.lance` artifacts first and publishes
  `*_metadata.json` last, so a crash mid-persist leaves artifacts WITHOUT
  metadata: an invisible orphan. Discovery cannot resolve it (no commit
  pointer), so it never steals default resolution and concurrent readers
  are untouched. `genefold_vd gc` sweeps the orphan; re-spawn or query on
  such a directory exits rc 3 when no other metadata exists at all (#35
  exit-code taxonomy: 2 usage / 3 missing / 4 corrupt / 5 no-results). A
  genuinely corrupt *committed* dataset (metadata + missing artifact) is
  still rc 4 via `verify`/typed spawn errors — never a panic.
- Rebuilding to the same `--out-dir` heals the DB: the build mints a new
  dataset-id subdir (the orphan is not reused; `gc` sweeps it) and spawn +
  query then match P1 exactly. With multiple datasets in one dir, resolution
  is deterministic (newest `created_at`, tie-break `name_id`) — `genefold_vd list`
  enumerates and `--dataset <id>` selects explicitly (#35-3).

Canonical, deterministic procedure (the live SIGKILL window is a race — a
cached large build can write all four artifacts in under the kill latency):
build a DB, then *emulate* the two landable states:

```sh
# (a) orphan: artifacts without metadata (the only state a builder crash
#     can produce since #45)
rm <db>/<id>_metadata.json
genefold_vd query --data-path <db> --query-vec ...     # rc=3, "database missing: no metadata exists"
genefold_vd gc <db>                                    # sweeps the orphaned artifact set
genefold_vd build ... --out-dir <db> ...               # heal: new dataset-id subdir
genefold_vd query --data-path <db> --query-vec ...     # top result matches P1

# (b) corrupt committed dataset (external damage, not a crash state):
mv <db>/<id>_lambdas.lance /tmp/lambdas.lance.bak   # metadata + 3 artifacts remain
genefold_vd query --data-path <db> --query-vec ...     # rc=4, "Error: database corrupt:
                                                    #  failed to load dataset '<id>': Invalid data:
                                                    #  Failed to load lambdas from storage at ...""
find <db> -type f | sort | xargs shasum  # hash, query again, rehash: zero drift
```

For completeness, a live SIGKILL mid-persist (`kill -9` right after `Writing
Lance dataset` appears, larger-than-cache input) may land in any of three
states — nothing written yet (typed `no metadata exists`), orphaned partial
artifact set (invisible; `gc` sweeps it), or already-complete (valid DB) —
all of which recover cleanly, never panic, and produce the same post-build
query result. Since #45 the partial-with-metadata state (rc 4 from a build
crash) is impossible: the commit pointer lands only after the artifacts.

Rationale: reads never open artifacts for write (P5), so a reader crash
cannot corrupt state; only a writer crash can, and its failure mode is an
invisible orphan or a clean typed error, recoverable by `gc` + rebuild. A
dropped serving instance is by construction safe.

### P7 — Concurrent appends under the cross-process lock (#45/#49)

The append read-modify-write (open → mint → stage → commit → GC) runs inside
genegraph-storage's `try_with_metadata_file_lock`: an advisory flock held
across the whole awaited cycle, composed with the in-process commit actor.
The rendezvous file is `{base}/{logical}_metadata.lock` — the blessed
`{metadata-stem}.lock` derivation anchored on the logical dataset's
*canonical* metadata name, so it spans generation minting (a stem taken from
the current generation's metadata file would change between appends and fail
to exclude). genegraph-storage 0.69.0 and later also key commit-actor and
dataset mailboxes by lexically absolute paths. Equivalent spellings such as
`x/./m` and `x//m` therefore share a mailbox; `..` stays literal. Keep
append/remove path construction consistent, and preserve the path-spelling
regression test in `tests::test_lock_keys`.

Two racing `append` processes on the same dataset: at least one commits;
any loser fails **fast** (no waiting) with a typed error naming the lock
file.

```sh
# Any valid dense lance/parquet batch with the same feature count; a lance
# input is a directory — copy with -R.
cp -R <input>.lance <batch>.lance

genefold_vd append --db <db-dir> --data-path <batch>.lance 2> <a>.err & A=$!
genefold_vd append --db <db-dir> --data-path <batch>.lance 2> <b>.err & B=$!
wait $A; RA=$?; wait $B; RB=$?

genefold_vd verify <db-dir>
```

Expect (state class — scheduling decides which pid wins): one rc 0 printing
`added <N> records to <logical>__g<k> ...` and one rc 1 with

```text
Error: append failed: Invalid state: another append is in flight: \
lock .../<logical>_metadata.lock is held
```

and `verify` rc 0 afterwards (no mixed/partial generation; every committed
generation's four artifacts exist; rows equal base + committed batches
exactly once each). Re-running the loser later is a normal append and
commits. Lock files are rendezvous points: created on demand, left in
place, ignored by discovery and `gc`. Sequential appends never contend —
each releases the lock when its cycle completes.

### P8 — Discovery tolerance: torn/superseded metadata (hazards 4/5)

Metadata can vanish or tear between listing and reading (a GC window or a
concurrent rewrite). Default resolution must not hard-fail when a sibling
generation of the same logical dataset is readable — rc 4 stays reserved
for genuinely corrupt directories.

```sh
# (a) superseded: corrupt newest generation, readable sibling survives
printf '{"name_id": "torn" ' > <db>/<logical>__g<k>_metadata.json
genefold_vd query --db <db-dir> --query-vec "$(cat <query.json>)" --tau 0.7
#    expect rc 0, resolved to the surviving generation (warn on stderr)

# (b) genuinely corrupt: unreadable metadata with NO sibling
printf '{"nrows": ' > <db>/<id>_metadata.json     # the only metadata file
genefold_vd query --db <db-dir> --query-vec "$(cat <query.json>)" --tau 0.7
#    expect rc 4, "unreadable metadata at ..."
```

A related race — a reader resolving a generation that a concurrent append's
keep-2 GC then retires before the artifact load — is recovered by one
re-resolve inside `open_db` (#45 WI4); it is exercised by the process
harness (below) rather than a deterministic shell sequence.

### P9 — Flag records removed (soft delete, tombstones)

`genefold remove` flags records out of the search space without touching
the immutable artifacts: the user defines which records via `--rows`
(comma-separated 0-based indices and inclusive ranges, e.g. `3,7,10-12`,
resolved against the current generation's row order). Flagging mints a
generation whose **metadata** carries the extended tombstone list
(`removed`), through the same transactional protocol and cross-process lock
as append (`{logical}_metadata.lock` — a concurrent append and a concurrent
`remove` exclude each other). The four artifacts are copied unchanged; the
query path filters flagged indices (a flagged row never occupies a result
slot a live row could fill), and physical compaction remains a rebuild.

```sh
# Baseline query self-hit (P1) ...
genefold_vd remove --db <db-dir> --rows 3,7,10-12
#    expect rc 0: "flagged 5 records removed on <id>: 5 of <nrows> rows
#    tombstoned (generation <N+1>)"
genefold_vd query --db <db-dir> --query-vec "$(cat <q-row3.json>)" --tau 0.7
#    expect rc 0 and row 3 ABSENT from the top-k
genefold_vd verify <db-dir>
#    expect rc 0 — the new generation is complete (artifacts copied, counts
#    unchanged: rawinput nrows x ncols, lambdas len = nrows)
```

- Out-of-bounds or malformed specs: typed error rc 1, nothing minted
  (`--rows out of bounds: [..] (index has <nrows> rows, 0-based)`).
- Re-flagging flagged rows: typed no-op rc 0, no generation
  (`no new records to flag: ...`).
- Tombstones persist across spawns (the metadata is the commit pointer) and
  are carried forward by later `append` generations; appended rows remain
  queryable at their new indices.
- All rows tombstoned in a lambda window → the query answers empty
  (NoResults, rc 5) rather than surfacing flagged rows.

#### P9c — Physical compaction (`remove --compact`, hard delete, #50)

`genefold_vd remove --db <dir> --rows <spec> --compact` (or `--compact`
without `--rows`, vacuuming existing tombstones) mints a generation whose
artifacts hold **live rows only**: the spectrum is rebuilt over the live
matrix with the exact machinery of the gate-tripped append recompute
(`rebuild_builder(&config).build_for_persistence(live, Eigen)` — no new
spectral code), `removed` resets to empty (physically gone),
`appended_since_recompute = 0`, `recompute_count += 1`. Commit protocol and
lock are identical to append/remove (artifacts first, metadata LAST, under
`{logical}_metadata.lock`); GC keeps the last two generations, so the
pre-compaction generation stays queryable by gen-qualified `--dataset` id
(rollback-able). Soft delete stays the default; compaction is explicit.

**Contract change — renumbering**: after compaction row indices shift
(old row `j` → `j` minus the tombstoned rows below it). Compaction is
vacuum-style; consumers holding external index references must treat
compacted generations as re-identified. Interplay specs:

- `--compact` → `append`: the next free index is the live count; appended
  rows land at `[live, live+m)`.
- `--compact` → `verify`: clean — `lambdas.len == nrows'`, rawinput
  `nrows' x ncols`, graph artifacts square and non-degenerate (the Eigen
  pipeline builds the graph over cluster centroids; its node count is the
  rebuild's, not necessarily `nrows'`).
- Recompact no-op: `--compact` with no tombstones anywhere → typed no-op
  rc 0, no generation (`nothing to compact: ...`).
- All-tombstoned compaction: typed error rc 1, nothing minted
  (`compaction would leave 0 live rows ...` — mirroring the nnz=0
  rejection).
- Compaction resets the gate accrual: an append after `--compact` starts a
  fresh `appended_since_recompute` window.

```sh
genefold_vd remove --db <db-dir> --rows 3,7 --compact
#    expect rc 0: "compacted 2 tombstoned rows out of <nrows>: <nrows-2>
#    live rows renumbered on <id> (generation <N+1>)"
genefold_vd verify <db-dir>
#    expect rc 0 — the compacted generation is complete
genefold_vd query --db <db-dir> --query-vec "$(cat <q-old-row4.json>)" --tau 0.7
#    expect rc 0 — a live row's OLD vector self-hits at its NEW index
#    (renumbering); tombstoned rows' vectors are physically absent
```

### Regression coverage (unit level)

The protocol is complemented by these tests, which must stay green:

- `test_query_eigen_on_spawned_db_returns_top_hit` — query on a spawned DB.
- `test_run_reload_sparse_artifacts_on_spawned_db` — adjacency/laplacian reload.
- `test_run_clap_parse_does_not_panic` — `run` CLI parses (verbose clash).
- #35: `test_discovery::*` (deterministic multi-dataset resolution, `list`),
  `test_cli_verify::*` (`verify`, `--check`, typed missing/corrupt),
  `test_cli_query::*` (stdout top-k plain/JSON, `--tau`/`--db` aliases,
  NoResults), `test_app_error_exit_code_taxonomy` (rc 3/4/5).
- #33: `test_cli_append::*` (below-gate append queryable, sorted-λ index,
  gate trips + pending accrual, `--recompute` ≡ clean rebuild with
  byte-identical λτ/top-1, degenerate λ typed error + `--allow-degenerate`,
  dim mismatch typed + noop, nnodes-from-artifact), builder-pin test.
- #37 strategies: `test_recompute_strategy_*` (serde default/round-trip,
  FromStr/Display, gate math), `test_build_persists_recompute_strategy`,
  `test_append_count_strategy_threshold`, `test_append_manual_never_auto_recomputes`,
  `test_append_recompute_flag_forces_manual`,
  `test_append_cli_override_beats_persisted`,
  `test_append_legacy_recompute_ratio_overrides`.
  Generations (#93): `test_append_mints_generation_and_commits_atomically`,
  `test_append_precommit_crash_keeps_old_generation_queryable`,
  `test_append_rerun_applies_batch_exactly_once`,
  `test_append_gc_keeps_last_two_generations`,
  `test_append_stats_are_shared_arc`,
  `test_resolve_prefers_highest_generation_of_a_logical_dataset`.
- #45 concurrency: `test_append_contention_fails_fast_naming_lock_file`,
  `test_append_racing_tasks_never_commit_mixed_generation`,
  `test_append_gc_keep_zero_does_not_underflow` / `..._keep_one_keeps_only_current`,
  `test_resolve_skips_superseded_unreadable_metadata`,
  `test_resolve_unreadable_without_sibling_stays_corrupt`,
  `test_open_db_retry_recovers_when_resolved_generation_is_retired` /
  `..._surfaces_corrupt_when_resolve_picks_same_dataset`,
  `test_staging_metadata_detaches_counters_from_live_repository`,
  `test_seed_metadata_eigen_does_not_publish_commit_pointer`.
- #49: the append/remove lock rides the blessed upstream convention
  (`try_with_metadata_file_lock`, `{logical}_metadata.lock`); pinned by the
  renamed contention/racing specs and the duva-style process harness
  `tests/concurrency.rs` (`two_racing_appends_never_commit_mixed_generation`,
  `query_loop_during_append_and_gc_churn_never_corrupt`,
  `sigkill_mid_build_leaves_recoverable_states`,
  `build_heal_during_query_storm_never_exposes_partial`).
- #remove-records: `test_tombstones::*` (query filters flagged rows,
  all-tombstoned window answers empty),
  `test_cli_remove::*` (rows-spec parser, mint + filter + fresh-spawn
  persistence, out-of-bounds typed noop, re-flag noop, append carries
  tombstones forward, dispatch outcome),
  `test_metadata_tombstones_default_empty_and_roundtrip`.
- #50 compaction: `test_cli_compact::*` (live-rows-only mint + renumbering
  self-hits + hard-delete row absence, rows-less vacuum of existing
  tombstones, no-tombstone typed noop, all-tombstoned typed error +
  nothing minted, append lands at live count, verify clean + keep-2
  rollback by gen-qualified id, below-gate append then full rebuild,
  dispatch outcome).
- #52 ingest: `test_cli_ingest::*` (empty-dir bootstrap + P1 self-hit,
  append mints a generation + tombstones carried forward, post-compaction
  append lands at the live count, empty-file typed error on both paths,
  dimension-mismatch typed noop, lock contention names the lock file,
  `--create-only`/`--append-only` guards mint nothing, dispatch outcome,
  clap parse).
- #57 query: `test_run_query::*` (server handle answers Query and survives
  idle, REPL query byte-identical to the CLI plain rendering, default tau,
  typed errors, concurrent submits receive their own responses, REPL tau
  domain rejection, every concurrent `join` waits for the same exit, a
  panicking dispatch flips `is_alive` and fails its submitter/`join`
  typed, a dropped reply channel keeps the loop serving),
  `test_tau_validation::*` (scan and banded reject
  -0.1/1.1/NaN/±inf with the same typed error, 0 and 1 stay accepted and
  equal), `test_banded_search::*` (bit-identical top-k vs the scan
  incl. tombstones and the tau=1 full-scan fallback, deterministic pruning
  on a λ-aligned space, `--banded` flag routing), `test_laplacian_cache::*`
  (first load served from cache for the instance lifetime, cache hit
  returns the same `Arc` allocation, concurrent first loads converge on
  one instance). `server`
  subpackage `tests/wire.rs` (TCP accept + parse/dispatch parity over the
  shared `ServerHandle`, all verbs, two sequential connections, wire tau
  domain rejection, shutdown ends the loop, shutdown reply write failure
  still signals stop, shutdown from a never-reading client ends the
  accept loop, oversize request line typed rejection + close, concurrent
  pipelined TCP clients, disconnect mid-request keeps serving).

### Trapped regressions (history)

- 0.30.x fix: `spawn()` loaded lambdas but not `rawinput`; query panicked on
  empty `.data` (smartcore matrix view out of range).
- 0.30.x fix: `db.adjacency()`/`laplacian()` called genegraph's
  registry-based `load_sparse`, which cannot parse `ArrowSpaceMetadata`
  (`missing field 'base'`); switched to registry-free `get_sparse`.
- 0.30.x fix: `RunArgs.verbose` clashed with the top-level verbosity flag;
  any `genefold_vd run` invocation panicked inside clap; removed the dead field.
- #58 review fix: a `shutdown` reply write that failed (client hung up
  early) never signalled the accept loop — a zombie listener behind a
  dead dispatch. The wire sends the stop signal before the reply write,
  and the accept loop also watches the event-loop exit.
- #58 review fix: `ServerHandle::join` consumed the serve `JoinHandle`; a
  second `join` returned immediately and cancelling the first detached
  the serve task (Ctrl+C could return mid-dispatch), while a dispatch
  panic left `is_alive` stale-true. Fixed by the supervisor-published
  exit state above.

## Storage

- Dependency baseline: ArrowSpace `0.30.0`, genegraph-storage `0.72.0`,
  Arrow/Parquet `60`. Keep Arrow and Parquet on the same major version as
  genegraph-storage because Arrow types cross the storage API boundary.
  Storage `arrow-ipc` remains disabled unless a separate change enables it.

- #46 (Workstream B) landed: artifact IO rides genegraph-storage's
  **named collections** via the registry-free `save_*_to_path` family —
  vector-space `rawinput` (with the P4 `properties.graph` linkage), f64
  edge-list graph collections (bit-exact CSR; #51 `weight_range`
  assertion on adjacency), kind-stamped scalar `lambdas`. The commit
  pointer stays genefold's `ArrowSpaceMetadata` (artifacts first, metadata
  LAST); what remains of `src/persistence/` is app-owned (metadata,
  discovery, params). Pre-collections DBs fail typed on graph reads
  (#108 strict) — **rebuild required**.
- Do not add new lance call sites in `src/api/` — lazy reads (Dataset::take/scan)
  belong behind the storage layer.

## API conventions

- No panics across the query/persistence surface: typed `StorageError` everywhere;
  arrowspace fallible variants (`try_prepare_query_item`, `try_search_lambda_aware`).
- Validate user input at the API boundary, not only in the parser. Numeric
  blend/window parameters must be range-checked with a typed error at the
  first shared entry point (e.g. `search::validate_tau`: finite and in
  `[0, 1]`, because the banded bound needs a convex blend), so every
  surface — library, CLI, REPL, server dispatch — rejects identically.
  Add typed-error regression tests for out-of-domain values
  (negative, >1, NaN, ±inf) with every new range-constrained parameter.
- Client handles that pair requests with responses use a per-request reply
  channel (`oneshot` envelope), never a shared response queue: send-order
  and receive-order across concurrent callers do not otherwise match
  (#58 review).
- `ServerHandle` liveness and `join` derive from the serve task itself: a
  supervisor task owns the serve `JoinHandle` and publishes the exit
  state (`Running`/`Clean`/`Panicked`) on a `watch` channel, logging
  panics at error level. `join()` waits for that state (every concurrent
  caller, cancellation-safe) and returns `Err` on a panicked loop. Never
  reintroduce a happy-path `AtomicBool` or a `join` that consumes the
  task handle (#58 review).
- Breaking changes are acceptable on this line: persisted DBs from 0.24.x require
  rebuild (document in CHANGELOG at release).

## Writing style

- Use ASD-STE100 Simplified Technical English in all prose: short
  sentences, one idea each, active voice, imperative for instructions,
  approved terminology, no idioms.
- Keep code comments concise: state the contract or the reason, never the
  narrative. Docs/CHANGELOG entries follow the same rule.
- Make issue bodies detailed: context, design, evidence, acceptance
  criteria — an issue is the durable record; a comment is not.

## Development
- open issue upstream for feature gaps and bugs.
- Use sed, awk, bash and `uv run python`. Do not use perl.

## Git

- Commit identity at commit time:
  `git -c "user.name=genefold-ai" -c "user.email=coderbot@genefold.ai" commit ...`
- One PR per workstream, closing its issues; never commit secrets.
