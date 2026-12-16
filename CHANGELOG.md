# Changelog

## 0.82.4 (2026-12-16)

- Upgrade ArrowSpace to 0.33.0 and genegraph-storage to 0.73.3.
  Use SmartCore 0.9 for shared matrix types.
- Bump the library and TCP server to 0.82.4. Windows is not supported.

## 0.82.3 (2026-12-16)

- Update locked dependencies: chrono to 0.4.46, serde to 1.0.230,
  serde_json to 1.0.157 and env_logger to 0.11.13.

## 0.82.2 (2026-12-09)

- Upgrade genegraph-storage to 0.73.2.
- Upgrade ArrowSpace to 0.31.
- Upgrade SmartCore to 0.8.
- Keep the library and TCP server package versions aligned.

## 0.82.1 (2026-12-05)

- Position GeneFold-VD as a spectral database for long-lived, searchable
  context. Add a context build, append and query example with research
  references.
- Update the lockfile to Parquet 60.2.0, `url` 2.5.9 and non-yanked
  `pin-project-lite` 0.2.19. Refresh Arrow, log, ordered-float, rand,
  rand_xoshiro, serde_json, sprs and uuid.
- Use genegraph-storage 0.73.0 with Parquet enabled and its optional Zarr
  backend disabled. GeneFold-VD uses Lance and Parquet, not Zarr. This removes
  the unused Zarr dependency path, including the affected `lru` crate.
- Return a typed unsupported-format error for unsupported vector input files.
- Keep the known unmaintained Chrono advisory visible. It remains in the
  Arrow dependency chain and has no safe compatible upgrade on this line.
- Keep the library and TCP server package versions aligned.

## 0.82.0 (2026-11-19)

- Resolve six vulnerability/unsoundness advisories with compatible updates:
  Tokio 1.53.3, libz-sys 1.1.33, zstd 0.13.4 and zstd-safe 7.4.1.
- Raise the Tokio minimum version to 1.53.3 in both workspace packages.
- Keep the Chrono and paste maintenance advisories visible. Their removal
  requires changes across the Arrow/storage and Zarr dependency chains (#1).
- Align the library and TCP server at 0.82.0.

## Initial Community snapshot (0.81.0)

- Establish GeneFold-VD Community under Apache-2.0.
- Import the ArrowSpace database, CLI, TCP server and tests at version 0.81.0.
- Document the manual recomputation strategy for fixed-index appends.
- Retain the existing persisted artifact schema and runtime behaviour.
- Windows is not supported.

## Earlier database changes

Issue numbers below refer to development before this Community repository.

## 0.71.1 (2026-10-25, #61)

- Add a regression test for metadata mailbox serialization across equivalent
  path spellings. Document genegraph-storage's lexical mailbox-key behaviour.

## 0.71.0 (2026-10-24, #67)

- **ArrowSpace 0.28.1 → 0.30.0 and genegraph-storage 0.64.1 → 0.72.0
  (#67).** Arrow and Parquet move from 59 to 60 to match the storage API;
  SmartCore resolves at 0.6.16. The storage upgrade includes its 0.69
  cross-process rendezvous and fail-fast write semantics. Existing genefold
  mutation flows retain their own in-process and cross-process transaction
  locks. The Arrow-IPC feature remains disabled. ArrowSpace 0.30 changes
  graph construction and synthetic-lambda behavior as documented upstream;
  no persisted-database rebuild requirement is asserted without evidence.
- Update `sha2` to 0.11.0, `clap` to 4.6.7, `tokio` to 1.53.2, and `uuid`
  to 1.27.0. Encode SHA-256 output explicitly because `sha2` 0.11 no longer
  supports lowercase-hex formatting of its digest type.

## 0.70.1 (2026-09-07, #57 A–C, #56)

- **`server` subpackage: `genefold-vd-server` binary (#57-A follow-up).**
  TCP transport for a seeded database: newline-delimited JSON requests
  (`ping`, `query`, `metadata`, `adjacency`, `laplacian`, `lambdas`,
  `shutdown`) answered through the in-process `ServerHandle` dispatch —
  wire and library share one code path. Read/query only; mutations stay
  with the CLI. Workspace added (`members = ["server"]`).
- **Windows is not supported (#59).** The system is POSIX-based: the
  cross-process artifact lock (`flock`) that makes the minting flows
  transactional exists only on POSIX, so `append`/`remove`/`compact`/
  `ingest`/`gc` do not work and are not supported on Windows. All
  lock-reaching tests are `#[cfg(unix)]` and never run there; Windows CI
  runs basic checks only (fmt, build, tests). Adopting Windows later
  requires the upstream `LockFileEx` work (tuned-org-uk/genegraph-storage#124)
  plus un-gating — no support promised. `--workspace` is now required for
  test/clippy runs (two crates).
- **Tau is validated at the query boundary (review #58).** The blend
  weight must be finite and inside [0, 1]: outside the interval the scan's
  scores leave the similarity range and the banded walk's stop bound is no
  longer an upper bound (the exactness proof needs both blend coefficients
  non-negative). `search::validate_tau` now runs first in
  `query_eigen_scored` and `query_eigen_scored_banded`, so CLI, REPL,
  library and server reject out-of-domain taus with the same typed
  `QueryError`. Behaviour change: previously-accepted `tau < 0` or
  `tau > 1` queries now fail instead of computing a non-convex blend.
- **`ServerHandle` routes each response to its own request (review #58).**
  Commands now carry per-request `oneshot` reply channels; with the old
  shared response queue, concurrent submitters could receive each other's
  replies (caught by a mixed 16-task regression test).
- **Server hardening (review #58, second round).** `ServerHandle` liveness
  and `join` now derive from the serve task itself: a supervisor task
  owns the serve `JoinHandle` and publishes the exit state
  (`Running`/`Clean`/`Panicked`) on a `watch` channel, logging panics at
  error level. `join()` waits for the same exit from every concurrent
  caller, is cancellation-safe (cancelling it can never detach the serve
  task), and returns `Err` on a panicked loop — previously a second
  `join` returned early, a cancelled `join` detached the serve task, and
  a panic left `is_alive` stale-true. The TCP front end sends its
  accept-loop stop signal before the shutdown reply write (a failed reply
  write no longer strands a zombie listener behind the exited dispatch)
  and the accept loop also watches the event-loop exit. Request lines are
  capped at 1 MiB; accepted sockets set `TCP_NODELAY`. The instance
  Laplacian cache hands out `Arc` shares (no CSR deep-clone per query)
  and serialises racing first loads onto one build. The README Server
  section documents the operating posture: snapshot at startup, localhost
  trust (unauthenticated `shutdown`), single FIFO queue, non-idempotent
  shutdown.
- **Long-lived query path (#57-A).** `run --mode server` built its command
  channel and dropped the sender at creation, so the loop exited before
  serving anything. The loop now lives for the instance and answers
  `DBCommand::Query(vector, tau)` through an in-process `ServerHandle`
  (the TCP front end is the new `server` subpackage above).
  `run --mode interactive` gained `query <json-array> [tau]`; its output is
  byte-identical to the CLI `query` plain rendering (the P1 contract).
- **Banded exact search, prototype (#57-B).** `query --banded` walks rows
  outward from the query lambda on the score bound
  `s ≤ tau + (1−tau)·(1−|Δλ|)` and scores only the band. The stop rule is
  strict (`bound < k-th score`), so the top-k equals the full scan:
  identical indices, bit-identical scores. Worst case is a full scan.
  Row norms and the λ-ordered row index are built once per instance. The
  scan stays the default until arrowspace adopts the walk upstream (#57-D);
  `DEFAULT_TAU` (0.62) is now a shared constant (CLI `--tau` fallback).
- **Laplacian cached per instance (#57-C).** `prepare_laplacian` re-read
  the lance artifact and rebuilt CSR on every query. Artifact sets are
  immutable per generation, so the first load now serves the whole
  instance lifetime (no invalidation).
- **Querying checks added to the persistence protocol (#57).** New step P1b
  asserts the `--banded` top-k and two piped REPL queries are
  byte-identical to P1 (AGENTS.md).
- **genegraph-storage 0.61.0 → 0.64.1; arrow/parquet 58 → 59 (#56).** 0.62
  dropped the unmaintained `paste` proc-macro (arrow 59 + `fastlanes`/
  `pastey`); `cargo tree -i paste` is now empty. 0.63 made
  `LanceStorageGraph::new` fallible and reserved the `__g<n>` instance-name
  suffix: generation handles mint only via `scoped_generation`, committed
  gen-qualified names read back through the new `storage_for_instance`
  helper. 0.64 added the dataset verification primitive (#115): `verify`
  now cross-checks every artifact's schema footer against its registry
  entry (`DatasetFacts::from_file_info` + `verify_collection_from_path`)
  before the decode loads, so stamp drift a decode cannot see (a lost
  `kind` stamp, a foreign shape stamp) fails typed (rc 4) naming the
  fact. No artifact-format or metadata change — databases built on 0.64.x
  load unchanged (verified on P1/P1b/verify).
- **arrowspace 0.28.0 → 0.28.1.** Deterministic Rayleigh-quotient reduction
  (upstream #170): identical inputs and config now produce bit-identical λ
  under rayon pool contention. Values can differ by <1 ULP from 0.28.0
  builds; stored databases load unchanged.

## 0.64.0 (2026-09-04, arrowspace 0.28)

- **arrowspace 0.27.3 → 0.28.0.** The #167 `DenseMatrix` row-major layout fix
  (`axis=1`→`axis=0` at every row-major call site). No signature or variant
  changes on the Eigen path — the break is **value-level**: cluster centroids,
  graph content and every stored λ are recomputed from true (previously
  transposed-scrambled) signals. **Breaking for persisted data**: databases
  built on ≤ 0.27 embed the old graph content — **rebuild required**.
- **CLI graph defaults recalibrated into the 0.5–4.0 eps regime.** arrowspace
  0.28 moved its library defaults (`lambda_eps` 1e-3→0.5, `lambda_k` 6→12,
  `lambda_topk` 3→6) because the pre-fix scrambled buffer was the only reason
  1e-3 produced a connected graph; on corrected signals 1e-3 collapses the
  bootstrap graph to zero edges and the Lance writer rejects the empty
  adjacency collection. genefold's `build`/`ingest` defaults now match:
  `--eps` 0.5, `--k` 12, and the derived `--topk` fallback `min(k,3)`→`min(k,6)`.
  A no-flag `genefold_vd build` is healthy again (previously: rc 1,
  "empty graph collections are not supported"). Guarded by
  `test_cli_build_default_flags_yield_nondegenerate_graph`.
- **Cross-build λ comparison relaxed to tolerance (test only).** The
  167-corrected pipeline reduces float products under rayon, so two
  independent builds of identical data can differ by summation order
  (observed <1 ULP, ~5e-17).
  `test_append_force_recompute_matches_clean_rebuild` now compares the λτ
  vector within 1e-12; the behavioural top-1 index/score equality stays.

## 0.63.0 (2026-09-03, #37)

- **Pluggable recompute strategies (#37)** — the append recompute gate is a
  build-time choice persisted in `ArrowSpaceMetadata` (`recompute_strategy`,
  serde-default `ratio 0.1`; old DBs read unchanged). `build
  --recompute-strategy <s>` sets it; every later `append` consults the
  persisted strategy unless the invocation overrides it. Strategies:
  `ratio <f>` (default, `pending >= ceil(f * committed)`), `count <n>`
  (absolute pending threshold), `manual` (never auto-recompute). The
  `manual` trigger is the new `append --recompute` flag (`--force-recompute`
  remains as a legacy alias); `append --recompute-strategy <s>` overrides
  per invocation; the legacy `--recompute-ratio` still overrides when it
  differs from its default. `ingest` passes the same flags through (override
  on append, persisted on bootstrap). No new spectral code — the gate math
  only; the recompute machinery stays `rebuild_builder(...).build_for_persistence`.
  `stability`/`topology` drift strategies are deferred to follow-up issues.

## 0.62.0 (2026-09-03, #52)

- **New: `genefold_vd ingest --vectors <file> --db <dir>` (#52)** — bulk-store
  records from a file without choosing the verb up front. An empty `--db`
  directory bootstraps the canonical build (builder pins #33-A apply; the
  build knobs `--eps/--k/--topk/--p/--sigma/--normalise/--tau-mode/
  --clustering-seed/--deterministic` and `--name` pass through); an existing
  dataset appends through the transactional generation protocol — λτ vs the
  current Laplacian, recompute gate (`--recompute-ratio`/`--force-recompute`/
  `--allow-degenerate`), artifacts-first commit pointer,
  `{logical}_metadata.lock`, GC keep-2. `--create-only` / `--append-only`
  guard against surprise mode selection (typed errors rc 1, nothing minted).
  Typed errors are reused wholesale: empty file, feature-count mismatch,
  degenerate λτ, lock contention — no new failure modes. A corrupt directory
  (unreadable metadata with no sibling) stays rc 4, never silently
  bootstrapped over. Tombstones are carried forward; after `remove --compact`
  (#50) appended rows land at the live count. Protocol: COMMANDS.md
  "Ingest records" section.

## 0.61.1 (2026-09-03)

- Docs: `COMMANDS.md` refresh to the 0.61 line — `remove` / `remove
  --compact` sections with the protocol-verified messages (P9/P9c),
  collection storage-layout notes (#46/#51), the #45 commit-order
  orphan/corrupt recovery model (P6b), discovery tolerance (P8), the P7
  cross-process append/remove lock and tombstone interplay in `append`,
  gen-qualified `--dataset` pinning, updated exit-code taxonomy, and two
  new remove/compact steps in the full basic test. README CLI block
  polish. No behavior or format changes.

## 0.61.0 (2026-09-03, #46/#51)

- **genegraph-storage 0.52.0 → 0.61.0** (#46, RFC #81 / upstream #106:
  schema-declared `WeightType::F64` graph weights, registry-free
  `save_*_to_path` collection IO, `weight_range` compliance check; plus
  the follow-ups filed while migrating — #107 registry-free scalar
  collections, #108 strict graph reads, #109 `lancefmt::read_schema` —
  which the seam below now uses directly).
- **Breaking (Workstream B, #46): artifacts are named collections.**
  `src/persistence/`'s `ArtifactStore` seam was reimplemented on
  genegraph-storage collection IO while keeping the duva commit-pointer
  protocol (artifacts first, `ArrowSpaceMetadata` metadata LAST; no
  `GeneMetadata` is ever read or written):
  - `rawinput` is a **vector-space collection** (`save_vectors_to_path`;
    the prior FSL Float64 layout was already schema-compatible), with the
    RFC #81-P4 linkage `properties.graph = "laplacian"` on the registry
    entry and the dataset.
  - `adjacency`/`laplacian` are **edge-list graph collections** with
    f64 weights (`save_graph_to_path` + `StoredGraph::to_csr`): CSR
    round-trips **bit-exactly**, isolated vertices are preserved via the
    `num_nodes` stamp. Legacy triplet artifacts are refused typed by the
    strict read (#108: missing `num_nodes` stamp / foreign column names)
    rather than silently resizing to max-id+1 under the tolerant reader.
  - `lambdas` is a **kind-stamped scalar vector-space collection**
    (`save_scalars_to_path` / `load_scalars_from_path`, #107).
  - Registry filetypes are canonical collection kinds: `vectors`/`graph`/
    `vector` (verify and the `FileInfo::kind` shim accept them).
- **#51 producer-side weight contract:** the arrowspace kernel is the
  fixed, data-independent distance transform; adjacency saves assert
  `weight_range = Some((0.0, 1.0))`, turning a forgotten transform into a
  typed save-time failure instead of silent lambda-tau corruption.
  Dataset-wide normalization is deliberately not used (generation
  immutability).
- Existing DBs (≤ 0.60.0) require a rebuild: re-run `genefold_vd build`
  and the persistence protocol. P1–P9c re-validated against the new
  layout.
- Filed upstream while migrating, **all landed in 0.61.0**:
  tuned-org-uk/genegraph-storage#107 (registry-free scalar writer +
  path-based scalar reader), #108 (strict graph reads refusing unstamped
  `num_nodes`), #109 (`lancefmt::read_schema`).

## 0.60.0 (2026-09-03, #50)

- **New: `genefold_vd remove --compact` (#50)** — physical compaction of
  tombstoned rows (hard delete as rebuild). `remove --db <dir> --rows
  <spec> --compact` flags the requested rows and physically drops every
  tombstoned row in the same generation; `remove --db <dir> --compact`
  (no `--rows`) vacuums existing tombstones only. The spectrum is rebuilt
  over the live matrix with the exact machinery of the gate-tripped append
  recompute (no new spectral code); `removed` resets to empty,
  `appended_since_recompute = 0`, `recompute_count += 1`. Commit protocol
  and cross-process lock are identical to append/remove (artifacts first,
  metadata LAST, `{logical}_metadata.lock`); GC keeps the last two
  generations, so the pre-compaction state stays queryable by
  gen-qualified `--dataset` id (rollback-able).
- **Breaking contract — renumbering**: after compaction row indices shift
  (old row `j` → `j` minus the tombstoned rows below it). Compaction is
  vacuum-style; consumers holding external index references must treat
  compacted generations as re-identified. Soft delete stays the default;
  compaction is explicit.
- Interplay: `append` after `--compact` lands at `[live, live+m)`;
  `verify` is clean (`lambdas.len == nrows'`); `--compact` with no
  tombstones is a typed no-op (no generation); an all-tombstoned
  compaction is a typed error (nothing minted). Protocol: AGENTS.md P9c.

## 0.59.0 (2026-09-02)

- **New: `genefold_vd remove --db <dir> --rows 3,7,10-12`** — flag records
  removed (soft delete, tombstones). The user defines which records via
  0-based row indices and inclusive ranges; flagging mints a generation
  whose metadata carries the extended tombstone list through the same
  transactional protocol and cross-process lock as append
  (`{logical}_metadata.lock`). Artifacts are copied unchanged — rows stay
  physically present, the query path filters flagged indices (a flagged row
  never occupies a result slot a live row could fill), and physical
  compaction remains a rebuild. Out-of-bounds/malformed specs are typed
  errors; re-flagging is a typed no-op; appends carry tombstones forward.
  Protocol: AGENTS.md P9.
- `remove` failures surface through a dedicated `AppError::Remove`
  ("remove failed", rc 1) instead of the append variant.

## 0.58.1 (2026-09-02, #49)

- The append read-modify-write now runs on the **blessed upstream arbitration
  convention**: `commit::try_with_metadata_file_lock` holds the advisory
  flock across the whole awaited cycle (open → mint → stage → commit → GC)
  and composes the in-process commit actor; cross-process contention fails
  fast as `StorageError::LockWouldBlock`, mapped to the same typed
  `InvalidState` rc-1 error as before. The hand-rolled `AppendLockGuard`
  (std `try_lock`) is gone.
- Lock rendezvous file renamed to the blessed derivation:
  `{base}/{logical}_metadata.lock` (was `{base}/{logical}.append.lock`),
  keyed on the stable logical dataset name so exclusion spans generation
  minting and never collides with a generation's own `{logical}__g{N}_metadata.lock`.
  Lock files are ignored by discovery and `gc`; no migration needed.

## 0.58.0 (2026-09-02, #49)

- deps: genegraph-storage 0.51.0 → **0.52.0** (upstream #105: non-blocking
  lock variants). No persisted-format change.

## 0.57.0 (2026-09-02, #45 concurrency safety)

- **Breaking (P6b contract): build seed order flipped — artifacts first, the
  metadata commit pointer LAST** (duva discipline). A build that crashes
  mid-persist now leaves an invisible, gc-sweepable orphan instead of a
  metadata-plus-partial state that steals default discovery; recovery is
  `gc` + rebuild, and a fresh rebuild to the same `--out-dir` heals exactly
  as before. Re-run the persistence protocol after upgrading.
- Cross-process append lock: `append` holds `{base}/{logical}.append.lock`
  (std flock, no new deps) over the whole read-modify-write; contention
  fails fast with a typed `StorageError::InvalidState` naming the lock file
  (rc 1). Two racing appends can no longer mint the same generation or
  commit mixed artifacts.
- GC `keep=0` no longer underflows (saturating arithmetic keeps only the
  current generation).
- Discovery tolerance: metadata that vanishes/tears between listing and
  reading is skipped when a sibling generation of the same logical dataset
  is readable (aligned with `list` policy); rc 4 stays reserved for
  genuinely corrupt directories.
- `open_db` retries once on a transient load failure after a successful
  resolve (GC window of a concurrent append's keep-2 sweep).
- Append staging metadata carries fresh counter `Arc`s: a failed commit can
  no longer diverge the in-memory db (pre-commit counter mutations were
  visible through the shared atomics).
- Process-level concurrency harness (`tests/concurrency.rs`, duva-style):
  racing appends, query-under-GC-churn, SIGKILL mid-build landing states,
  and build-heal during query storms, all against the real binary.

## 0.50.1 (2026-09-02)

- genegraph-storage 0.27.0 → **0.51.0** (upstream PRs #96 + #103): public
  commit-serialization primitives (`commit::with_commit_actor` and the
  blessed cross-process `commit::with_file_lock`), durable metadata publish
  (parent-directory fsync after rename), uuid-unique tmp staging, and typed
  early `nnz=0` rejection in `save_sparse`. No genefold_vd behavior change.
- Consumer-side compat guard: a 0.27.0-written metadata JSON (no
  `kind`/`properties` on `FileInfo`) keeps loading unchanged
  (`test_metadata_json_from_027_without_kind_properties_still_loads`).
- Note: upstream's nnz=0 early rejection does not cover genefold's
  registry-free `ArtifactStore` write path; the AGENTS.md protocol
  hyperparameters remain required for disconnected-graph inputs.
- Persistence protocol P1–P6 re-run against the upgraded build: all pass.

## 0.50.0 (2026-09-02)

Issue #42 consumer-review hardening (genegraph-storage 0.28.0 upgrade prep):

- **Absolute persisted paths**: `build`, `append`, `query`, `run`, and
  `verify` absolutize the base directory before any storage IO. Relative
  `--out-dir` values previously leaked into `FileInfo::filename` — builds
  from a relative out_dir failed outright (lance `file://` URI resolution
  rejects relative paths), and persisted CWD-bound paths only resolved from
  the writing process's working directory.
- **`genefold_vd gc <db-dir>`**: sweeps orphaned artifact sets —
  `{stem}_{key}.lance` groups with no metadata for the stem or its logical
  dataset — the residue of crashed builds, including a failed *initial*
  build (directory with no committed dataset at all). `--dry-run` reports
  without deleting. Committed datasets are never removed; uncommitted
  staging of a live logical dataset is left to the next `append`'s own
  sweep.
- **Crate and command renamed to `genefold_vd`**: the binary is
  `genefold_vd` (`genefold` is retired); legacy flag aliases (`--data-path`,
  `--alpha`, `--db`) keep parsing.
- `open_db`/`verify_db` absolutize the base so every spawned handle writes
  CWD-independent artifact paths.

## 0.41.0 (2026-09-02)

- `genefold append` is transactional via **artifact generations**
  (genegraph-storage 0.27.0, #93 / RFC #81-P5): every append mints the next
  immutable generation `{dataset}__g{N+1}` and commits it by atomically
  publishing the generation's metadata file — the single commit pointer. A
  pre-commit crash leaves the previous generation fully queryable and the
  orphan invisible to discovery; re-running the same `append` sweeps the
  orphan and applies the batch exactly once. GC keeps the last two committed
  generations; the unsuffixed legacy build set counts as generation 0.
- Appending stats (`appended_since_recompute`, `recompute_count`) are shared
  atomics (`Arc`) on `ArrowSpaceMetadata` — clones observe the same
  counters; serde bridge persists them as plain JSON numbers.
- Discovery resolves the highest generation per logical dataset, immune to
  `created_at` clock skew; gen-qualified `--dataset` ids pin an exact
  generation, logical names ride the newest.
- Metadata publishes (`build` seed included) are atomic (tmp + fsync +
  rename) — a commit pointer is never observable half-written.

## 0.40.0

Append/new-records pipeline (#33): the store grows after its initial build.

### Added
- `genefold append --db <dir> --data-path <new.parquet>`: appends records with a
  λτ computed against the **current** Laplacian (the same machinery the query
  path uses), stores (record, λτ) in place, and keeps them immediately
  queryable — same process and after a fresh spawn.
- Recompute gate: the full Laplacian + spectrum rebuild from old+new rows only
  when pending rows reach `ceil(--recompute-ratio * committed)` (default 0.1)
  or `--force-recompute` is passed. Below the gate the graph artifacts stay
  untouched; at the gate the graph, spectrum, and λτ stats refresh from the
  larger corpus and the pending counter resets.
- `--allow-degenerate` stores rows whose λτ ~0 instead of failing with a
  typed error.
- Builder pins (#33-A): sampling 1.0 (`Simple(1.0)` — the upstream default
  subsampled to 60%) and dims reduction off (`with_dims_reduction(false,
  None)`); `--reduce-dim`/`--rp-eps` are inert.
- Metadata bookkeeping: `appended_since_recompute` / `recompute_count`
  (serde-default additions).
- In-place updates on the same `name_id` (no ancestry), artifacts-first /
  metadata-last write order: a crash mid-append fails spawn with a typed error
  and re-running the same `append` heals without losing the batch.
- `GraphLaplacian.nnodes` now derives from the persisted graph shape instead
  of `metadata.nrows` (required once nrows can exceed the graph after
  appends).

### Changed
- arrowspace 0.27.2 -> 0.27.3 (analysis/motives fixes; no genefold-facing
  API change).

**No format change**: the new metadata fields carry serde defaults; 0.31.x
databases load unchanged. Row indices are stable until the next recompute.

## 0.31.0

CLI hardening after the persistence/disaster-recovery protocol (#35):

### Added
- `genefold verify <db-dir>`: protocol invariants as a command — loads every
  registered artifact (typed errors, P6b), cross-checks shapes against
  metadata, and hashes artifacts before/after the reads to prove reads never
  mutate (P5). `--dataset <id>` selects an explicit dataset.
- `genefold list <db-dir>`: enumerates datasets (name_id, shape, created_at)
  deterministically.
- `genefold query --check`: spawn + artifact validation without scoring,
  for CI (rc 0 ok / rc 3 missing / rc 4 partial).
- `genefold query --json`: machine-readable results (indices, scores,
  latency) on stdout; logs stay on stderr.
- `--dataset <id>` on `query`, `run`, `verify`.

### Changed
- Query results print to stdout by default: `Top result: index=…, score=…`
  plus rank lines — the P1 `grep` contract is now the plain stdout output,
  no `RUST_LOG=trace` wrapper needed.
- `query --alpha` renamed to `--tau` (same semantics; `--alpha` still parses
  as an alias).
- `query --data-path` / `run --repo-dir` accept `--db` as an alias
  (build/query flag symmetry).
- Multi-dataset directories resolve deterministically (newest `created_at`,
  tie-break `name_id`) instead of `read_dir` order; a warning lists all
  candidates when N>1.

### Fixed
- Exit-code taxonomy: 0 ok / 1 generic / 2 usage (clap) / 3 DB or dataset
  missing / 4 DB corrupt or partial (P6b) / 5 no results. Healthchecks no
  longer string-match `Error: Query(Invalid(...))`.

**No format change**; 0.30.x databases are still loadable.

## 0.30.1

Post-tag fixes surfaced by the persistence protocol (see AGENTS.md):
`genefold run` panicked before anything could run, and two broken reload
paths in the `Database` surface. **No format change**; 0.30.0 databases
are still loadable.

### Fixes
- `genefold run` panicked on any invocation, with or without `-v`: the
  dead `RunArgs.verbose` field (bool) stole clap's arg id from the
  top-level verbosity flag (u8 count), so clap failed with "Mismatch
  between definition and access of `verbose`" and a downcast panic.
  Removed the field; verbosity is handled solely by the CLI-level flag.
  Regression-covered by `test_run_clap_parse_does_not_panic`.
- `db.adjacency()` / `db.laplacian()` on a spawned DB failed with
  `Serialization error: missing field 'base'`: they used genegraph's
  registry-based `load_sparse`, which parses `GeneMetadata` and cannot
  read genefold's `ArrowSpaceMetadata`. Switched to the registry-free
  `get_sparse` primitive (mirroring the query path). Regression-covered
  by `test_run_reload_sparse_artifacts_on_spawned_db`.

### Docs
- AGENTS.md: persistence protocol (P1 build/spawn-query, P2 re-spawn,
  P3 artifact reload, P4 shutdown/restart, P5 immutability) plus trapped
  regressions; README.md added with a pointer to the protocol.


Tracks the arrowspace 0.27 line with genegraph-storage 0.25. **No format
change: databases persisted by 0.28.0/0.29.x remain loadable.**

### Dependencies
- arrowspace 0.27.0 -> 0.27.2.
- genegraph-storage 0.20.0 -> 0.25.0.

### Fixes
- `query_eigen` on a DB spawned by the CLI (or `run`) panicked with
  "specified view is outside of the matrix range": `spawn()` built an
  ArrowSpace with empty `.data`, but `try_search_lambda_aware` iterates
  items via `get_item()` which reads `.data`. `spawn()` now loads
  `rawinput` (mirroring `seed()`), and persists lambdas are rescaled to
  their original range before re-normalisation. Regression-covered by
  `test_query_eigen_on_spawned_db_returns_top_hit`.


## 0.28.0

Tracks arrowspace 0.26 line. **Breaking release: persisted databases
from 0.24.x require a full rebuild after upgrading.**

### Storage (Workstream B, #23)
- genegraph-storage 0.20.0: artifacts are now written by genegraph's
  in-house `lancefmt` writer/reader (no datafusion, no cloud SDKs;
  dependency tree shrank ~70%). Databases persisted by <=0.13 releases
  must be rebuilt.
- All persistence now goes through `genegraph-storage` 0.13+ (Lance-backed);
  the vendored `src/persistence/lance.rs` fork is deleted.
- Sparse artifacts roundtrip their true shape via schema metadata (G10);
  dense/sparse/vector/index IO is registry-free (`put_*`/`get_*` primitives).
- `genegraph-storage` is temporarily a path dependency until 0.13.0 is
  published to crates.io.

### API (Workstream A, #23)
- arrowspace 0.27.0: `PipelineKind` enum replaces stringly-typed pipeline
  dispatch (upstream #154).
- **Signals surface removed** (dead `prebuilt_spectral` feature): `--signals` CLI
  flag, `with_spectral` usage, and the signals artifact save/load/registry are gone.
- arrowspace 0.26.14, smartcore 0.6.14; energy pipeline removed
  (eigen-only); `PipelineClap` has a single `Eigen` variant.
- Query surface is fallible: `try_prepare_query_item` /
  `try_search_lambda_aware`, errors mapped to `StorageError::QueryError`.
- Query dimension is validated before computation (G9, #21).
- Panicking config/metadata reads replaced with typed errors (G4).

### CLI & hygiene (Workstream C, #23)
- Failed builds/queries/runs exit non-zero (G1, #14).
- Server loop on tokio mpsc; async-correct file IO; panics replaced with
  typed errors (G6, #18).
- Leaf dependencies swept; rand 0.10; `object_store` removed; test dirs
  use `tempfile` (G8, #20).
