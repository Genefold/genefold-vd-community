# Genefold-vd Community

> Context Database. Better semantics. Vector database with native spectral support

## Self-hosted Context Retrieval

GeneFold-VD aims to be the best database for long-lived, searchable context
built from embeddings. It is an open-source spectral vector database that
builds signal graphs from embedding vectors and answers λτ-indexed similarity
queries. This allow flexible reuse for applications to retrieve relevant records
instead of resending full context histories. It stores vectors, graph artifacts
and eigenvalues in Lance-backed collections. Its CLI supports ingestion, transactional updates,
removal, compaction and verification; an optional read-only TCP server
exposes query and graph data.

This is the Community version and has the best performance possible for a feature-space
spectral database using a dual-space approach. The commercial version leverages
an embedding kernel for enhanced performance (~300 millisec cap for concurrent reads/writes).

## Build

```sh
git clone https://github.com/Genefold/genefold-vd-community.git
cd genefold-vd-community
cargo build --locked --release --workspace
```

The CLI and TCP server are written to `target/release/`.

## Example: searchable context

Keep decisions, task notes and other useful history as searchable records.
Generate an embedding for each record with your chosen model. Build a spectral
index and append new records as the history grows:

```sh
genefold_vd build --data-path context.parquet --out-dir ./context-db \
  --name project-context --clustering-seed 3407 --recompute-strategy manual
genefold_vd append --db ./context-db --data-path new-records.parquet
genefold_vd query --db ./context-db --query-vec "[...]" --tau 0.7
```

Use the query result indices to fetch the matching source records, then add
only the relevant records to the model prompt. Keep the row-to-record mapping
in your application and update it if you compact the database, because
compaction renumbers live rows.

Retrieving a smaller set of records can reduce prompt tokens and model cost
compared with resending a full history. Measure retrieval quality and token
use on your data. GeneFold-VD provides vector storage and spectral search;
your application handles embedding, source-record lookup and prompt assembly.

## Research basis

The [Spectral Indexing preprint](https://arxiv.org/abs/2606.21535) reports
improved Head-Tail coherence and semantic alignment over purely geometric
retrieval in its benchmark and industrial evaluations. The [Graph Wiring
preprint](https://zenodo.org/records/23686688) gives a theoretical separation
result and a controlled experiment where feature-space structure improves
Top-1 accuracy under a specified relevance model. The [Cosine Is Not Semantics
draft](https://zenodo.org/records/23311459) describes spectral-kernel
properties and an implementation contract.

Work on short model contexts and searchable records also motivates this use
case: [You don't need long context](https://arxiv.org/abs/2611.05306) and
[You Don't Need Long Context, You Need the Record](https://arxiv.org/abs/2611.39334).
Together, these papers provide a research basis for spectral retrieval and
searchable context. Their results apply to the settings they tested. Measure
retrieval quality and model cost on your corpus.

With the `manual` recomputation strategy, new rows receive spectral scores
against the existing graph. Appends still write a new storage generation.
Without `manual`, the default strategy recomputes after 10% growth. Explicit
`append --recompute` and physical compaction rebuild the spectrum. See
[COMMANDS.md](COMMANDS.md).

## Platform support

The system is POSIX-based. The cross-process advisory locks (`flock`) that
make `append`/`remove`/`compact`/`ingest`/`gc` transactional exist only on
POSIX platforms. **Windows is not supported** (decision recorded in #59);
the Windows CI leg runs basic compile/test checks only, with no support
guarantee. Supported platforms: Linux and macOS. If Windows support is ever
adopted, the route is an upstream `LockFileEx` implementation
(tuned-org-uk/genegraph-storage#124) plus un-gating the `#[cfg(unix)]`
tests.

## CLI

```bash
$ genefold_vd build   --data-path <input> --out-dir <db-dir> --name <name> --clustering-seed 3407
$ genefold_vd append  --db <db-dir> --data-path <new.parquet>   # λτ append; spectrum recomputes at the growth gate
$ genefold_vd ingest  --vectors <file> --db <db-dir>            # bootstrap-or-append: no verb to choose (#52)
$ genefold_vd query   --db <db-dir> --query-vec "[..., ...]" --tau 0.7        # top-k on stdout; --json for machines
$ genefold_vd verify  <db-dir>                                                # P5/P6b invariants: artifacts load, reads never mutate
$ genefold_vd list    <db-dir>                                                # datasets in a directory (deterministic order)
$ genefold_vd gc      <db-dir> [--dry-run]                                    # sweep orphaned artifact sets (crashed builds)
$ genefold_vd run     --db <db-dir> --mode interactive   # info / files / adjacency / laplacian / lambdas / query
$ genefold-vd-server --db <db-dir> --port 8080           # TCP query server (see "Server" below)
```

Legacy aliases keep parsing: `--data-path` (query/run) and `--alpha` (query).
Exit codes: 0 ok / 1 generic / 2 usage / 3 DB missing / 4 DB corrupt (partial,
P6b) / 5 no results — healthchecks are scriptable without string matching.

Full command reference with the calibrated `tests/data` fixture and the
persistence-protocol walkthrough lives in [`COMMANDS.md`](COMMANDS.md).

## Server

The `server` subpackage (`genefold-vd-server`) serves a seeded database
over TCP: newline-delimited JSON in, one JSON reply per request out.
Commands are answered by the same in-process dispatch the library uses, so
the wire surface cannot drift from `genefold_vd query`. The server is
read/query only; mutations stay with the CLI commands.

```sh
# 1. Bind a seeded DB (any --out-dir produced by `build`/`ingest`).
genefold-vd-server --db ./db --host 127.0.0.1 --port 8080

# 2. Send commands — one JSON object per line (vector must match the
#    dataset dimension; here: row 0 of the build input):
printf '{"cmd":"ping"}\n{"cmd":"query","vector":[0.1,0.2],"tau":0.7}\n{"cmd":"lambdas"}\n' \
  | nc 127.0.0.1 8080
```

Reply shapes:

```text
{"ok":true,"data":"pong"}
{"ok":true,"data":{"results":[{"index":0,"score":1.0}]}}
{"ok":true,"data":{"count":1000,"values":[...]}}
{"ok":false,"error":"..."}        # typed failure; the server stays alive
```

Verbs: `ping`, `metadata`, `adjacency`, `laplacian`, `lambdas`, `query`
(`vector` required, `tau` optional — CLI default 0.62, valid range
`[0, 1]`, outside it a typed `{"ok":false}`), `shutdown`
(answered, then the process exits). Queries use the persisted `topk` and
answer `{"ok":true,"data":{"results":[]}}` for empty result sets. CSR
matrices travel as `{"shape":[r,c],"nnz":n,"indptr":[...],"indices":[...],
"data":[...],"order":"row"}`.

Operating posture:

- **Snapshot at startup.** The server resolves the dataset generation
  once, at spawn, and serves that snapshot for the life of the process.
  A later `append`/`remove`/`compact` mints a new generation; the running
  server does not follow it. Restart the server to serve the new
  generation.
- **Localhost trust.** The transport has no authentication, no timeouts,
  and no rate limits. Any client that can reach the port can send
  `shutdown` and stop the process. Keep the default `127.0.0.1` bind; do
  not expose the socket on a public interface. Request lines are capped
  at 1 MiB; replies are unbounded by design (a `laplacian` reply carries
  the full matrix).
- **One queue.** A single in-process dispatch answers all connections in
  FIFO order. A slow full-scan query delays the commands behind it,
  including `shutdown`. `adjacency` and `laplacian` re-read the artifact
  on each request; `query` uses the instance-cached Laplacian.
- **Shutdown is not idempotent.** The first `shutdown` is answered and
  the process exits. A second client racing it gets a typed
  `server dropped the response` error; the process still exits.

## Persistence

Artifacts are written with genegraph-storage's registry-free Lance IO
(`src/persistence`) and registered under `ArrowSpaceMetadata`. All read
paths must go through the registry-free `get_*` primitives; genegraph's
`load_*` methods parse `GeneMetadata` and are incompatible with this
registry.

Before any release, and after any change touching storage, querying, or
the runner, execute the persistence protocol (build, re-spawn, reload,
shutdown/restart, artifact immutability) documented in
[`AGENTS.md`](AGENTS.md).

## Tests

```sh
cargo test --locked --workspace --release
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

## Licence

The Community library and TCP server are licensed under
[Apache-2.0](LICENSE). Dependencies retain their respective licences.
