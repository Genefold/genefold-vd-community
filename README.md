# GeneFold-VD Community

An Apache-2.0 vector database powered by ArrowSpace. Builds a
signal graph from an eigen-decomposed vector dataset, persists the
`rawinput`/`adjacency`/`laplacian`/`lambdas` artifacts to a Lance-backed
collection, and answers λτ indexed queries.

## Build

```sh
git clone https://github.com/Genefold/genefold-vd-community.git
cd genefold-vd-community
cargo build --locked --release --workspace
```

The CLI and TCP server are written to `target/release/`.

## Compute your spectral index once

Select the `manual` recomputation strategy when building a collection to
reuse its spectral graph as you append compatible vectors:

```sh
genefold_vd build --data-path <input.parquet> --out-dir <db-dir> \
  --name <name> --clustering-seed 3407 --recompute-strategy manual
genefold_vd append --db <db-dir> --data-path <new.parquet>
```

New rows receive spectral scores against the existing graph. Appends still
write a new storage generation. Without `manual`, the default strategy
recomputes after 10% growth. Explicit `append --recompute` and physical
compaction rebuild the spectrum. See [COMMANDS.md](COMMANDS.md).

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
