//! duva-style process-level harness for the #45 concurrency contract
//! (issue work item 7). All existing tests are in-process; these run the
//! real `genefold_vd` binary (`CARGO_BIN_EXE_genefold_vd`) so locks, GC
//! windows and SIGKILL landings are exercised across process boundaries,
//! the way a live deployment fails.
//!
//! State-class assertions only: no timing lotteries, no sleeps. Seed 3407.

use std::io::BufRead;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use smartcore::linalg::basic::arrays::Array2;
use smartcore::linalg::basic::matrix::DenseMatrix;

pub const NROWS: usize = 150;
pub const NCOLS: usize = 65;
pub const SEED: u64 = 3407;

/// An isolated environment: one temp dir (held for the whole test), the
/// release binary, and unique dataset names.
pub struct GenefoldEnv {
    pub bin: PathBuf,
    pub dir: PathBuf,
    // Keeps the temp directory alive for the whole test (dropped with self).
    _tmp: tempfile::TempDir,
    counter: AtomicU64,
}

/// The outcome of a CLI `build`: row 0 of the fixture, as a JSON array
/// (the P1 query vector).
pub struct BuiltFixture {
    pub query_vec: String,
}

impl GenefoldEnv {
    pub fn new(tag: &str) -> Self {
        let tmp = tempfile::Builder::new()
            .prefix(&format!("gfvd_conc_{tag}_"))
            .rand_bytes(8)
            .tempdir()
            .expect("temp dir for the process harness");
        Self {
            bin: PathBuf::from(env!("CARGO_BIN_EXE_genefold_vd")),
            dir: tmp.path().to_path_buf(),
            _tmp: tmp,
            counter: AtomicU64::new(0),
        }
    }

    pub fn unique(&self, tag: &str) -> String {
        format!("{tag}_{}", self.counter.fetch_add(1, Ordering::SeqCst))
    }

    /// Write a `{tag}.lance` fixture through the library's own writer, so
    /// the CLI build reads the same artifact format production does.
    ///
    /// Rows are tight gaussian cliques (σ=0.3) around well-separated grid
    /// centroids (spacing 20.0 across the first dims) — the same shape as
    /// the in-process fixture generator, which is what makes the λτ
    /// self-hit (P1 top-1) contract hold. Row `i` belongs to clique
    /// `i % 6`, so appended rows join the same cliques as the base build.
    fn write_fixture(
        &self,
        tag: &str,
        rows: usize,
        seed: u64,
        first_index: usize,
    ) -> (PathBuf, Vec<f64>) {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};

        let cliques = 6usize;
        let spacing = 20.0f64;
        let grid = (cliques as f64).sqrt().ceil() as usize; // 3 x 2 grid
        let mut centroids = vec![0.0f64; cliques * NCOLS];
        for i in 0..cliques {
            centroids[i * NCOLS] = (i % grid) as f64 * spacing;
            centroids[i * NCOLS + 1] = (i / grid) as f64 * spacing;
            centroids[i * NCOLS + 2] = (i % 3) as f64 * spacing * 0.8;
        }

        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
        let noise = Normal::new(0.0, 0.3).expect("clique normal");
        let mut data = vec![0.0f64; rows * NCOLS];
        for r in 0..rows {
            let clique = (first_index + r) % cliques;
            for c in 0..NCOLS {
                data[r * NCOLS + c] = centroids[clique * NCOLS + c] + noise.sample(&mut rng);
            }
        }
        let matrix = DenseMatrix::<f64>::from_iterator(
            data.iter().copied(),
            rows,
            NCOLS,
            0, // row-major: data[..NCOLS] is exactly logical row 0
        );
        let path = self.dir.join(format!("{tag}.lance"));
        tokio::runtime::Runtime::new()
            .expect("fixture runtime")
            .block_on(async {
                <genefold_vd::persistence::LanceStorage as genefold_vd::persistence::StorageBackend>::save_dense_to_file(&matrix, &path)
                    .await
                    .expect("fixture must save");
            });
        (path, data)
    }

    /// `genefold_vd build` of a fresh 150x65 fixture with the protocol
    /// hyperparameters (eps 0.5, k 5, topk 3, seed 3407 — see AGENTS.md).
    pub fn build_fixture(&self, tag: &str) -> BuiltFixture {
        let (input, data) = self.write_fixture(tag, NROWS, SEED, 0);
        let name = self.unique(tag);
        let out = self.run(&[
            "build",
            "--data-path",
            input.to_str().unwrap(),
            "--out-dir",
            self.dir.to_str().unwrap(),
            "--name",
            &name,
            "--clustering-seed",
            "3407",
            "--eps",
            "0.5",
            "--k",
            "5",
            "--topk",
            "3",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "fixture build must succeed; stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        BuiltFixture {
            query_vec: serde_json::to_string(&data[..NCOLS]).expect("query json"),
        }
    }

    /// Append a fresh 10x65 batch fixture through the CLI; returns its path
    /// (the batch rows live at indices NROWS + batch_index * 10).
    pub fn append_fixture(&self, tag: &str) -> PathBuf {
        let (path, _data) = self.write_fixture(tag, 10, SEED + 1, NROWS);
        path
    }

    /// Run the binary to completion with the given arguments.
    pub fn run(&self, args: &[&str]) -> Output {
        Command::new(&self.bin)
            .args(args)
            .env("RUST_LOG", "warn")
            .output()
            .expect("binary must spawn")
    }

    /// Spawn the binary with stderr piped (for log-line observation).
    pub fn spawn_bg(&self, args: &[&str], rust_log: &str) -> Child {
        Command::new(&self.bin)
            .args(args)
            .env("RUST_LOG", rust_log)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("binary must spawn")
    }

    /// Query the environment's default dataset; returns (exit code, stdout).
    pub fn query(&self, query_vec: &str) -> (Option<i32>, String) {
        let out = self.run(&[
            "query",
            "--data-path",
            self.dir.to_str().unwrap(),
            "--query-vec",
            query_vec,
            "--tau",
            "0.7",
        ]);
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
        )
    }

    /// Verify the default-resolved dataset; asserts rc 0 (all committed
    /// generations complete, hashes stable) and returns the resolved id.
    pub fn verify_ok(&self) -> String {
        let out = self.run(&["verify", self.dir.to_str().unwrap()]);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert_eq!(
            out.status.code(),
            Some(0),
            "verify must pass (no partial/mixed commit); stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        stdout
    }

    /// `genefold list` — one `name nrowsxncols` line per committed dataset.
    pub fn list(&self) -> Vec<(String, usize)> {
        let out = self.run(&["list", self.dir.to_str().unwrap()]);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        stdout
            .lines()
            .filter_map(|l| {
                let cols: Vec<&str> = l.split_whitespace().collect();
                if cols.len() >= 2 && cols[1].contains('x') {
                    let dims: Vec<&str> = cols[1].split('x').collect();
                    Some((cols[0].to_string(), dims[0].parse().ok()?))
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Parse the P1 stdout contract: `Top result: index=N, score=X`.
pub fn top1(stdout: &str) -> (usize, f64) {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("Top result:"))
        .unwrap_or_else(|| panic!("stdout must carry the top result line, got: {stdout:?}"));
    let index: usize = line
        .split("index=")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| panic!("top result line must parse, got: {line:?}"));
    let score: f64 = line
        .split("score=")
        .nth(1)
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or_else(|| panic!("top result score must parse, got: {line:?}"));
    (index, score)
}

/// Read the child's stderr until `marker` appears, then SIGKILL it and reap.
/// Returns false when the child exited before the marker was seen (the race
/// a cached small build loses legitimately).
pub fn kill_after_log_line(child: &mut Child, marker: &str) -> bool {
    let stderr = child.stderr.take().expect("stderr piped");
    for line in std::io::BufReader::new(stderr).lines() {
        let Ok(line) = line else { break };
        if line.contains(marker) {
            child.kill().expect("SIGKILL must succeed");
            let _ = child.wait();
            return true;
        }
    }
    let _ = child.wait();
    false
}
