# Contributing to GeneFold-VD Community

GeneFold-VD Community is an open-source project maintained by **GENEFOLD AI LTD**.
These guidelines follow the contribution rules used by
[arro-server](https://github.com/Genefold/arro-server/blob/main/.github/CONTRIBUTING.md).

## Open-source and voluntary contributions

GeneFold-VD Community is free and open-source software licensed under the
[Apache License, Version 2.0](../LICENSE).

**Contributions are accepted on a voluntary basis only.**
By submitting any contribution (code, documentation, tests, bug reports,
suggestions, or any other material) to this repository, you acknowledge
and agree that:

1. **No compensation or employment relationship.** No contributor is
   entitled to payment, remuneration, equity, or any other form of
   compensation from GENEFOLD AI LTD in connection with contributions made
   to this project. Contributing does not create an employment, contractor,
   partnership, or agency relationship of any kind.
2. **No claims on contributions.** Once submitted and merged, contributions
   become part of the project and are released under the Apache-2.0
   License. Contributors waive any claim to exclusive ownership over their
   contribution as it relates to the combined Work. You retain credit as
   an author in the project's commit history.
3. **Contribution licensing.** Unless you explicitly state otherwise in
   writing at the time of submission, any Contribution intentionally
   submitted for inclusion in this Work shall be licensed to GENEFOLD AI
   LTD and all downstream recipients under the terms of the Apache
   License, Version 2.0, without additional terms or conditions. This is
   consistent with Section 5 of the Apache-2.0 License.
4. **Originality.** You confirm that your Contribution is your original
   work, or that you have the necessary rights to submit it, and that it
   does not knowingly infringe any third-party intellectual property rights.
5. **No warranty.** Contributions are provided "AS IS", without warranty
   of any kind. GENEFOLD AI LTD reserves the right to accept, reject,
   modify, or remove any contribution at its sole discretion.

## How to contribute

### Reporting issues

- Search [existing issues](https://github.com/Genefold/genefold-vd-community/issues)
  before opening a new one.
- Use the relevant issue template and a clear, descriptive title.
- Include reproduction steps, expected behaviour, actual behaviour and
  your environment: Rust version, operating system, package versions and
  relevant build flags.
- Use synthetic or shareable data. Remove credentials and private data
  from logs and reproduction material.

### Submitting a pull request

1. Fork the repository and create a branch from `main`.
2. Link the relevant issue and keep each PR focused on one logical change.
3. Follow the existing Rust style and the development instructions in
   [AGENTS.md](../AGENTS.md).
4. Write or update tests for changed behaviour. Reproduce a bug with a
   failing test before fixing it. Use seed `3407` for new randomised tests.
5. Run the applicable checks:

   ```sh
   cargo fmt --all --check
   cargo clippy --locked --workspace --all-targets -- -D warnings
   cargo test --locked --workspace --release
   cargo deny --locked check licenses
   ```

6. For dependency changes, also run `cargo deny --locked check advisories`.
   Report outstanding findings explicitly; do not silently suppress them.
7. For storage, query or runner changes, execute the persistence protocol
   in [AGENTS.md](../AGENTS.md). Linux is the deployment target.
   Windows is not supported.
8. Update documentation and the changelog where relevant. Documentation-only
   changes do not require new tests or a full test run.
9. Complete the PR template, including acceptance of these guidelines and
   the licence, and open the PR against `main`.

### Commit message convention

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>(<scope>): <short summary>

[optional body]
[optional footer]
```

Common types: `feat`, `fix`, `docs`, `test`, `chore`, `refactor`, `perf`.

### Code of conduct

All contributors are expected to engage respectfully. Harassment,
discrimination, or disruptive behaviour will not be tolerated and may
result in removal from the project.

## Questions

Open an [issue](https://github.com/Genefold/genefold-vd-community/issues)
with your question.

GENEFOLD AI LTD reserves the right to update these contribution terms at
any time. The version in effect at the time of your submission applies to
that submission.
