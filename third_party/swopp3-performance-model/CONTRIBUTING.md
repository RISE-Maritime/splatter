# Contributing

Thanks for your interest in the SWOPP3 Performance Model. Contributions —
bug reports, fixes, documentation, and improvements — are welcome.

## Reporting issues

Please open a [GitHub issue](../../issues) and include enough detail to
reproduce the problem: inputs used, expected vs. actual output, platform, and
versions (Rust / Python).

## Development

```bash
# Run the Rust test suite (unit + doc tests)
cargo test -p swopp3_performance_model

# Build the C ABI shared library and header
cargo build -p swopp3_performance_model_ffi --release

# Build a Python wheel (needs maturin)
cd py && maturin build --release
```

The model output is pinned by golden-value tests in `core/src/lib.rs`. If you
intentionally change the physics, update those expected values in the same
commit and explain the change in the pull request.

## Pull requests

- Keep changes focused; one logical change per PR.
- Make sure `cargo test` and `cargo build` pass for all crates.
- Run `cargo fmt` before submitting.
- By contributing, you agree that your contributions are licensed under the
  Apache License 2.0 (see [`LICENSE`](LICENSE)).
