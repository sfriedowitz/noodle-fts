# Noodle FTS

[![CI](https://github.com/sfriedowitz/noodle-fts/actions/workflows/ci.yml/badge.svg)](https://github.com/sfriedowitz/noodle-fts/actions/workflows/ci.yml)

Polymer field-theoretic simulations in Rust and Python.

## Development

Requires [uv](https://docs.astral.sh/uv/), Python 3.12+, [Rust](https://rustup.rs/), and OpenBLAS.

```sh
uv sync          # Install pynoodle and build the Rust extension
uv run pytest    # Python tests
cargo test       # Rust tests
uv build --wheel # Build a wheel in dist/
```

After Rust edits, `uv sync` and `uv run` rebuild the extension automatically.

## References

1) [Polymer Self-Consistent Field Theory (PSCF)](https://github.com/dmorse/pscfpp/tree/master)
2) [The Equilibrium Theory of Inhomogeneous Polymers](https://academic.oup.com/book/34783)
3) [Field-Theoretic Simulations in Soft Matter and Quantum Fluids](https://academic.oup.com/book/45705)

