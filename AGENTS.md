# Noodle FTS

Rust polymer field theory simulations with a Python API via PyO3.

## Development

- Run `uv sync` to build and install `pynoodle` with system OpenBLAS. Both `uv sync` and `uv run` rebuild the extension after Rust edits.
- Run `cargo test` and `uv run pytest` before committing.
- Check Rust with `cargo fmt --check` and `cargo clippy --all-features -- -D warnings`.
- Check Python with `uv run ruff check` and `uv run ruff format --check`.

## Implementation

- Rust simulation state lives in `src/system/`, solvers in `src/solvers/`, and iteration steps in `src/updaters/`.
- Keep PyO3 bindings in `src/python/` in sync with `pynoodle/_core.pyi` and public exports in `pynoodle/__init__.py`.
- Field arrays match the mesh shape. Monomer IDs can be noncontiguous.
- `system.get_fields()` and `system.get_concentrations()` return copies. Use setters or `updater.step(system)` to change Rust state.
- Use absolute Python imports and unquoted type hints where possible. Never use `from __future__ import annotations`.

## Tests

- Cover new functionality and edge cases in Rust `#[cfg(test)]` modules or Python `tests/` as appropriate.
- Use `float_cmp::assert_approx_eq!` for Rust floating-point comparisons. Check analytical limits, physical constraints, and convergence where applicable.
- Reuse pytest fixtures. Give tests descriptive names and omit docstrings on test functions and classes.
