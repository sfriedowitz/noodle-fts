# Noodle FTS

[![CI](https://github.com/sfriedowitz/noodle-fts/actions/workflows/ci.yml/badge.svg)](https://github.com/sfriedowitz/noodle-fts/actions/workflows/ci.yml)

Polymer field-theoretic simulations in Rust and Python.

## Building a system

Create the domain and configure the mixture before constructing the system.

```python
from pynoodle import Domain, Interaction, LamellarCell, Mesh, Mixture, Monomer, Point, System

domain = Domain(Mesh(64), LamellarCell(10.0))
species = [Point(Monomer(3, 1.0), 0.75), Point(Monomer(9, 1.0), 0.25)]
interaction = Interaction()
interaction.set_chi(3, 9, 0.5)
mixture = Mixture(species, interaction)
system = System(domain, mixture)
```

You can also use `mixture = Mixture(species)` and call
`mixture.set_interaction(3, 9, 0.5)`. Python copies the interactions into the
mixture and the domain and mixture into each system. Changing the mixture
affects only systems you build from it afterward.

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

