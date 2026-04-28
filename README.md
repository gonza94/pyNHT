# Nested Head-Tail (NHT) Models

A Python library for accelerator beam-dynamics studies implementing Burov-style Nested Head-Tail models.

## Goals

- Clean, tested CPU reference implementation
- Optional GPU acceleration (JAX, CuPy)
- Differentiable physics core for optimization
- Compatibility with existing Mathematica notebooks
- Clear separation of physics from diagnostics

## Quick Start

```bash
source /Users/gonza839/pynht/bin/activate
/Users/gonza839/pynht/bin/python -m pytest tests/
```

## Project Structure

```
nht/              # Core library
    core.py         # Physics kernels
    backends/       # NumPy, JAX, CuPy backends
    solvers.py      # Eigenvalue & time-domain solvers
    impedance.py    # Wake & impedance models
    basis.py        # Basis functions
    diagnostics.py  # Post-processing
    plotting.py     # Visualization

tests/            # Unit & regression tests
examples/         # Worked examples
mathematica_notebooks/  # Physics reference
literature/       # Papers & notes
docs/             # Theory & implementation notes
```

## Key Concepts

- **Head-Tail modes**: Transverse oscillation modes coupled by wakefields
- **Synchrotron sidebands**: Modulation by RF bucket dynamics
- **Beam coupling impedance**: Source of collective interactions
- **Mode coupling instability**: Threshold for instability growth

## Design Principles

1. **Backend-agnostic core**: Physics code works with NumPy, JAX, or CuPy
2. **Differentiable physics**: Matrix assembly supports autodiff; mode sorting does not
3. **Convention-explicit**: All sign/normalization choices documented
4. **Test-driven**: Every formula translated from notebooks has a test

## Dependencies

**Core:**
- numpy, scipy, matplotlib, pytest

**Optional:**
- jax, jaxlib (differentiable backend)
- cupy (GPU NumPy backend)

## Documentation

- `docs/theory_notes.md` — Model overview and conventions
- `docs/implementation_notes.md` — Code architecture
- `mathematica_notebooks/README.md` — Notebook index
- `literature/README.md` — Reference papers
