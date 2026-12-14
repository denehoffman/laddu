# Installation

`laddu` supports Python 3.11 and newer.

## Standard installation

```bash
uv add laddu
```

The standard distribution includes local CPU, JIT, and WGPU support. Inspect what is available on the current machine rather than assuming a device exists:

```python
import laddu as ld

print(ld.__version__)
print(ld.backend())
print(ld.capabilities())
print(ld.gpu.devices())
```

## MPI installation

Install an MPI implementation and its development headers, then install the MPI extra:

```bash
uv add "laddu[mpi]"
mpiexec -n 4 python analysis.py
```

All ranks execute the same script. Dataset traversal, reductions, likelihood values, and gradients are distributed; guard rank-zero-only output with `execution.rank == 0`.

## Development checkout

Install Rust 1.96 or newer, `uv`, and `just`, then use the repository recipes directly:

```bash
git clone https://github.com/denehoffman/laddu.git
cd laddu
just python-dev
just example-quick cpu
```

The recipes create and use a project-local `.venv`. The optional `nix develop`
shell provides the toolchain and native MPI, Vulkan, and GPU dependencies, but
the recipes do not depend on Nix.

`just python-dev-debug` shortens edit/build cycles. Use a release build before benchmarking.

All three distributions ship the same generated type stubs, including overloads.
A plain `maturin develop` installs the stubs in the checkout. No extra flags are needed.

When you change the Python bindings, `just python-dev` and `just python-dev-debug`
refresh the stubs from PyO3 before installing the extension. `just check-python-types`
does the same and checks the examples against the installed package. The pre-commit
hook also refreshes the stubs, and CI checks that they are current. Include any changes
under `crates/laddu/stubs/` with the bindings. To change how argument types select
a return type, edit `scripts/python_stubs.py`.

Run `just test-python` to exercise both pytest and unittest-style Python tests, and
`just docs-build` to check every documentation page with Sphinx warnings treated as errors.

```{tip}
Record `laddu.backend()`, `laddu.capabilities()`, `repr(execution)`, package versions, and random seeds with every analysis result.
```
