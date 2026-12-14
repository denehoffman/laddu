"""Contract checks for an installed laddu Python distribution artifact."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

FIXTURE = Path(__file__).with_name('fixtures') / 'backend_exports.json'


def expected_exports() -> dict[str, list[str]]:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def assert_runtime_surface(module: ModuleType, expected_backend: str) -> None:
    actual_backend = module.backend()
    if actual_backend != expected_backend:
        message = f'{module.__name__}.backend() returned {actual_backend!r}, expected {expected_backend!r}'
        raise AssertionError(message)

    capabilities = module.capabilities()
    if capabilities['backend'] != expected_backend:
        message = (
            f"{module.__name__}.capabilities()['backend'] returned "
            f'{capabilities["backend"]!r}, expected {expected_backend!r}'
        )
        raise AssertionError(message)
    if capabilities['mpi'] is not (expected_backend == 'mpi'):
        message = f'{module.__name__} reported inconsistent MPI capability'
        raise AssertionError(message)

    for domain, names in expected_exports().items():
        missing = [name for name in names if not hasattr(module, name)]
        if missing:
            message = f'{module.__name__} is missing {domain} exports: {", ".join(missing)}'
            raise AssertionError(message)

    vector = module.Vec4(4.0, 1.0, 2.0, 0.5)
    invariant = vector.m2()
    if not isinstance(invariant, module.Expr) or not invariant.equation():
        message = f'{module.__name__}.Vec4 failed its installed expression smoke test'
        raise AssertionError(message)


def assert_distribution_contents(distribution: str, module: ModuleType) -> None:
    metadata = importlib.metadata.distribution(distribution)
    # Cargo uses SemVer prereleases, while maturin writes PEP 440 metadata.
    prerelease = {'alpha': 'a', 'beta': 'b', 'rc': 'rc'}
    version = re.sub(
        r'-(alpha|beta|rc)\.(\d+)(?=$|\+)',
        lambda match: prerelease[match[1]] + match[2],
        module.__version__,
    )
    if version != metadata.version:
        message = f'{module.__name__} crate version {module.__version__!r} differs from distribution version {metadata.version!r}'
        raise AssertionError(message)
    files = tuple(metadata.files or ())
    if not files:
        message = f'{distribution} has no installed file inventory'
        raise AssertionError(message)

    module_leaf = module.__name__.split('.')[-1]
    native_suffixes = ('.so', '.pyd', '.dylib')
    if not any(module_leaf in path.name and path.name.endswith(native_suffixes) for path in files):
        message = f'{distribution} does not contain the native module {module.__name__}'
        raise AssertionError(message)
    shared = Path(__file__).resolve().parents[2] / 'crates/laddu/stubs'
    installed = {path.name: path for path in files if path.parts[:-1] == (module_leaf,)}
    for stub in (*shared.glob('*.pyi'), shared / 'py.typed'):
        if stub.name not in installed or installed[stub.name].read_binary() != stub.read_bytes():
            message = f'{distribution} has missing or stale type information in {module_leaf}/{stub.name}'
            raise AssertionError(message)

    particle_stub = installed['particles.pyi']
    declarations = set(
        re.findall(r'^([A-Z][A-Z0-9_]*): Final\[Particle\]$', particle_stub.read_text(encoding='utf-8'), re.MULTILINE)
    )
    particles = {name for name, value in vars(module.particles).items() if isinstance(value, module.Particle)}
    if 'PHOTON' not in particles or declarations != particles:
        message = (
            f'{distribution} particle stub differs from the runtime catalog. '
            f'Missing declarations: {sorted(particles - declarations)}. '
            f'Extra declarations: {sorted(declarations - particles)}.'
        )
        raise AssertionError(message)


def check_installed_artifact(module_name: str, backend: str, distribution: str) -> None:
    module = importlib.import_module(module_name)
    assert_runtime_surface(module, backend)
    assert_distribution_contents(distribution, module)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True)
    parser.add_argument('--backend', choices=('local', 'mpi'), required=True)
    parser.add_argument('--distribution', required=True)
    args = parser.parse_args()
    check_installed_artifact(args.module, args.backend, args.distribution)


if __name__ == '__main__':
    main()
