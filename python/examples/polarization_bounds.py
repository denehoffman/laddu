# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Bound a helicity interference pattern over uncertain beam polarizations.

Run from the repository root with uv run python/examples/polarization_bounds.py.
"""

from __future__ import annotations

import argparse
from itertools import pairwise, product
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

LINEAR = (0.25, 0.75)
CIRCULAR = (-0.5, 0.5)
INK = '#182b3a'
TEAL = '#007c73'
RUST = '#bd521c'


def photon_model() -> ld.Model:
    """Fix the helicity amplitudes at one point in phase space."""
    linear = ld.scalar('beam_polarization')
    circular = ld.scalar('beam_circular_polarization')
    phi = ld.scalar('polarization_angle')
    rho = 0.5 * ld.matrix(
        [
            [1 + circular, -linear * ld.cis(-2 * phi)],
            [-linear * ld.cis(2 * phi), 1 - circular],
        ]
    )
    rho = rho.named('photon density').verify(ld.MatrixChecks(psd=True, trace=1))
    return ld.Model(rho.quadratic_form(ld.vector([1.0, 0.5j])))


def enclose(model: ld.Model, low: float, high: float) -> tuple[float, float]:
    scalars = {
        'beam_polarization': LINEAR,
        'beam_circular_polarization': CIRCULAR,
        'polarization_angle': (low, high),
    }
    return model.evaluate_bounded(event_bounds={'scalars': scalars}, real=True)


def scan(model: ld.Model, phi: np.ndarray, linear: float, circular: float) -> np.ndarray:
    events = ld.Dataset.from_arrays(
        scalars={
            'beam_polarization': np.full_like(phi, linear),
            'beam_circular_polarization': np.full_like(phi, circular),
            'polarization_angle': phi,
        },
    )
    intensity = model.evaluate(events, real=True)
    expected = 5 / 8 + 3 / 8 * circular - 0.5 * linear * np.sin(2 * phi)
    np.testing.assert_allclose(intensity, expected, atol=1e-14, rtol=1e-13)
    return intensity


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc='left', fontsize=12, color=INK, weight='bold', pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)


def main(output: Path) -> None:
    model = photon_model()
    edges = np.linspace(0, np.pi, 25)
    limits = np.array([enclose(model, a, b) for a, b in pairwise(edges)])
    # Cross-check each enclosure with independent scans at the four corners.
    angles = np.linspace(edges[:-1], edges[1:], 31, axis=1)
    for linear, circular in product(LINEAR, CIRCULAR):
        values = scan(model, angles.ravel(), linear, circular).reshape(angles.shape)
        if np.any(values < limits[:, :1] - 1e-14) or np.any(values > limits[:, 1:] + 1e-14):
            msg = 'An intensity is outside its angular enclosure.'
            raise RuntimeError(msg)

    fig, (plane, curve) = plt.subplots(1, 2, figsize=(10, 3.7), width_ratios=[1, 1.55], layout='constrained')
    style(plane, 'Allowed beam settings')
    x = np.linspace(-1, 1, 601)
    plane.fill_between(x, np.sqrt(1 - x * x), color='#e5edf4')
    plane.plot(x, np.sqrt(1 - x * x), color='#58758e', linewidth=1.6)
    plane.add_patch(
        Rectangle(
            (CIRCULAR[0], LINEAR[0]),
            CIRCULAR[1] - CIRCULAR[0],
            LINEAR[1] - LINEAR[0],
            facecolor='#b6e6dc',
            edgecolor=TEAL,
            linewidth=1.6,
        )
    )
    plane.text(0, 0.5, 'Checked box', ha='center', va='center', color=INK, weight='bold')
    plane.text(0, 0.84, r'$P_L^2+P_C^2\leq 1$', ha='center', color=INK)
    plane.set(aspect='equal', xlim=(-1.03, 1.03), ylim=(0, 1.05), xlabel=r'Circular $P_C$', ylabel=r'Linear $P_L$')

    style(curve, 'Intensity across the checked box')
    curve.stairs(
        limits[:, 1],
        np.rad2deg(edges),
        baseline=limits[:, 0],
        fill=True,
        facecolor='#b6e6dc',
        edgecolor=TEAL,
        linewidth=0.8,
        label='Certified bounds',
    )
    phi = np.linspace(0, np.pi, 361)
    for pc, color, line in [(CIRCULAR[1], INK, '-'), (CIRCULAR[0], RUST, '--')]:
        plane.scatter(pc, 0.5, color=color, s=44, zorder=3)
        curve.plot(np.rad2deg(phi), scan(model, phi, 0.5, pc), line, color=color, lw=2.2, label=rf'$P_C={pc:+.1f}$')
    curve.set(
        xlim=(0, 180),
        xticks=np.arange(0, 181, 30),
        ylim=(0, 1.25),
        xlabel=r'Polarization angle $\Phi$ (degrees)',
        ylabel=r'$\mathcal{A}^\dagger\rho^\gamma\mathcal{A}$',
    )
    curve.legend(loc='upper left', frameon=False, fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Intensity over all angles {enclose(model, 0, np.pi)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/polarization-bounds.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
