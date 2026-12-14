# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Rotate spin-one amplitudes and decay directions into the same frame.

Run from the repository root with uv run python/examples/frame_rotation.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np

states = (-1, 0, 1)


def rotation(beta: ld.Expr) -> ld.Expr:
    return ld.matrix([[ld.WignerD(1, m, n).d(beta=beta) for n in states] for m in states])


def decay(axis: ld.Vec3) -> ld.Expr:
    theta = axis.costheta().acos()
    return ld.vector([ld.WignerD(1, m, 0).D(alpha=axis.phi(), beta=theta).conj() for m in states])


def check_rotation(original: ld.Expr, consistent: ld.Expr) -> None:
    """Test the complex amplitude on random directions, including outside the plotted slice."""
    rng = np.random.default_rng(331)
    v = rng.normal(size=(3, 1000))
    v /= np.linalg.norm(v, axis=0)
    events = ld.Dataset.from_arrays(
        scalars={'x': v[0], 'y': v[1], 'z': v[2], 'beta': rng.uniform(-np.pi, np.pi, v.shape[1])}
    )
    values = events.evaluate({'old': original, 'new': consistent})
    np.testing.assert_allclose(values['old'], values['new'], atol=1e-12, rtol=0)
    print(f'Largest amplitude discrepancy {np.max(np.abs(values["old"] - values["new"])):.2e}')


def clean(ax: plt.Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor='#182b3a')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', lw=0.8)


def main(output: Path) -> None:
    h = ld.vector([0.3j, 1.0, 0.5 + 0.1j]).normalize()
    beta = ld.scalar('beta')
    d = rotation(beta)
    rotated = d.H @ h
    x, y, z = ld.scalar('x'), ld.scalar('y'), ld.scalar('z')
    axis = ld.Vec3(x, y, z)
    prime = ld.Vec3(beta.cos() * x - beta.sin() * z, y, beta.sin() * x + beta.cos() * z)
    original = h @ decay(axis)
    consistent = rotated @ decay(prime)
    partial = h @ decay(prime)

    check_rotation(original, consistent)

    angles = np.deg2rad(np.arange(181))
    basis = ld.Dataset.from_arrays(scalars={'beta': angles})
    fractions = basis.evaluate({str(m): rotated[i].norm_sqr() for i, m in enumerate(states)}, real=True)
    np.testing.assert_allclose(sum(fractions.values()), 1.0, atol=1e-13, rtol=0)
    tilt = np.deg2rad(55)
    psi = np.linspace(0, 2 * np.pi, 361)
    directions = ld.Dataset.from_arrays(
        scalars={
            'x': np.sin(psi),
            'y': np.zeros_like(psi),
            'z': np.cos(psi),
            'beta': np.full_like(psi, tilt),
        },
    )
    curves = directions.evaluate(
        {
            'Original': original.norm_sqr(),
            'Rotate both': consistent.norm_sqr(),
            'Angles only': partial.norm_sqr(),
        },
        real=True,
    )
    np.testing.assert_allclose(curves['Original'], curves['Rotate both'], atol=2e-14)

    fig = plt.figure(figsize=(10.3, 4.5), layout='constrained')
    weights = fig.add_subplot(121)
    for (label, f), color in zip(fractions.items(), ['#58699e', '#007c73', '#c05e22'], strict=True):
        weights.plot(np.rad2deg(angles), f, color=color, lw=2.3, label=rf'$m={label}$')
        weights.scatter(55, f[55], color=color, zorder=3, edgecolor='white', s=45)
    weights.axvline(55, ls=':', color='#74869b', ymax=0.85)
    weights.set(
        xlabel=r'Axis rotation $\beta$ (degrees)',
        ylabel='Component fraction',
        xlim=(0, 180),
        ylim=(0, 1),
        xticks=[0, 30, 60, 90, 120, 150, 180],
    )
    weights.set_title('Spin components change', weight='bold', loc='left')
    weights.legend(frameon=False, ncols=3, loc='upper center', fontsize=9)
    clean(weights)

    cut = fig.add_subplot(122, projection='polar')
    cut.set(theta_offset=np.pi / 2, theta_direction=-1)
    cut.plot(psi, curves['Original'], color='#273654', lw=3, label='Original')
    cut.plot(psi, curves['Rotate both'], color='#24b5a0', lw=1.8, ls='--', label='Rotate both')
    cut.plot(psi, curves['Angles only'], color='#bd521c', lw=2, ls=':', label='Angles only')
    cut.set(ylim=(0, 1), yticks=[0.5, 1], rlabel_position=112)
    cut.grid(color='#d1dce4')
    cut.spines['polar'].set_visible(False)
    cut.tick_params(colors='#415971', labelsize=9)
    cut.set_title(r'Intensity at $\beta=55^\circ$', weight='bold', pad=12)
    cut.legend(loc='upper center', bbox_to_anchor=(0.5, -0.07), ncols=3, frameon=False, fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/frame-rotation.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
