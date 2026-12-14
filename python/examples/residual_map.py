# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Find a correlation that disappears from both one-dimensional projections.

Run from the repository root with uv run python/examples/residual_map.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def sample(seed: int, candidates: int, strength: float) -> ld.Dataset:
    """Simulate a fully efficient detector with a known two-angle correlation."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, candidates)
    phi = rng.uniform(-np.pi, np.pi, candidates)
    modulation = 2 * x * np.sqrt(1 - x**2) * np.cos(phi)
    keep = rng.random(candidates) < (1 + strength * modulation) / (1 + abs(strength))
    return ld.Dataset.from_arrays(scalars={'x': x[keep], 'phi': phi[keep]})


def directions(n_x: int, n_phi: int) -> ld.Dataset:
    """Midpoints of equal solid-angle cells."""
    x = -1 + (np.arange(n_x) + 0.5) * 2 / n_x
    phi = -np.pi + (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    return ld.Dataset.from_arrays(scalars={'x': np.repeat(x, n_phi), 'phi': np.tile(phi, n_x)})


def draw(
    edges: list[np.ndarray], counts: np.ndarray, expected: np.ndarray, residuals: list[np.ndarray], output: Path
) -> None:
    """Put the two projections above maps of the same held-out rows."""
    fig, axes = plt.subplots(2, 2, height_ratios=[1, 1.65], figsize=(10.5, 6.1), layout='constrained')
    phi_edges, x_edges = edges
    degrees = np.rad2deg(phi_edges)
    for i, (ax, bins, label) in enumerate(
        zip(axes[0], [degrees, x_edges], [r'Azimuth $\phi$ (degrees)', r'$\cos\theta$'], strict=True)
    ):
        centers = (bins[:-1] + bins[1:]) / 2
        data = counts.sum(axis=1 - i)
        prediction = expected.sum(axis=1 - i)
        ax.errorbar(centers, data, yerr=np.sqrt(data), fmt='o', color='#21384e', ms=3.3, capsize=2)
        ax.stairs(prediction, bins, color='#007c73', lw=2, baseline=None)
        ax.set(xlabel=label, ylabel='Events per bin', xlim=(bins[0], bins[-1]))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)
    axes[0, 0].set_xticks([-180, -90, 0, 90, 180])
    axes[0, 1].set_xticks([-1, -0.5, 0, 0.5, 1])
    axes[0, 0].set_title('Azimuth alone', loc='left', weight='bold')
    axes[0, 1].set_title('Polar angle alone', loc='left', weight='bold')

    for ax, title, residual in zip(axes[1], ['Uniform prediction', 'With the correlation'], residuals, strict=True):
        mesh = ax.pcolormesh(degrees, x_edges, residual.T, vmin=-7, vmax=7, cmap='RdBu_r')
        ax.set(
            xlabel=r'Azimuth $\phi$ (degrees)',
            ylabel=r'$\cos\theta$',
            xticks=[-180, -90, 0, 90, 180],
            yticks=[-1, -0.5, 0, 0.5, 1],
        )
        ax.set_title(title, loc='left', weight='bold')
        ax.set_title(f'RMS {np.sqrt(np.mean(residual**2)):.2f}', loc='right', color='#415971', fontsize=10)
        ax.spines[:].set_visible(False)
    scale = fig.colorbar(mesh, ax=axes[1], orientation='horizontal', shrink=0.75, aspect=50, pad=0.05)
    scale.set_label(r'Deficit       $(N-\mu)/\sqrt{\mu}$       Excess')
    scale.outline.set_visible(False)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main(output: Path) -> None:
    training = sample(20, 8_000, 0.68)
    test = sample(21, 40_000, 0.68)
    x, phi = ld.scalar('x'), ld.scalar('phi')
    pattern = 2 * x * (1 - x**2).sqrt() * phi.cos()
    strength = ld.parameter('strength', initial=0.0, bounds=(-0.95, 0.95))
    model = ld.Model(1 + strength * pattern)
    mc = directions(32, 64)
    likelihood = ld.Likelihood([ld.NLL(model, data=training, accepted_mc=mc)])
    fit = likelihood.fit()
    if not fit.converged:
        message = 'The training fit did not converge.'
        raise RuntimeError(message)
    best = fit.named_parameters['strength']

    nx, ny = 32, 18
    phi_edges = np.linspace(-np.pi, np.pi, nx + 1)
    x_edges = np.linspace(-1, 1, ny + 1)
    edges = [phi_edges, x_edges]
    observed = test.joint_histogram([phi, x], bin_edges=edges).values
    flat = np.full(observed.shape, len(test) / observed.size)
    fine = directions(ny * 24, nx * 24)
    weights = fine.joint_histogram([phi, x], bin_edges=edges, weight=1 + best * pattern)
    expected = weights.values * (len(test) / weights.values.sum())
    null_residual = (observed - flat) / np.sqrt(flat)
    fit_residual = (observed - expected) / np.sqrt(expected)
    draw(edges, observed, expected, [null_residual, fit_residual], output)

    # Integrate each angular factor separately as a check of the midpoint approximation.
    mean_x = np.diff(-2 / 3 * (1 - x_edges**2) ** 1.5) / np.diff(x_edges)
    mean_phi = np.diff(np.sin(phi_edges)) / np.diff(phi_edges)
    reference = flat * (1 + best * np.outer(mean_phi, mean_x))
    np.testing.assert_allclose(expected, reference, rtol=1e-3)
    np.testing.assert_allclose(observed.sum(), len(test))
    for axis in (0, 1):
        np.testing.assert_allclose(expected.sum(axis=axis), flat.sum(axis=axis))
    print(f'{len(training):,} fit events, {len(test):,} test events, fitted correlation {best:.4f}.')
    print(
        f'Residual RMS {np.sqrt(np.mean(null_residual**2)):.3f} before, {np.sqrt(np.mean(fit_residual**2)):.3f} after.'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/residual-map.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
