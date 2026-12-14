# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Recover the rotation of a complex coupling without fitting a line shape.

Run from the repository root with uv run python/examples/phase_motion.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def uncertainties(z: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propagate each Cartesian covariance to intensity and phase."""
    vectors = np.column_stack([z.real, z.imag])
    d_intensity = 2 * vectors
    d_phase = np.column_stack([-z.imag, z.real]) / np.abs(z[:, None]) ** 2

    def error(jacobian: np.ndarray) -> np.ndarray:
        return np.sqrt(np.einsum('ni,nij,nj->n', jacobian, cov, jacobian))

    return error(d_intensity), np.rad2deg(error(d_phase))


def draw(
    centers: np.ndarray, z: np.ndarray, cov: np.ndarray, grid: np.ndarray, truth: np.ndarray, output: Path
) -> None:
    """Use the same mass colors for the two projections and the complex plane."""
    colors = plt.get_cmap('plasma')(np.linspace(0.05, 0.86, len(centers)))
    fig, axes = plt.subplot_mosaic(
        [['power', 'plane'], ['phase', 'plane']], width_ratios=[1, 1.1], figsize=(10.4, 5.15), layout='constrained'
    )
    power, phase, plane = axes['power'], axes['phase'], axes['plane']
    errors, angles = uncertainties(z, cov)
    power.plot(grid, np.abs(truth) ** 2, '--', color='#63798a', label='Generated curve')
    phase.plot(grid, np.angle(truth, deg=True), '--', color='#63798a')
    power.errorbar(centers, np.abs(z) ** 2, yerr=errors, fmt='none', ecolor='#405978', capsize=0)
    phase.errorbar(centers, np.angle(z, deg=True), yerr=angles, fmt='none', ecolor='#405978', capsize=0)
    power.scatter(centers, np.abs(z) ** 2, c=colors, s=28, zorder=3, edgecolor='#2a3641', linewidths=0.45)
    phase.scatter(centers, np.angle(z, deg=True), c=colors, s=28, zorder=3, edgecolor='#2a3641', linewidths=0.45)
    power.set(ylabel=r'$|c|^2$', ylim=(0, None))
    power.set_title('Independent mass bins', weight='bold', loc='left')
    power.legend(frameon=False, fontsize=9, loc='upper left')
    power.tick_params(labelbottom=False)
    phase.set(xlabel='Pair mass (GeV)', ylabel='Phase (degrees)', ylim=(0, 180), yticks=[0, 45, 90, 135, 180])

    plane.plot(truth.real, truth.imag, '--', color='#63798a', lw=1.4)
    plane.plot(z.real, z.imag, color='#a2aeba', lw=0.85)
    circle = np.linspace(0, 2 * np.pi, 101)
    unit = np.array([np.cos(circle), np.sin(circle)])
    for point, matrix, color in zip(z, cov, colors, strict=True):
        ellipse = np.linalg.cholesky(matrix) @ unit
        plane.fill(point.real + ellipse[0], point.imag + ellipse[1], color=color, alpha=0.28)
        plane.plot(point.real + ellipse[0], point.imag + ellipse[1], color=color, lw=0.9)
    plane.scatter(z.real, z.imag, c=colors, s=22, edgecolor='#2a3641', linewidths=0.45, zorder=3)
    for mass, offset in [(0.835, (-47, 18)), (0.895, (-7, -38)), (0.955, (35, 20))]:
        i = np.argmin(np.abs(centers - mass))
        plane.annotate(
            f'{centers[i]:.3f}',
            xy=(z[i].real, z[i].imag),
            xytext=offset,
            textcoords='offset points',
            ha='center',
            fontsize=9,
            color='#182b3a',
            arrowprops={'arrowstyle': '-', 'color': '#597384', 'shrinkB': 11},
        )
    plane.set(xlabel=r'Re $c$', ylabel=r'Im $c$', aspect='equal', xlim=(-0.36, 0.36), ylim=(0, 0.65))
    plane.set_title('Phase motion by mass (GeV)', weight='bold', loc='left')
    for ax in axes.values():
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e9ef', lw=0.8)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main(output: Path) -> None:
    rng = np.random.default_rng(704)
    m0, width, strength = 0.896, 0.048, 0.58
    mass = rng.uniform(0.80, 0.99, 90_000)
    phi = rng.uniform(-np.pi, np.pi, len(mass))
    amplitude = strength * m0 * width / (m0**2 - mass**2 - 1j * m0 * width)
    probability = np.abs(1 + amplitude * np.exp(1j * phi)) ** 2 / (1 + strength) ** 2
    keep = rng.random(len(phi)) < probability
    data = ld.Dataset.from_arrays(scalars={'mass': mass[keep], 'phi': phi[keep]})

    angles = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    mc = ld.Dataset.from_arrays(scalars={'phi': angles})
    limit = 0.70
    c = ld.cparameter('wave', initial=0j, bounds=(-limit, limit))
    model = ld.Model((1 + c * ld.cis(ld.scalar('phi'))).norm_sqr())
    edges = np.linspace(0.80, 0.99, 20)
    slices = data.bin_by(ld.scalar('mass'), bins=ld.Bin(edges))
    estimates, covariances = [], []
    for region in slices:
        term = ld.NLL(model, data=region.dataset, accepted_mc=mc)
        fit = ld.Likelihood([term]).fit(terminators=[ld.ganesh.LBFGSBGTerminator(eps_abs=1e-4)])
        if not fit.converged or fit.covariance is None:
            message = f'Inspect mass bin {region.index} before plotting.'
            raise RuntimeError(message)
        pair = ['wave real', 'wave imag']
        estimates.append(complex(*fit.values_for(pair)))
        covariances.append(fit.covariance_for(pair))
    z = np.asarray(estimates)
    cov = np.stack(covariances)
    centers = ld.Axis(ld.scalar('mass'), edges=edges).centers

    # Check the fit against a separate estimate from the first Fourier moment.
    moments = np.array([np.exp(-1j * region.dataset.column('phi')).mean() for region in slices])
    predicted = z / (1 + np.abs(z) ** 2)
    counts = np.array([len(region.dataset) for region in slices])
    np.testing.assert_array_equal(counts.sum(), len(data))
    np.testing.assert_allclose(predicted, moments, atol=4 / np.sqrt(counts.min()), rtol=0)
    ordered_values = np.column_stack([z.real, z.imag])
    if np.any(np.abs(ordered_values) >= limit):
        message = f'Boundary solution at {np.max(np.abs(ordered_values))}'
        raise RuntimeError(message)

    grid = np.linspace(edges[0], edges[-1], 500)
    truth = strength * m0 * width / (m0**2 - grid**2 - 1j * m0 * width)
    draw(centers, z, cov, grid, truth, output)
    peak = np.argmax(abs(z))
    print(f'{len(data):,} events, {len(slices)} fits. Largest amplitude at {centers[peak]:.3f} GeV is {z[peak]:.3f}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/phase-motion.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
