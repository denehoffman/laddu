# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Rotate a two-wave interference pattern by changing one relative phase.

Run from the repository root with uv run python/examples/angular_maps.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke


def main(output: Path) -> None:
    phi_edges = np.linspace(-np.pi, np.pi, 361)
    mu_edges = np.linspace(-1, 1, 182)
    azimuth = (phi_edges[:-1] + phi_edges[1:]) / 2
    mu = (mu_edges[:-1] + mu_edges[1:]) / 2
    phi_grid, mu_grid = np.meshgrid(azimuth, mu)
    angles = ld.Dataset.from_arrays(scalars={'phi': phi_grid.ravel(), 'cosine': mu_grid.ravel()})

    cosine = ld.scalar('cosine')
    phi = ld.scalar('phi')
    s = ld.spherical_harmonic(0, 0, costheta=cosine, phi=phi)
    d = ld.spherical_harmonic(2, 2, costheta=cosine, phi=phi)
    phase = ld.parameter('phase', initial=0.0)
    model = ld.Model((s + 0.8 * ld.cis(phase) * d).norm_sqr())

    separate = ld.Model(s.norm_sqr() + (0.8 * d).norm_sqr())
    baseline = separate.evaluate(angles, real=True).reshape(phi_grid.shape)
    middle = len(mu) // 2

    for degrees in (0, 90, 180):
        angle = np.deg2rad(degrees)
        values = model.evaluate(angles, parameters={'phase': angle}, real=True)
        intensity = values.reshape(phi_grid.shape)
        equator = intensity[middle]

        fig = plt.figure(figsize=(10.5, 3.8), layout='constrained')
        sky = fig.add_subplot(121, projection='mollweide')
        mesh = sky.pcolormesh(phi_edges, np.arcsin(mu_edges), intensity, cmap='viridis', vmin=0, vmax=0.35)
        sky.set_xticks(np.deg2rad([-120, -60, 0, 60, 120]))
        sky.set_yticks(np.deg2rad([-60, -30, 0, 30, 60]))
        sky.tick_params(axis='x', labelcolor='white', labelsize=8)
        for tick in sky.get_xticklabels():
            tick.set_path_effects([withStroke(linewidth=2, foreground='#193346')])
        sky.tick_params(axis='y', labelsize=8)
        sky.grid(color='white', lw=0.55, alpha=0.55)
        sky.set_title(rf'Angular intensity  ·  $\delta = {degrees}^\circ$', weight='bold', loc='left', pad=14)
        bar = fig.colorbar(mesh, ax=sky, orientation='horizontal', shrink=0.8, pad=0.08, aspect=36)
        bar.outline.set_visible(False)

        cut = fig.add_subplot(122)
        cut.plot(np.rad2deg(azimuth), equator, lw=2.2, color='#007c73', label='Coherent')
        cut.plot(np.rad2deg(azimuth), baseline[middle], color='#bd521c', ls='--', label='Incoherent')
        cut.set(
            xlabel=r'Azimuth $\phi$ (degrees)',
            ylabel='Intensity',
            xlim=(-180, 180),
            ylim=(0, 0.44),
            xticks=[-180, -90, 0, 90, 180],
            yticks=[0, 0.1, 0.2, 0.3, 0.4],
        )
        cut.set_title(r'Along the equator  ·  $\theta=90^\circ$', weight='bold', loc='left')
        cut.spines[['top', 'right']].set_visible(False)
        cut.spines[['left', 'bottom']].set_color('#99abb6')
        cut.grid(axis='y', color='#e0e9ef')
        cut.legend(loc='upper center', ncols=2, frameon=False, fontsize=9)
        fig.savefig(output / f'angular-map-{degrees}.png', dpi=180, facecolor='white')
        plt.close(fig)

        # Compare with the explicit spherical harmonics and their full angular integral.
        y00 = 1 / np.sqrt(4 * np.pi)
        y22 = np.sqrt(15 / (32 * np.pi)) * (1 - mu_grid**2) * np.exp(2j * phi_grid)
        reference = np.abs(y00 + 0.8 * np.exp(1j * angle) * y22) ** 2
        np.testing.assert_allclose(intensity, reference, atol=1e-13)
        np.testing.assert_allclose(4 * np.pi * intensity.mean(), 1 + 0.8**2, atol=1e-8, rtol=0)
        print(f'{degrees:3d} degrees, integrated intensity = {4 * np.pi * intensity.mean():.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/angular-maps'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args.output)
