# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Disentangle an intrinsic Gaussian width from detector resolution.

Run from the repository root with uv run python/examples/width_profile.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def draw(
    widths: np.ndarray,
    resolutions: np.ndarray,
    surfaces: list[np.ndarray],
    error: float,
    best: ld.FitResult,
    refitted: np.ndarray,
    profile: np.ndarray,
    fixed: np.ndarray,
    output: Path,
) -> None:
    """Compare likelihood contours and the two one-dimensional scans."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), layout='constrained')
    for ax, delta, title in zip(
        axes[:2], surfaces, ['Signal sample alone', f'Calibration ± {error:.1f} MeV'], strict=True
    ):
        ax.contourf(
            widths,
            resolutions,
            delta,
            levels=[-1e-6, 1, 4, 9, 16, 36],
            colors=['#007566', '#50afa0', '#9ad6cc', '#c8e9e5', '#eaf6f4'],
        )
        ax.contour(widths, resolutions, delta, levels=[1, 4, 9], colors='#19716f', linewidths=0.65)
        ax.set(xlim=(0, 5.1), ylim=(1, 5.6), xticks=range(6), yticks=range(1, 6))
        ax.set_title(title, weight='bold', loc='left')
    axes[0].set_ylabel('Detector resolution (MeV)')
    axes[1].plot(widths, refitted, '--', color='#172944', lw=1.6, label='Best resolution')
    param = best.named_parameters
    axes[1].scatter(
        param['intrinsic'], param['detector'], s=52, c='#f19441', edgecolor='white', zorder=4, label='Joint fit'
    )
    axes[1].legend(loc='lower left', frameon=False, fontsize=9)

    scan = axes[2]
    scan.plot(widths, fixed, ls='--', color='#bd521c', label='Fixed', lw=1.9)
    scan.plot(widths, profile, color='#007566', label='Refitted', lw=2.3)
    scan.axhline(1, color='#63798a', ls=':', lw=1.2)
    scan.fill_between(widths, profile, 1, where=profile < 1, interpolate=True, color='#b8e5dc')
    scan.set(ylabel=r'Change in $-2\log\mathcal{L}$', ylim=(0, 6), xlim=(0, 5.1), xticks=range(6))
    scan.set_title('Width scan', weight='bold', loc='left')
    scan.legend(frameon=False, title='Resolution', title_fontsize=9, fontsize=9, loc='upper left')
    for ax in axes:
        ax.set_xlabel('Intrinsic width (MeV)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
        ax.set_axisbelow(True)
        ax.grid(color='#e0e9ef', lw=0.65)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main(output: Path) -> None:
    rng = np.random.default_rng(435)
    signal_width, resolution = 3.0, 4.0
    offsets = rng.normal(0, np.hypot(signal_width, resolution), 700)
    data = ld.Dataset.from_arrays(scalars={'offset': offsets})
    grid = np.linspace(-35, 35, 1024)
    mc = ld.Dataset.from_arrays(scalars={'offset': grid})

    x = ld.scalar('offset')
    intrinsic = ld.parameter('intrinsic', initial=2.5, bounds=(0, 7))
    detector = ld.parameter('detector', initial=4.0, bounds=(0.5, 7))
    variance = intrinsic**2 + detector**2
    model = ld.Model((-0.5 * x**2 / variance).exp())
    term = ld.NLL(model, data=data, accepted_mc=mc)
    spectrum = ld.Likelihood([term])
    widths = np.linspace(0, 5.1, 171)
    resolutions = np.linspace(1.0, 5.6, 145)
    surface = np.array([[spectrum.value({'intrinsic': w, 'detector': r}) for w in widths] for r in resolutions])
    for error in (0.2, 0.5, 1.0):
        print(f'Calibration uncertainty {error:.1f} MeV')
        scan_resolution(term, spectrum, widths, resolutions, surface, error, output)


def scan_resolution(
    term: ld.NLL,
    spectrum: ld.Likelihood,
    widths: np.ndarray,
    resolutions: np.ndarray,
    surface: np.ndarray,
    error: float,
    output: Path,
) -> None:
    control = ld.GaussianLikelihoodTerm('detector', observed=4.0, sigma=error, name='resolution')
    joint = ld.Likelihood([term, control])
    best = joint.fit()
    if not best.converged:
        message = 'The calibrated fit did not converge.'
        raise RuntimeError(message)
    print('Best widths (MeV)', best.named_parameters)

    scan = joint.profile(
        'intrinsic',
        grid=widths,
        fit=best,
        terminators=[ld.ganesh.LBFGSBInfNormGTerminator(eps_abs=1e-3)],
    )
    if scan.failures:
        message = f'Inspect failed grid points {scan.failures}'
        raise RuntimeError(message)
    profile = scan.delta_objective
    refitted = scan.parameter_values['detector']
    fixed = np.array([joint.value({'intrinsic': w, 'detector': best.named_parameters['detector']}) for w in widths])
    fixed -= best.objective

    surface = surface - spectrum.value(best.named_parameters)
    calibrated = surface + ((resolutions[:, None] - 4.0) / error) ** 2
    destination = output / f'width-profile-{error:.1f}.png'
    draw(widths, resolutions, [surface, calibrated], error, best, refitted, profile, fixed, destination)

    # Optimizing over the resolution must at least match both the fixed and gridded choices.
    if np.any(profile > np.minimum(fixed, calibrated.min(axis=0)) + 1e-5):
        message = 'A profile fit missed a lower objective on the grid.'
        raise RuntimeError(message)
    for r in (2.0, 3.0, 4.0):
        point = {'intrinsic': np.sqrt(25 - r**2), 'detector': r}
        np.testing.assert_allclose(spectrum.value(point), spectrum.value({'intrinsic': 0.0, 'detector': 5.0}))
        np.testing.assert_allclose(joint.value(point) - spectrum.value(point), ((r - 4.0) / error) ** 2, atol=1e-8)
    for label, delta in [('Fixed', fixed), ('Refitted', profile)]:
        inside = widths[delta <= 1]
        print(f'{label} grid range at delta Q <= 1 is {inside.min():.2f} to {inside.max():.2f} MeV.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/width-profile'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args.output)
