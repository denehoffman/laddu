# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Test how an omitted or extra partial wave changes a fitted intensity.

Run from the repository root with uv run python/examples/wave_stability.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def clean(ax: plt.Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor='#182b3a')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', lw=0.8)


def main(output: Path) -> None:
    rng = np.random.default_rng(240)
    low = -0.48
    cosine = rng.uniform(low, 1, 14000)
    true_p, true_d = 0.32, 0.28
    amplitude = 1 + true_p * cosine + true_d * (3 * cosine**2 - 1) / 2
    keep = rng.random(len(cosine)) < (amplitude / (1 + true_p + true_d)) ** 2
    data = ld.Dataset.from_arrays(scalars={'x': cosine[keep]})
    edges = np.linspace(low, 1, 5001)
    nodes = (edges[1:] + edges[:-1]) / 2
    mc = ld.Dataset.from_arrays(scalars={'x': nodes})

    x = ld.scalar('x')
    p = ld.parameter('p', initial=0.1, bounds=(-0.75, 0.75))
    d = ld.parameter('d', initial=0.0, bounds=(-0.6, 0.6))
    f = ld.parameter('f', initial=0.0, bounds=(-0.5, 0.5))
    sp = 1 + p * x
    spd = sp + d * (3 * x**2 - 1) / 2
    spdf = spd + f * (5 * x**3 - 3 * x) / 2
    waves = {'SP': sp, 'SPD': spd, 'SPDF': spdf}
    fits: list[ld.FitResult] = []
    for name, wave in waves.items():
        model = ld.Model(wave.norm_sqr())
        fit = ld.Likelihood([ld.NLL(model, data=data, accepted_mc=mc)]).fit(
            terminators=[ld.ganesh.LBFGSBInfNormGTerminator(eps_abs=1e-4)]
        )
        if not fit.converged or fit.covariance is None:
            message = f'Inspect the {name} fit.'
            raise RuntimeError(message)
        fits.append(fit)

    # Each larger model can recover the preceding fit by setting one coefficient to zero.
    tolerance = 1e-6
    if np.any(np.diff([fit.objective for fit in fits]) > tolerance):
        message = 'Check fit convergence before interpreting changes between wave sets.'
        raise RuntimeError(message)
    draw(waves, fits, true_p, true_d, low, output)


def draw(
    waves: dict[str, ld.Expr], fits: list[ld.FitResult], true_p: float, true_d: float, low: float, output: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 4.1), width_ratios=[1.15, 0.84, 1.1], layout='constrained')
    spectrum, yields, plane = axes
    grid = np.linspace(-1, 1, 401)
    scan = ld.Dataset.from_arrays(scalars={'x': grid})
    spectrum.axvspan(-1, low, color='#e5edf4')
    spectrum.text(-0.74, 2.2, 'No data', color='#526b7b', ha='center', fontsize=9)
    truth = (1 + true_p * grid + true_d * (3 * grid**2 - 1) / 2) ** 2
    spectrum.plot(grid, truth, color='#192f48', ls='--', lw=1.4, label='Input', zorder=4)
    ring = np.linspace(0, 2 * np.pi, 100)
    unit = np.array([np.cos(ring), np.sin(ring)])
    colors = ['#c1541a', '#007c73', '#77519a']
    for i, ((name, wave), fit, color) in enumerate(zip(waves.items(), fits, colors, strict=True)):
        curve = ld.Model(wave.norm_sqr()).evaluate(scan, parameters=fit.named_parameters, real=True)
        spectrum.plot(grid, curve, color=color, lw=2, label=name)
        p = fit.named_parameters['p']
        errors = fit.named_errors
        if errors is None:
            message = 'A covariance is required to compare waves.'
            raise RuntimeError(message)
        ratio = p**2 / 3
        error = 2 * abs(p) * errors['p'] / 3
        yields.errorbar(i, 100 * ratio, yerr=100 * error, fmt='o', color=color, capsize=4, ms=6)
        print(f'{name}: P/S = {100 * ratio:.2f} +/- {100 * error:.2f}%, AIC = {fit.aic:.2f}')
        if 'd' in fit.parameter_names:
            pair = ['p', 'd']
            center = fit.values_for(pair)
            matrix = fit.covariance_for(pair)
            ellipse = np.linalg.cholesky(matrix) @ unit + center[:, None]
            correlation = fit.correlation_for(pair)[0, 1]
            plane.fill(*ellipse, color=color, alpha=0.18)
            plane.plot(*ellipse, color=color, label=rf'{name}  $\rho={correlation:.2f}$')
            plane.scatter(*center, s=23, color=color)

    spectrum.set_title('Same angular sample', loc='left', weight='bold')
    spectrum.set(xlabel=r'$\cos\theta$', ylabel='Intensity with S fixed to 1', xlim=(-1, 1), ylim=(0, 2.8))
    spectrum.legend(frameon=False, ncols=2, loc='upper left', fontsize=8.5)
    yields.axhline(100 * true_p**2 / 3, color='#192f48', ls='--', label='Input')
    yields.set(xticks=range(3), xticklabels=list(waves), xlim=(-0.5, 2.5), ylim=(0, 12), ylabel='Integrated P / S (%)')
    yields.set_title('Extracted P intensity', loc='left', weight='bold')
    plane.scatter(true_p, true_d, s=75, color='#182b3a', marker='*', label='Input')
    plane.set(xlabel='P coefficient', ylabel='D coefficient', ylim=(0.17, 0.37), xlim=(0.2, 0.42))
    plane.legend(frameon=False, fontsize=8.5, loc='upper right')
    plane.set_title('Parameter correlations', loc='left', weight='bold')
    for ax in axes:
        clean(ax)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/wave-stability.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
