# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Fit a decay curve and propagate parameter errors to its predicted mean.

Run from the repository root with uv run python/examples/decay_fit.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def check_gradient(grid: np.ndarray, gradient: np.ndarray, model: ld.Model, fit: ld.FitResult) -> None:
    """Check automatic differentiation against the three analytic derivatives."""
    params = fit.named_parameters
    tau = params['lifetime']
    exponential = np.exp(-grid / tau)
    derivatives = {
        'amplitude': exponential,
        'lifetime': params['amplitude'] * exponential * grid / tau**2,
        'baseline': np.ones_like(grid),
    }
    reference = np.column_stack([derivatives[name] for name in model.parameter_names])
    np.testing.assert_allclose(gradient, reference, atol=1e-12)


def main(output: Path) -> None:
    rng = np.random.default_rng(72)
    time = np.linspace(0.0, 6.0, 26)
    error = 0.035 + 0.025 * np.exp(-time / 2)
    measured = 1.4 * np.exp(-time / 1.6) + 0.15 + rng.normal(0, error)
    data = ld.Dataset.from_arrays(scalars={'time': time, 'observed': measured, 'sigma': error})

    t = ld.scalar('time')
    amplitude = ld.parameter('amplitude', initial=1.0)
    lifetime = ld.parameter('lifetime', initial=1.0, bounds=(0.1, 10.0))
    baseline = ld.parameter('baseline', initial=0.0)
    model = ld.Model(amplitude * (-t / lifetime).exp() + baseline)
    likelihood = ld.Likelihood([ld.GaussianNLL(model, data=data)])
    fit = likelihood.fit()
    if not fit.converged:
        message = 'The decay fit did not converge.'
        raise RuntimeError(message)
    print(fit.named_parameters, fit.named_errors)

    grid = np.linspace(0, 6, 301)
    points = ld.Dataset.from_arrays(scalars={'time': grid})
    curve, band = model.evaluate_with_uncertainty(points, fit=fit)

    prediction = model.evaluate(data, parameters=fit.named_parameters, real=True)
    pulls = (measured - prediction) / error

    fig, axes = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1], figsize=(8.4, 5.3), layout='constrained')
    top, bottom = axes
    top.errorbar(time, measured, yerr=error, fmt='o', ms=4, capsize=2, color='#182b3a', label='Measurements')
    top.plot(grid, curve, lw=2.2, color='#007c73', label='Fit')
    top.fill_between(grid, curve - band, curve + band, color='#a5dfd7', label=r'Mean $\pm 1\sigma$')
    top.set_ylabel('Signal (a.u.)')
    top.set_title('Exponential decay with a baseline', weight='bold', loc='left')
    top.legend(frameon=False)
    bottom.axhspan(-1, 1, color='#e6eef4')
    bottom.axhline(0, lw=1, color='#7a8e9c')
    bottom.vlines(time, 0, pulls, color='#bd521c')
    bottom.scatter(time, pulls, color='#bd521c', s=20)
    bottom.set(xlabel=r'Time ($\mu$s)', ylabel='Pull', ylim=(-3, 3), yticks=[-2, 0, 2])
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)

    np.testing.assert_allclose(pulls @ pulls, fit.objective)
    _, gradient = model.value_and_gradient(points, parameters=fit.named_parameters, real=True)
    cov = fit.covariance_for(model.parameter_names)
    np.testing.assert_allclose(band**2, np.sum((gradient @ cov) * gradient, axis=1))
    check_gradient(grid, gradient, model, fit)
    print(f'Chi-square = {fit.objective:.3f} for {len(data) - len(fit.values)} degrees of freedom')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/decay-fit.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
