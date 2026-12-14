# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Use ensemble slice sampling to distinguish uncertainty in the mean from future measurement noise.

Run from the repository root with uv run python/examples/posterior_prediction.py.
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
    rng = np.random.default_rng(874)
    time = np.linspace(0, 2.8, 22)
    future = np.linspace(3.2, 7.2, 10)
    noise = 0.07

    def measure(t: np.ndarray) -> np.ndarray:
        return 1.3 * np.exp(-t / 1.8) + 0.22 + rng.normal(0, noise, len(t))

    y = measure(time)
    unseen = measure(future)
    data = ld.Dataset.from_arrays(scalars={'time': time, 'observed': y, 'sigma': np.full_like(time, noise)})

    t = ld.scalar('time')
    scale = ld.parameter('scale', initial=1.2)
    log_tau = ld.parameter('log_tau', initial=0.5)
    floor = ld.parameter('floor', initial=0.2)
    model = ld.Model(scale * (-t / log_tau.exp()).exp() + floor)
    target = ld.Likelihood(
        [
            ld.GaussianNLL(model, data=data),
            ld.GaussianPrior('log_tau', mean=np.log(2.0), sigma=0.6, name='time prior'),
            ld.GaussianPrior('scale', mean=1.0, sigma=0.6, name='scale prior'),
            ld.GaussianPrior('floor', mean=0.2, sigma=0.3, name='baseline prior'),
        ]
    )
    fit = target.fit()
    if not fit.converged:
        message = 'Fit the observed decay before starting the ensemble.'
        raise RuntimeError(message)
    walkers = target.walker_positions(fit.values, 16, scale=0.05, seed=87)
    config = ld.ganesh.ESSConfig(sampling_plan=ld.ganesh.SamplingPlan(warmup=250, draws=600))
    result = target.sample(ld.ganesh.ESSInit(walkers), config=config, seed=752)
    ensemble = ld.Ensemble.from_mcmc(result, discard=0)
    tau = np.exp(result.trace('log_tau')).ravel()
    baseline = result.trace('floor').ravel()
    grid = np.linspace(0, 7.35, 201)
    points = ld.Dataset.from_arrays(scalars={'time': grid})
    curves = model.evaluate(points, parameters=ensemble, real=True)
    replicas = curves + rng.normal(0, noise, curves.shape)
    mean_band = np.quantile(curves, [0.05, 0.50, 0.95], axis=0)
    predictive_band = np.quantile(replicas, [0.05, 0.95], axis=0)

    # Check the batch against individual calls by parameter name.
    for row, curve in zip(ensemble.draws[:10], curves[:10], strict=True):
        parameters = dict(zip(ensemble.parameter_names, row, strict=True))
        prediction = model.evaluate(points, parameters=parameters, real=True)
        np.testing.assert_allclose(curve, prediction, atol=1e-12)
    np.testing.assert_allclose((replicas - curves).std(), noise, rtol=0.01)
    print(f'Lifetime 5/50/95 percentiles {np.quantile(tau, [0.05, 0.5, 0.95])}')
    print(f'Lifetime and baseline correlation {np.corrcoef(tau, baseline)[0, 1]:.3f}')

    draw(tau, baseline, grid, mean_band, predictive_band, time, y, noise, future, unseen, output)


def draw(tau, baseline, grid, mean_band, predictive_band, time, y, noise, future, unseen, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5), width_ratios=[0.9, 1.65], layout='constrained')
    cloud, prediction = axes
    cloud.scatter(tau, baseline, s=5, alpha=0.10, color='#00796c', linewidths=0)
    cloud.scatter(1.8, 0.22, s=120, marker='*', color='#d06325', edgecolor='#592611', lw=0.6, label='Input')
    cloud.set(xlabel=r'Lifetime ($\mu$s)', ylabel='Baseline')
    cloud.set_title('Joint posterior', loc='left', weight='bold')
    cloud.legend(loc='upper right', frameon=False)

    prediction.fill_between(grid, *predictive_band, color='#c7d9ed', label='New reading · 90%')
    prediction.fill_between(grid, mean_band[0], mean_band[2], color='#72c8bb', label='Mean signal · 90%')
    prediction.plot(grid, mean_band[1], color='#00685e', lw=1.8, label='Median signal')
    prediction.errorbar(time, y, yerr=noise, fmt='o', ms=3.7, color='#172d4c', capsize=2, label='In fit')
    prediction.scatter(
        future, unseen, s=34, marker='D', facecolor='white', lw=1.6, edgecolor='#bd521c', label='Held out', zorder=3
    )
    prediction.axvline(time[-1], ls='--', color='#50738c', lw=1)
    prediction.text(time[-1] + 0.1, 1.45, 'Forecast', fontsize=10, color='#3a5c79')
    prediction.set(xlabel=r'Time ($\mu$s)', ylabel='Signal (a.u.)', xlim=(-0.1, 7.45))
    prediction.set_title('How uncertain is a future measurement?', weight='bold', loc='left')
    prediction.legend(frameon=False, fontsize=9, loc='upper right')
    for ax in axes:
        clean(ax)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/posterior-prediction.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
