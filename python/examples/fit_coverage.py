# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Measure interval coverage when one event creates multiple identical rows.

Run from the repository root with uv run python/examples/fit_coverage.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import NormalDist

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def draw(pulls: np.ndarray, values: np.ndarray, errors: np.ndarray, truth: float, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.35), layout='constrained')
    intervals, distribution, coverage = axes
    intervals.axvline(truth, color='#192f48', ls='--', lw=1.2)
    probabilities = np.linspace(0, 0.99, 100)
    normal = NormalDist()
    cutoffs = np.array([normal.inv_cdf((1 + p) / 2) for p in probabilities])
    coverage.plot([0, 100], [0, 100], ls='--', color='#425771', label='Ideal')
    bins = np.linspace(-7, 7, 36)
    for j, (label, color) in enumerate([('Once', '#007c73'), ('Four copies', '#bd521c')]):
        intervals.errorbar(
            values[:20, j], np.arange(20) + 0.28 * j, xerr=1.96 * errors[:20, j], fmt='o', ms=2.3, color=color, lw=1.3
        )
        distribution.stairs(
            np.histogram(pulls[:, j], bins=bins)[0] / (len(pulls) * np.diff(bins)),
            bins,
            label=label,
            color=color,
            lw=1.8,
        )
        fraction = (np.abs(pulls[:, j, None]) <= cutoffs).mean(axis=0)
        coverage.plot(100 * probabilities, 100 * fraction, lw=2.3, color=color)
        coverage.scatter(95, 100 * fraction[95], color=color, zorder=3)
        coverage.annotate(
            f'{fraction[95]:.1%}',
            (95, 100 * fraction[95]),
            xytext=(-36, 5),
            textcoords='offset points',
            color=color,
            fontsize=9,
        )
    xx = np.linspace(-7, 7, 301)
    distribution.plot(xx, np.exp(-(xx**2) / 2) / np.sqrt(2 * np.pi), color='#425771', ls='--', label='Unit normal')
    intervals.set(
        yticks=[0, 4, 9, 14, 19], yticklabels=[1, 5, 10, 15, 20], ylim=(20, -1), xlabel='Asymmetry', ylabel='Experiment'
    )
    distribution.set(xlabel='Pull', ylabel='Probability density', xlim=(-6, 6), ylim=(0, 0.58))
    coverage.set(xlim=(0, 100), ylim=(0, 104), xlabel='Nominal coverage (%)', ylabel='Observed coverage (%)')
    distribution.legend(frameon=False, fontsize=8.7, loc='upper center', ncols=2)
    for ax, title in zip(
        axes, ['First 20 intervals', 'Same events, different errors', 'Does the interval cover?'], strict=True
    ):
        ax.set_title(title, loc='left', weight='bold', fontsize=11)
        clean(ax)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def clean(ax: plt.Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor='#182b3a')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', lw=0.8)


def main(output: Path) -> None:
    rng = np.random.default_rng(112)
    truth = 0.45
    a = ld.parameter('asymmetry', initial=0.0, bounds=(-0.98, 0.98))
    model = ld.Model(1 + a * ld.scalar('x'))
    mc = ld.Dataset.from_arrays(scalars={'x': np.linspace(-1, 1, 64)})
    experiments = 600
    values = np.empty((experiments, 2))
    errors = np.empty_like(values)
    for i in range(experiments):
        # Invert the CDF of (1 + truth*x) / 2 on [-1,1].
        u = rng.random(160)
        x = (np.sqrt((1 - truth) ** 2 + 4 * truth * u) - 1) / truth
        for j, count in enumerate([1, 4]):
            data = ld.Dataset.from_arrays(scalars={'x': np.repeat(x, count)})
            term = ld.NLL(model, data=data, accepted_mc=mc)
            fit = ld.Likelihood([term]).fit(terminators=[ld.ganesh.LBFGSBInfNormGTerminator(eps_abs=1e-4)])
            if not fit.converged or fit.named_errors is None:
                message = f'Review replicate {i}, multiplicity {count}.'
                raise RuntimeError(message)
            values[i, j] = fit.named_parameters['asymmetry']
            errors[i, j] = fit.named_errors['asymmetry']
    pulls = (values - truth) / errors
    np.testing.assert_allclose(values[:, 0], values[:, 1], atol=3e-6, rtol=0)
    np.testing.assert_allclose(errors[:, 0], 2 * errors[:, 1], atol=5e-7, rtol=0)
    draw(pulls, values, errors, truth, output)
    cutoff = NormalDist().inv_cdf(0.975)
    for j, count in enumerate([1, 4]):
        coverage = np.mean(np.abs(pulls[:, j]) <= cutoff)
        print(f'{count} row(s) per event. Pull width {pulls[:, j].std(ddof=1):.3f}, 95% coverage {coverage:.1%}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/fit-coverage.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
