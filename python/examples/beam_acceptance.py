# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Fit a shared beam asymmetry across two polarization settings.

Run from the repository root with uv run python/examples/beam_acceptance.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def efficiency(phi: np.ndarray) -> np.ndarray:
    """A detector with a twofold modulation and two low-efficiency sectors."""
    response = 0.61 + 0.23 * np.cos(2 * phi) - 0.08 * np.sin(4 * phi)
    gap = np.abs(np.sin(phi - np.deg2rad(62))) < np.sin(np.deg2rad(8))
    return np.where(gap, 0.12 * response, response)


def period(seed: int, angle: float, polarization: float) -> ld.Dataset:
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, 10_000)
    intensity = 1 - polarization * 0.6 * np.cos(2 * (phi - angle))
    keep = rng.random(len(phi)) < efficiency(phi) * intensity / (1 + polarization)
    return ld.Dataset.from_arrays(scalars={'phi': phi[keep]})


def fit_terms(group: list[ld.NLL]) -> ld.FitResult:
    fit = ld.Likelihood(group).fit()
    if not fit.converged:
        message = 'Inspect the convergence of the individual and joint fits.'
        raise RuntimeError(message)
    return fit


def polar(ax: plt.Axes, data: ld.Dataset, model: ld.Model, mc: ld.Dataset, fit: ld.FitResult) -> None:
    """Express each angular density relative to its own mean."""
    edges = np.linspace(0, 2 * np.pi, 37)
    hist = data.histogram(ld.scalar('phi'), bin_edges=edges)
    centers = hist.bin_centers
    mean = np.mean(hist.counts)
    phi = mc.column('phi')
    ideal = model.evaluate(mc, parameters=fit.named_parameters, real=True)
    observed = ideal * mc.weights()
    ax.plot(phi, ideal / ideal.mean(), '--', lw=1.6, color='#bd521c', label='Before detection')
    ax.plot(phi, observed / observed.mean(), color='#007c73', lw=2, label='After detection')
    ax.errorbar(
        centers,
        np.asarray(hist.counts) / mean,
        yerr=np.asarray(hist.errors) / mean,
        fmt='o',
        color='#182b3a',
        ms=3,
        ecolor='#77929c',
        lw=0.9,
        label='Data',
    )
    ax.set(ylim=(0, 2.3), yticks=[1, 2], rlabel_position=110)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.tick_params(colors='#415971', labelsize=8)
    ax.spines['polar'].set_visible(False)
    ax.grid(color='#cfdce4', lw=0.8)


def plot_estimates(summary: plt.Axes, corrected: np.ndarray, naive: np.ndarray, errors: list[float]) -> None:
    y = np.array([2, 1, 0])
    summary.axvline(0.60, color='#678193', ls=':', label='Input')
    summary.errorbar(corrected, y, xerr=errors, fmt='o', ms=6, color='#007c73', capsize=3, label='With acceptance')
    summary.scatter(naive, y + 0.2, marker='x', s=55, color='#bd521c', label='Assuming uniform')
    summary.set(
        xlim=(-0.06, 1.06),
        ylim=(-0.45, 2.65),
        yticks=y,
        yticklabels=['H', 'V', 'Joint'],
        xlabel=r'Beam asymmetry $\Sigma$',
    )
    summary.set_title('Same physics in both runs', loc='left', weight='bold')
    summary.tick_params(colors='#415971')
    summary.spines[['top', 'right', 'left']].set_visible(False)
    summary.set_axisbelow(True)
    summary.grid(axis='y', color='#e0e9ef')
    summary.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), frameon=False, ncols=2, fontsize=8.5)


def analyze(horizontal: ld.Dataset, vertical: ld.Dataset, output: Path) -> None:
    nodes = np.deg2rad((np.arange(3600) + 0.5) / 10)
    accepted = ld.Dataset.from_arrays(scalars={'phi': nodes}, weights=efficiency(nodes))
    flat = ld.Dataset.from_arrays(scalars={'phi': nodes})

    phi = ld.scalar('phi')
    sigma = ld.parameter('sigma', initial=0.0, bounds=(-1, 1))
    model_h = ld.Model(1 - 0.75 * sigma * (2 * phi).cos())
    model_v = ld.Model(1 - 0.60 * sigma * (2 * (phi - np.pi / 2)).cos())

    def terms(mc: ld.Dataset) -> list[ld.NLL]:
        return [
            ld.NLL(model_h, data=horizontal, accepted_mc=mc, name='horizontal'),
            ld.NLL(model_v, data=vertical, accepted_mc=mc, name='vertical'),
        ]

    h, v = terms(accepted)
    result = fit_terms([h, v])
    print(len(horizontal), len(vertical), result.named_parameters, result.named_errors)

    fits = [fit_terms([h]), fit_terms([v]), result]
    eh, ev = terms(flat)
    omitted = [fit_terms([eh]), fit_terms([ev]), fit_terms([eh, ev])]
    corrected = np.array([fit.named_parameters['sigma'] for fit in fits])
    naive = np.array([fit.named_parameters['sigma'] for fit in omitted])
    errors = []
    for fit in fits:
        if fit.named_errors is None:
            message = 'Inspect the covariance of the detector-aware fit.'
            raise RuntimeError(message)
        errors.append(fit.named_errors['sigma'])
    print(f'Using acceptance {corrected.round(3)}, assuming a uniform detector {naive.round(3)}.')

    fig = plt.figure(figsize=(11.8, 4.0), layout='constrained')
    first = fig.add_subplot(131, projection='polar')
    second = fig.add_subplot(132, projection='polar')
    polar(first, horizontal, model_h, accepted, result)
    polar(second, vertical, model_v, accepted, result)
    first.set_title(f'Horizontal · {len(horizontal):,} events', weight='bold', pad=12)
    second.set_title(f'Vertical · {len(vertical):,} events', weight='bold', pad=12)
    first.legend(loc='upper left', bbox_to_anchor=(0, -0.10), frameon=False, ncols=3, fontsize=9)

    summary = fig.add_subplot(133)
    plot_estimates(summary, corrected, naive, errors)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)

    params = result.named_parameters
    single = sum(ld.Likelihood([term]).value(params) for term in (h, v))
    np.testing.assert_allclose(result.objective, single)


def main(output: Path) -> None:
    horizontal = period(44, 0.0, 0.75)
    vertical = period(52, np.pi / 2, 0.60)
    analyze(horizontal, vertical, output)

    # Change the relative exposure while keeping the detector and asymmetry fixed.
    subset = horizontal.subsample(0.25, seed=19)
    analyze(subset, vertical, output.with_stem(f'{output.stem}-quarter'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/beam-acceptance.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
