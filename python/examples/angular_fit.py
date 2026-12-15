# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Fit two waves with detector acceptance and plot their signed interference.

Run from the repository root with uv run python/examples/angular_fit.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def acceptance(x: np.ndarray) -> np.ndarray:
    """Detection probability for a given polar-angle cosine."""
    return 0.85 - 0.60 * x**2


def plot_waves(
    edges: np.ndarray,
    observed: ld.Histogram,
    total: np.ndarray,
    s_counts: np.ndarray,
    p_counts: np.ndarray,
    cross: np.ndarray,
    output: Path,
) -> None:
    centers = observed.bin_centers
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout='constrained')
    overlay, waves = axes
    overlay.stairs(total, edges, baseline=None, color='#007c73', lw=2, label='Coherent fit')
    overlay.stairs(
        s_counts + p_counts, edges, baseline=None, color='#bd521c', ls='--', lw=1.7, label='Without interference'
    )
    overlay.errorbar(
        centers, observed.counts, yerr=observed.errors, fmt='o', ms=3.6, color='#182b3a', capsize=2, label='Data'
    )
    overlay.set_title('What the detector sees', loc='left', weight='bold')
    overlay.legend(frameon=False, fontsize=9)
    overlay.set(ylim=(0, None), ylabel='Events per bin')

    waves.axhline(0, lw=1, color='#718497')
    waves.stairs(s_counts, edges, lw=1.9, color='#375788', label=r'$|S|^2$')
    waves.stairs(p_counts, edges, lw=1.9, ls='--', color='#7a417c', label=r'$|P|^2$')
    waves.stairs(cross, edges, fill=True, color='#e88a4b', alpha=0.45)
    waves.stairs(cross, edges, color='#bd521c', lw=1.4, label=r'$2\,\mathrm{Re}(S^*P)$')
    waves.set_title('Where the events move', loc='left', weight='bold')
    waves.set(ylabel='Contribution per bin')
    waves.legend(frameon=False, loc='lower right', fontsize=9)
    for ax in axes:
        ax.set(xlabel=r'$\cos\theta$', xlim=(-1, 1), xticks=[-1, -0.5, 0, 0.5, 1])
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main(output: Path) -> None:
    rng = np.random.default_rng(36)
    truth = 0.65
    x = rng.uniform(-1, 1, 12_000)
    efficiency = acceptance(x)
    keep = rng.random(len(x)) < efficiency * ((1 + truth * x) / (1 + truth)) ** 2
    data = ld.Dataset.from_arrays(scalars={'cosine': x[keep]})
    bins = np.linspace(-1, 1, 10_001)
    nodes = (bins[1:] + bins[:-1]) / 2
    mc = ld.Dataset.from_arrays(scalars={'cosine': nodes}, weights=acceptance(nodes))

    cosine = ld.scalar('cosine')
    ratio = ld.parameter('ratio', initial=0.25, bounds=(-0.95, 0.95))
    s_tag, p_tag = ld.Tag('S'), ld.Tag('P')
    s_wave = ld.complex(1.0, 0.0).tagged(s_tag)
    p_wave = (ratio * cosine).tagged(p_tag)
    model = ld.Model((s_wave + p_wave).norm_sqr())
    term = ld.NLL(model, data=data, accepted_mc=mc, name='decay')
    likelihood = ld.Likelihood([term])
    fit = likelihood.fit()
    if not fit.converged:
        message = 'The angular fit did not converge.'
        raise RuntimeError(message)
    print(f'{len(data)} accepted events', fit.named_parameters, fit.named_errors)

    edges = np.linspace(-1, 1, 26)
    observed = data.histogram(cosine, bin_edges=edges)

    parameters = fit.values

    def projection(tags: ld.Tag | ld.TagSelection) -> np.ndarray:
        return likelihood.projection('decay', generated_mc=mc, tags=tags).weights(parameters)

    full = projection(s_tag | p_tag)
    s_only = projection(s_tag)
    p_only = projection(p_tag)
    interference = full - s_only - p_only
    scale = len(data) / full.sum()

    def bins_for(weights: np.ndarray) -> np.ndarray:
        hist = ld.Histogram.from_values_with_edges(nodes, bin_edges=edges, weights=scale * weights)
        return np.asarray(hist.counts)

    total = bins_for(full)
    s_counts = bins_for(s_only)
    p_counts = bins_for(p_only)
    cross = bins_for(interference)

    plot_waves(edges, observed, total, s_counts, p_counts, cross, output)

    r = fit.named_parameters['ratio']
    np.testing.assert_allclose(interference, 2 * r * nodes * acceptance(nodes), atol=1e-12)
    np.testing.assert_allclose(total, s_counts + p_counts + cross)
    np.testing.assert_allclose(total.sum(), len(data))
    np.testing.assert_allclose(cross.sum(), 0, atol=1e-10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/angular-fit.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
