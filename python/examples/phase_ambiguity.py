# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Use two affine-invariant ensembles to reveal an ambiguous phase and plan a second measurement.

Run from the repository root with uv run python/examples/phase_ambiguity.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def prediction(chain: np.ndarray, grid: np.ndarray, phase: complex) -> np.ndarray:
    """Normalize each draw over x in [-1,1] before summarizing the curves."""
    c = phase * chain.reshape(-1, 1)
    return np.abs(1 + c * grid) ** 2 / (2 * (1 + np.abs(c) ** 2 / 3))


def draw(chains: list[np.ndarray], data: ld.Dataset, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), layout='constrained')
    plane, measured, probe = axes
    edges = np.linspace(-1, 1, 19)
    grid = np.linspace(-1, 1, 201)
    h = data.histogram(ld.scalar('x'), bin_edges=edges)
    norm = len(data) * h.bin_widths
    measured.errorbar(
        h.bin_centers,
        np.asarray(h.counts) / norm,
        yerr=np.asarray(h.errors) / norm,
        ms=3,
        fmt='o',
        capsize=2,
        color='#192f48',
        zorder=3,
    )
    for chain, color, style, label in zip(
        chains, ['#00796e', '#b24b16'], ['-', '--'], ['Positive start', 'Negative start'], strict=True
    ):
        plane.scatter(chain.real, chain.imag, s=4, alpha=0.10, color=color, linewidths=0)
        for ax, phase in [(measured, 1.0), (probe, 1j)]:
            curves = prediction(chain, grid, phase)
            lo, hi = np.quantile(curves, [0.05, 0.95], axis=0)
            ax.fill_between(grid, lo, hi, color=color, alpha=0.15)
            ax.plot(grid, curves.mean(axis=0), color=color, lw=2, ls=style, label=label)
            ax.set(
                xlim=(-1, 1),
                ylim=(0, 2),
                xticks=[-1, -0.5, 0, 0.5, 1],
                xlabel=r'$\cos\theta$',
                ylabel='Probability density',
            )
    plane.axhline(0, color='#677d90', ls=':', lw=1)
    plane.set(xlabel='Real part', ylabel='Imaginary part')
    probe.legend(loc='upper center', fontsize=9, frameon=False)
    for ax, title in zip(
        axes, ['Two sampled modes', r'Observed  $|1 + c x|^2$', r'Proposed  $|1 + i c x|^2$'], strict=True
    ):
        ax.set_title(title, loc='left', weight='bold', fontsize=12)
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
    rng = np.random.default_rng(60)
    true = 0.42 + 1.45j
    x = rng.uniform(-1, 1, 1800)
    keep = rng.random(len(x)) < np.abs(1 + true * x) ** 2 / np.abs(1 + true) ** 2
    data = ld.Dataset.from_arrays(scalars={'x': x[keep]})
    nodes = np.array([-1.0, 1.0]) / np.sqrt(3)
    mc = ld.Dataset.from_arrays(scalars={'x': nodes})
    coupling = ld.cparameter('wave', initial=0.0 + 1.0j)
    wave = coupling * ld.scalar('x')
    model = ld.Model((1 + wave).norm_sqr())
    likelihood = ld.Likelihood(
        [
            ld.NLL(model, data=data, accepted_mc=mc),
            ld.GaussianPrior('wave real', mean=0.0, sigma=1.5, name='real prior'),
            ld.GaussianPrior('wave imag', mean=0.0, sigma=1.5, name='imag prior'),
        ]
    )

    chains = []
    plan = ld.ganesh.SamplingPlan(warmup=250, draws=500)
    for sign, seed in [(1, 31), (-1, 83)]:
        center = {'wave real': 0.4, 'wave imag': sign * 1.4}
        walkers = likelihood.walker_positions(center, 16, scale=0.08, seed=seed)
        result = likelihood.sample(
            ld.ganesh.AIESInit(walkers),
            config=ld.ganesh.AIESConfig(sampling_plan=plan),
            seed=seed + 1,
        )
        chain = result.trace('wave real') + 1j * result.trace('wave imag')
        chains.append(chain)
        print(
            f'{chain.shape} walker x draw, mean = {chain.mean():.3f}, fraction positive = {np.mean(chain.imag > 0):.1%}'
        )

    # One occupancy fraction per sweep for each independent ensemble.
    signs = np.stack([(chain.imag > 0).mean(axis=0) for chain in chains])
    diagnostic = ld.ganesh.independent_chain_diagnostics(signs)
    print('Mode occupancy R-hat', diagnostic.r_hat)

    # Conjugating c preserves every likelihood contribution and both priors.
    for c in chains[0][:, 0]:
        plus = {'wave real': c.real, 'wave imag': c.imag}
        minus = {'wave real': c.real, 'wave imag': -c.imag}
        np.testing.assert_allclose(likelihood.value(plus), likelihood.value(minus), rtol=0, atol=1e-9)
    check = np.array([-1.0, 1.0]) / np.sqrt(3)
    for draws in chains:
        np.testing.assert_allclose(prediction(draws, check, 1.0).sum(axis=1), 1.0, rtol=1e-12)
    draw(chains, data, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/phase-ambiguity.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
