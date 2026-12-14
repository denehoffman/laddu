# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Compare integration weights and certified rejection sampling for three transfer proposals.

Run from the repository root with uv run python/examples/proposal_efficiency.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def generator(slope: float | None, uniform: float) -> ld.Generator:
    photon = ld.particles.PHOTON
    proton = ld.particles.PROTON
    proposal = ld.VertexProposal.t_exchange(
        incoming='beam',
        outgoing='pi',
        slope=slope,
        uniform_fraction=uniform,
        t_min=-1.22,
        t_max=-0.02,
    )
    channel = ld.Channel(
        'gamma p -> pi0 p',
        edges=[
            ld.Edge('beam', particle=photon, initial_momentum=ld.InitialMomentum.p4([8.5, 0, 0, 8.5])),
            ld.Edge('target', particle=proton, initial_momentum=ld.InitialMomentum.momentum([0, 0, 0])),
            ld.Edge('pi', particle=ld.particles.PI_ZERO, p4='pi', output=True),
            ld.Edge('p', particle=proton, p4='p', output=True),
        ],
        vertices=[ld.Vertex('scatter', incoming=['beam', 'target'], outgoing=['pi', 'p'], generation=proposal)],
    )
    return ld.Generator(channel)


def density(u: np.ndarray, slope: float | None, fraction: float) -> np.ndarray:
    if slope is None:
        return np.full_like(u, 1 / 1.2)
    integral = (np.exp(-slope * 0.02) - np.exp(-slope * 1.22)) / slope
    return (1 - fraction) * np.exp(-slope * u) / integral + fraction / 1.2


def target(u: np.ndarray) -> np.ndarray:
    return np.exp(-5 * u) + 0.035


def clean(ax: plt.Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor='#182b3a')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', lw=0.8)


def main(output: Path) -> None:
    recoil = ld.Vec4.event('p')
    transfer = 2 * ld.particles.PROTON.mass * (recoil.e - ld.particles.PROTON.mass)
    model = ld.Model((-5 * transfer).exp() + 0.035)
    integral = (np.exp(-5 * 0.02) - np.exp(-5 * 1.22)) / 5 + 0.035 * 1.2
    mix = 0.035 * 1.2 / integral
    choices = [('Uniform', None, 0.0), ('Exponential', 5.0, 0.0), ('Mixture', 5.0, mix)]
    colors = ['#47619b', '#c35620', '#00796c']
    grid = np.linspace(0.02, 1.22, 501)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout='constrained')
    shape, tail, rates = axes
    for i, (label, slope, fraction) in enumerate(choices):
        source = generator(slope, fraction)
        sample, _ = source.weighted(50_000, model=model, seed=410)
        u = sample.evaluate(transfer, real=True)
        weights = sample.weights()
        efficiency = sample.stats().effective_entries
        if efficiency is None:
            message = 'The weights have no defined effective sample size.'
            raise RuntimeError(message)
        effective = efficiency / len(sample)
        events, report = source.unweighted(
            500,
            model=model,
            proven_envelope=True,
            max_box_evaluations=2049,
            max_proposals=1_000_000,
            seed=83,
        )
        acceptance = report.acceptance_rate

        # At fixed beam energy, two-body phase space is uniform in t.
        expected = target(u) / density(u, slope, fraction)
        np.testing.assert_allclose(weights / weights.mean(), expected / expected.mean(), rtol=2e-10)
        if report.proven_weight_interval is None or np.max(weights) > report.proven_weight_interval[1]:
            message = 'The rejection ceiling check failed.'
            raise RuntimeError(message)
        # Here the ratio is monotone or constant, so the exact maximum is at an endpoint.
        endpoints = np.array([0.02, 1.22])
        ratio = target(endpoints) / density(endpoints, slope, fraction)
        ideal = integral / np.max(ratio)
        print(
            f'{label}: {effective:.1%} effective, {len(events)}/{report.proposals} accepted ({acceptance:.2%}), ideal {ideal:.2%}'
        )

        color = colors[i]
        shape.plot(grid, density(grid, slope, fraction), color=color, lw=2, label=label)
        ranked = np.sort(weights / weights.mean())[::-1]
        tail.plot(np.arange(1, len(ranked) + 1) / len(ranked), ranked, color=color, lw=2)
        values = [100 * effective, 100 * ideal, 100 * acceptance]
        x = np.arange(3) + (i - 1) * 0.25
        rates.bar(x, values, width=0.22, color=color)
        for pos, height in zip(x, values, strict=True):
            rates.text(pos, height + 1.5, f'{height:.1f}', ha='center', fontsize=8, color=color)

    shape.set(xlabel=r'$-t$ (GeV$^2$)', ylabel='Proposal density', yscale='log')
    shape.set_title('Where events are drawn', loc='left', weight='bold')
    shape.legend(frameon=False, fontsize=9)
    tail.set(xscale='log', yscale='log', xlabel='Fraction ranked from heaviest', ylabel='Weight / mean weight')
    tail.set_title('Weight tails', loc='left', weight='bold')
    rates.set(
        xticks=[0, 1, 2],
        xticklabels=['Effective\nfraction', 'Ideal\nacceptance', 'Observed\nacceptance'],
        ylim=(0, 113),
        ylabel='Percent',
    )
    rates.set_title('Integration and rejection', loc='left', weight='bold')
    for ax in axes:
        clean(ax)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/proposal-efficiency.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
