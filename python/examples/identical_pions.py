# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Compare a single pion assignment with the Bose-symmetric intensity.

Run from the repository root with uv run python/examples/identical_pions.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm


def sample() -> ld.Dataset:
    parent, pion = ld.particles.D_PLUS, ld.particles.PI_PLUS
    channel = ld.Channel(
        'D+ -> pi- pi+ pi+',
        edges=[
            ld.Edge('D', particle=parent, initial_momentum=ld.InitialMomentum.momentum([0, 0, 0])),
            ld.Edge('pair', mass_proposal=ld.MassProposal(2 * pion.mass, high=parent.mass - pion.mass)),
            ld.Edge('minus', particle=ld.particles.PI_MINUS, p4='minus', output=True),
            ld.Edge('a', particle=pion, p4='a', output=True),
            ld.Edge('b', particle=pion, p4='b', output=True),
        ],
        vertices=[
            ld.Vertex('decay', incoming=['D'], outgoing=['pair', 'b'], generation=ld.VertexProposal.isotropic()),
            ld.Vertex(
                'pair_decay', incoming=['pair'], outgoing=['minus', 'a'], generation=ld.VertexProposal.isotropic()
            ),
        ],
    )
    events, _ = ld.Generator(channel).weighted(500_000, seed=168)
    return events


def line(s: ld.Expr) -> ld.Expr:
    return (0.98 * 0.12) * ld.breit_wigner(s, mass=0.98, width=0.12)


def main(output: Path) -> None:
    events = sample()
    minus = ld.Vec4.event('minus')
    s = (minus + ld.Vec4.event('a')).m2()
    t = (minus + ld.Vec4.event('b')).m2()
    a, b = line(s), line(t)
    diagonal = a.norm_sqr() + b.norm_sqr()
    coherent = (a + b).norm_sqr()

    edges = np.linspace(0.06, 3.06, 161)

    def fill(weight: ld.Expr) -> np.ndarray:
        return events.joint_histogram([s, t], bin_edges=[edges, edges], weight=weight).values

    one = fill(a.norm_sqr())
    both = fill(coherent)
    base = fill(diagonal)
    interference = np.divide(both - base, base, out=np.zeros_like(base), where=base > 0)
    np.testing.assert_allclose(both - base, fill(2 * (a.conj() * b).real), atol=1e-13)
    np.testing.assert_allclose(both, fill((b + a).norm_sqr()), atol=1e-13)
    if np.max(np.abs(interference)) > 1 + 1e-12:
        message = 'Interference must be bounded by the sum of the two intensities.'
        raise RuntimeError(message)
    print(f'Interference changes the incoherent integral by {both.sum() / base.sum() - 1:.2%}.')

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.45), sharey=True, layout='constrained')
    for ax, grid, title in zip(
        axes, [one, both, interference], ['One assignment', 'Symmetric sum', 'Local interference'], strict=True
    ):
        if ax is axes[2]:
            contrast = ax.pcolormesh(
                edges, edges, np.ma.masked_where(base.T == 0, grid.T), cmap='RdBu_r', vmin=-1, vmax=1
            )
        else:
            density = ax.pcolormesh(
                edges,
                edges,
                np.ma.masked_where(base.T == 0, grid.T / both.max()),
                cmap='magma',
                norm=PowerNorm(0.5, vmin=0, vmax=1),
            )
        ax.set_title(title, loc='left', weight='bold')
        ax.set(xlabel=r'$m^2(\pi^-\pi^+_a)$ (GeV$^2$)', aspect='equal', xticks=[0.5, 1, 1.5, 2, 2.5, 3])
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['bottom', 'left']].set_color('#99abb6')
    axes[0].set_ylabel(r'$m^2(\pi^-\pi^+_b)$ (GeV$^2$)')
    intensity_bar = fig.colorbar(density, ax=axes[:2], orientation='horizontal', shrink=0.72, aspect=40, pad=0.05)
    intensity_bar.set_label('Weighted bin yield / peak of symmetric sum')
    contrast_bar = fig.colorbar(contrast, ax=axes[2], orientation='horizontal', shrink=0.93, aspect=27, pad=0.05)
    contrast_bar.set_ticks([-1, -0.5, 0, 0.5, 1])
    contrast_bar.set_label('Interference / incoherent yield')
    for bar in (intensity_bar, contrast_bar):
        bar.outline.set_visible(False)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/identical-pions.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
