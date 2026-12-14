# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Draw the Dalitz distribution of a three-body decay before and after reweighting.

Run from the repository root with uv run python/examples/dalitz_plot.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm


def main(output: Path) -> None:
    d, k, pi, pi0 = ld.particles.D_ZERO, ld.particles.K_MINUS, ld.particles.PI_PLUS, ld.particles.PI_ZERO
    channel = ld.Channel(
        'D0 -> K- pi+ pi0',
        edges=[
            ld.Edge('D', particle=d, initial_momentum=ld.InitialMomentum.momentum([0, 0, 0])),
            ld.Edge('pair', mass_proposal=ld.MassProposal(k.mass + pi.mass, high=d.mass - pi0.mass)),
            ld.Edge('K', p4='K', particle=k, output=True),
            ld.Edge('pi', p4='pi', particle=pi, output=True),
            ld.Edge('pi0', p4='pi0', particle=pi0, output=True),
        ],
        vertices=[
            ld.Vertex('decay', incoming=['D'], outgoing=['pair', 'pi0'], generation=ld.VertexProposal.isotropic()),
            ld.Vertex('pair_decay', incoming=['pair'], outgoing=['K', 'pi'], generation=ld.VertexProposal.isotropic()),
        ],
    )
    events, _ = ld.Generator(channel).weighted(480_000, seed=13)

    kaon = ld.Vec4.event('K')
    charged = ld.Vec4.event('pi')
    neutral = ld.Vec4.event('pi0')
    s = (kaon + charged).m2()
    t = (charged + neutral).m2()
    u = (kaon + neutral).m2()

    def p_wave(a: ld.Vec4, b: ld.Vec4, spectator: ld.Vec4, mass: float, width: float) -> ld.Expr:
        pair = a + b
        boost = -pair.beta()
        axis = spectator.boost(boost).momentum
        daughter = a.boost(boost).momentum
        return daughter.dot(axis) * ld.breit_wigner(pair.m2(), mass=mass, width=width)

    k_star = p_wave(kaon, charged, neutral, 0.896, 0.047)
    rho = p_wave(charged, neutral, kaon, 0.775, 0.149)
    intensity = (k_star + 2.4j * rho).norm_sqr()

    s_edges = np.linspace(0.32, 3.1, 129)
    t_edges = np.linspace(0.0, 2.0, 97)
    edges = [s_edges, t_edges]
    phase_space = events.joint_histogram([s, t], bin_edges=edges)
    decay = events.joint_histogram([s, t], bin_edges=edges, weight=intensity)

    def per_ten_thousand(hist: ld.JointHistogram) -> np.ndarray:
        return 10_000 * hist.values / hist.values.sum()

    flat = per_ten_thousand(phase_space)
    weighted = per_ten_thousand(decay)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=max(flat.max(), weighted.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, layout='constrained')
    for ax, values in zip(axes, [flat, weighted], strict=True):
        mesh = ax.pcolormesh(s_edges, t_edges, np.ma.masked_equal(values.T, 0), cmap='magma', norm=norm)
        ax.set(xlabel=r'$m^2(K^-\pi^+)$ (GeV$^2$)', xlim=(0.32, 3.1), ylim=(0, 2.10))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
    axes[0].set_ylabel(r'$m^2(\pi^+\pi^0)$ (GeV$^2$)')
    axes[0].set_title('Three-body phase space', loc='left', weight='bold')
    axes[1].set_title('Two interfering resonances', loc='left', weight='bold')
    axes[1].text(0.896**2, 1.98, r'$\bar{K}^{*0}$', ha='center', va='center', color='#182b3a', fontsize=12)
    axes[1].text(2.91, 0.775**2, r'$\rho^+$', va='center', color='#182b3a', fontsize=12)
    bar = fig.colorbar(mesh, ax=axes, ticks=[0, 1, 4, 9, 16, 25])
    bar.set_label('Events per bin per 10,000 decays')
    bar.outline.set_visible(False)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)

    # The three pair invariants have a fixed sum for an on-shell decay.
    expected = d.mass**2 + k.mass**2 + pi.mass**2 + pi0.mass**2
    np.testing.assert_allclose(events.evaluate(s + t + u, real=True), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(phase_space.values.sum(), events.sum_weights())
    print(f'{len(events):,} events, {phase_space.shape} bins, sum of pair invariants = {expected:.5f} GeV^2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/dalitz-plot.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
