# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Measure the change in a yield after tightening a selection on the same events.

Run from the repository root with uv run python/examples/paired_cuts.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np

INK = '#182b3a'
TEAL = '#007c73'
RUST = '#bd521c'
DRAWS = 1200
CUT = 1.6


def observations() -> ld.Dataset:
    """Two runs reuse the same event numbers. The pull is in resolution units."""
    rng = np.random.default_rng(42)
    return ld.Dataset.from_arrays(
        scalars={'pull': np.abs(rng.normal(size=600))},
        columns={'run': np.repeat([41, 42], 300), 'event': np.tile(np.arange(300), 2)},
        bootstrap_groups=['run', 'event'],
    )


def yields(sample: ld.Dataset, start: int = 0) -> np.ndarray:
    return np.array([sample.bootstrap(seed=i).sum_weights() for i in range(start, start + DRAWS)])


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc='left', fontsize=12, color=INK, weight='bold', pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)


def main(output: Path) -> None:
    loose = observations()
    tight = loose.select(ld.scalar('pull') < CUT)
    rejected = loose.select(ld.scalar('pull') >= CUT)
    before = yields(loose)
    paired = yields(tight)
    independent = yields(tight, start=DRAWS)
    np.testing.assert_array_equal(before - paired, yields(rejected))

    # For unit weights the Poisson variances are counts. Only the rejected
    # events fluctuate in the paired difference.
    print(f'{len(loose)} events before the cut, {len(tight)} after, {len(rejected)} removed')
    fig, (joint, loss) = plt.subplots(1, 2, figsize=(10, 3.95), layout='constrained')
    style(joint, 'Before and after the cut')
    style(loss, 'Spread in the yield difference')
    differences = np.r_[before - paired, before - independent]
    # Use shared five-event bins with half-integer edges.
    bins = np.arange(differences.min() - 0.5, differences.max() + 5, 5)
    for label, after, color, variance in [
        ('Independent', independent, RUST, len(loose) + len(tight)),
        ('Paired', paired, TEAL, len(rejected)),
    ]:
        delta = before - after
        sd = delta.std(ddof=1)
        print(f'{label} standard deviation {sd:.2f} (expected {np.sqrt(variance):.2f})')
        joint.scatter(before, after, s=9, alpha=0.22, color=color, linewidths=0, label=label)
        loss.hist(delta, bins=bins, color=color, histtype='stepfilled', alpha=0.18)
        loss.hist(delta, bins=bins, color=color, histtype='step', linewidth=2, label=rf'{label}  $\sigma = {sd:.1f}$')
    joint.set(xlabel='Yield before cut', ylabel='Yield after cut')
    legend = joint.legend(loc='upper left', frameon=False, markerscale=2)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    loss.axvline(0, color='#99abb6', lw=1, ls=':')
    loss.axvline(len(rejected), color=INK, lw=1.2, ls='--', label='Observed loss')
    loss.set(xlabel=r'$N_{\mathrm{before}}-N_{\mathrm{after}}$', ylabel='Replicas per 5 events')
    loss.legend(loc='upper right', frameon=False, fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/paired-cuts.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
