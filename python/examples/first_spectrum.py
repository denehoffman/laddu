# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Select events and subtract timing sidebands from a two-pion mass spectrum.

Run from the repository root with uv run python/examples/first_spectrum.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np


def main(output: Path) -> None:
    rng = np.random.default_rng(23)
    signal, noise = rng.poisson([1200, 24000])
    peak = ld.particles.K_SHORT.mass
    masses = np.concatenate([rng.normal(peak, 0.005, signal), rng.uniform(0.45, 0.55, noise)])
    times = np.concatenate([rng.normal(0, 0.25, signal), rng.uniform(-8, 8, noise)])
    events = ld.Dataset.from_arrays(scalars={'mass': masses, 'time': times})

    mass = ld.scalar('mass')
    dt = ld.scalar('time').norm()
    half_width = 1.0
    inner, outer = 3.0, 7.0
    prompt = events.select(dt < half_width)
    side = events.select((dt >= inner) & (dt < outer))
    edges = np.linspace(0.45, 0.55, 51)
    observed = prompt.histogram(mass, bin_edges=edges)
    sideband = side.histogram(mass, bin_edges=edges)
    scale = half_width / (outer - inner)
    background = sideband * scale

    net = observed.subtract(background, independent=True)
    centers = net.bin_centers
    print(f'{len(prompt)} prompt, {len(side)} in sidebands, {sum(net.counts):.2f} after subtraction')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout='constrained')
    raw, cleaned = axes
    raw.stairs(observed.counts, edges, color='#006c72', lw=1.8, label='Prompt')
    raw.stairs(background.counts, edges, fill=True, color='#f6d4b5', label='Scaled sidebands')
    raw.stairs(background.counts, edges, color='#b64c15', lw=1.2)
    raw.set_title('Before subtraction', loc='left', weight='bold')
    raw.set_ylabel('Events per 2 MeV')
    raw.legend(frameon=False)

    cleaned.axhline(0, color='#8094a3', lw=1)
    cleaned.errorbar(
        centers, net.counts, yerr=net.reported_errors, fmt='o', ms=3.6, color='#182b3a', ecolor='#517b86', capsize=2
    )
    cleaned.axvline(peak, color='#b64c15', ls='--', label=r'$K_S^0$ mass')
    cleaned.set_title('After subtraction', loc='left', weight='bold')
    cleaned.set_ylabel('Net events per 2 MeV')
    cleaned.legend(frameon=False)
    for ax in axes:
        ax.set_xlabel(r'$m(\pi^+\pi^-)$ (GeV)')
        ax.set_xlim(edges[0], edges[-1])
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#99abb6')
        ax.tick_params(color='#99abb6', labelcolor='#182b3a')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)

    expected = np.array(observed.counts) - scale * np.array(sideband.counts)
    variance = np.array(observed.counts) + scale**2 * np.array(sideband.counts)
    np.testing.assert_allclose(net.counts, expected)
    if net.reported_errors is None:
        message = 'Independent timing windows should have propagated errors.'
        raise RuntimeError(message)
    np.testing.assert_allclose(net.reported_errors, np.sqrt(variance))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/first-spectrum.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
