# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Follow a two-channel production amplitude through a threshold and a bare pole.

Run from the repository root with uv run python/examples/pole_scan.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

INK = '#182b3a'
TEAL = '#007c73'
RUST = '#bd521c'
POLE = 1.010
G_PI = 0.20
G_K = 0.46
PION = ld.particles.PI_PLUS.mass
KAON = ld.particles.K_PLUS.mass
THRESHOLD = 2 * KAON
WINDOW = (POLE - 0.004, POLE + 0.004)
SOURCE = ld.Tag('production')
POLE_TERM = ld.Tag('pole')


def pion_amplitude(*, background: ld.Expr | None = None) -> ld.Model:
    """An S-wave model with one pole, two channels and an optional production background."""
    s = ld.scalar('mass') ** 2
    poles = ld.vector([POLE])
    g_k = ld.parameter('g_K', initial=G_K, bounds=(0.0, 0.6))
    g = ld.matrix([[G_PI], [g_k]])
    barriers = ld.matrix([[1.0], [1.0]])
    c_pi = ld.chew_mandelstam(s, mass1=PION, mass2=PION)
    c_k = ld.chew_mandelstam(s, mass1=KAON, mass2=KAON)
    c = ld.matrix([[c_pi, 0.0], [0.0, c_k]])
    k = ld.k_matrix(s, pole_masses=poles, couplings=g, barriers=barriers)
    p = ld.p_vector(
        s,
        pole_masses=poles,
        couplings=g,
        barriers=barriers,
        production=ld.vector([1.0]).tagged(POLE_TERM),
        background=background,
    ).tagged(SOURCE)
    f = ld.f_vector(s, pole_masses=poles, k=k, p=p, phase_space=c)
    return ld.Model(f[0])


def equal_mass_loop(mass: np.ndarray, daughter: float) -> np.ndarray:
    """Independent equal-mass Chew-Mandelstam formula on the upper rim."""
    rho = np.sqrt(1 - (2 * daughter / mass) ** 2 + 0j)
    return rho * (np.log((1 + rho) / (1 - rho)) / np.pi - 1j)


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc='left', fontsize=12, color=INK, weight='bold', pad=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#99abb6')
    ax.tick_params(color='#99abb6', labelcolor=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e0e9ef', linewidth=0.8)


def main(output: Path) -> None:
    model = pion_amplitude()
    # Include the pole and threshold themselves, even if they fall between grid points.
    mass = np.unique(np.r_[np.linspace(0.90, 1.14, 1201), THRESHOLD, POLE, WINDOW])
    events = ld.Dataset.from_arrays(scalars={'mass': mass})
    coupled = model.evaluate(events, parameters={'g_K': G_K})
    isolated = model.evaluate(events, parameters={'g_K': 0.0})
    bare = POLE**2 - mass**2
    elastic = bare + G_PI**2 * equal_mass_loop(mass, PION)
    denominator = elastic + G_K**2 * equal_mass_loop(mass, KAON)
    np.testing.assert_allclose(isolated, G_PI / elastic, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(coupled, G_PI / denominator, atol=1e-11, rtol=1e-11)

    (x0, x1), (y0, y1) = model.evaluate_bounded(parameters={'g_K': G_K}, event_bounds={'scalars': {'mass': WINDOW}})
    if not np.isfinite([x0, x1, y0, y1]).all():
        msg = 'The pole window requires subdivision.'
        raise RuntimeError(msg)
    inside = coupled[(mass >= WINDOW[0]) & (mass <= WINDOW[1])]
    if not (
        x0 <= np.min(inside.real) <= np.max(inside.real) <= x1
        and y0 <= np.min(inside.imag) <= np.max(inside.imag) <= y1
    ):
        msg = 'The pole window failed the enclosure check.'
        raise RuntimeError(msg)
    print(f'F at the bare pole = {coupled[mass == POLE][0]:.6g}')
    print(f'Pole window, real [{x0:.4f}, {x1:.4f}], imaginary [{y0:.4f}, {y1:.4f}]')

    fig, (spectrum, argand) = plt.subplots(1, 2, figsize=(10, 4.1), width_ratios=[1.45, 1], layout='constrained')
    style(spectrum, 'Pion intensity')
    style(argand, 'Complex pion amplitude')
    spectrum.axvspan(*WINDOW, color='#e0e9ef')
    argand.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='#e0e9ef', edgecolor=INK, linewidth=1))
    for f, color, line, label in [
        (isolated, RUST, '--', r'$\pi\pi$ only'),
        (coupled, TEAL, '-', r'$\pi\pi$ and $K\bar K$'),
    ]:
        spectrum.plot(mass, abs(f) ** 2, line, color=color, lw=2.3, label=label)
        argand.plot(f.real, f.imag, line, color=color, lw=2.3)
        # Trace both curves in order of increasing mass.
        i = int(mass.searchsorted(1.052))
        argand.annotate(
            '',
            xy=(f[i + 1].real, f[i + 1].imag),
            xytext=(f[i - 1].real, f[i - 1].imag),
            arrowprops={
                'arrowstyle': '-|>',
                'color': color,
                'mutation_scale': 15,
                'lw': 1.6,
                'shrinkA': 0,
                'shrinkB': 0,
            },
        )
    for m, marker, label in [(THRESHOLD, 'D', r'$K\bar K$ threshold'), (POLE, 'o', 'Bare pole')]:
        value = coupled[mass == m][0]
        spectrum.axvline(m, ls=':', color=INK, lw=1)
        spectrum.scatter(m, abs(value) ** 2, color=INK, marker=marker, label=label, zorder=4)
        argand.scatter(value.real, value.imag, color=INK, marker=marker, zorder=4)
    spectrum.set(xlim=(mass[0], mass[-1]), ylim=(0, None), xlabel=r'Invariant mass $m$ (GeV)', ylabel=r'$|F_\pi|^2$')
    spectrum.legend(frameon=False, fontsize=9, loc='upper left')
    argand.set(xlabel=r'Re $F_\pi$', ylabel=r'Im $F_\pi$', aspect='equal')
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/pole-scan.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
