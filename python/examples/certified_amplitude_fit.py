# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Generate K-short pairs with a certified envelope and fit their mass spectrum.

Run this command from the laddu checkout with a Rust toolchain installed.

    uv run python/examples/certified_amplitude_fit.py

uv builds laddu from this checkout on the first run. The example generates its
own data and writes two PNGs and a JSON summary to target/python-certified-amplitude-fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, ParamSpec, TypeVar

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

if TYPE_CHECKING:
    from collections.abc import Callable

BEAM_ENERGY = 8.5
MASS_RANGE = (1.14, 1.96)
FIT_BOUNDS = (1.21, 1.90)
TRUE_MASS = 1.505
WIDTH = 0.082
POLE_STRENGTH = 0.12341
SECOND_MASS = 1.72
SECOND_WIDTH = 0.115
SECOND_COUPLING = 0.70 * np.exp(0.85j)
DATA_EVENTS = 180
MC_EVENTS = 384
DATA_SEED = 228
MC_SEED = 388
RESTARTS = 20
RESTART_SEED = 83
RESTART_MASS_TOLERANCE = 0.001

INK = '#182b3a'
GRID = '#dbe4ea'
TRUTH_COLOR = '#49668a'
GLOBAL_COLOR = '#007c73'
LOCAL_COLOR = '#bd521c'

P = ParamSpec('P')
T = TypeVar('T')


def timed(run: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> tuple[T, float]:
    start = perf_counter()
    result = run(*args, **kwargs)
    return result, perf_counter() - start


def build_generator() -> ld.Generator:
    """Generate the full two-body production and two-body decay kinematics."""
    photon, proton, kaon = ld.particles.PHOTON, ld.particles.PROTON, ld.particles.K_SHORT
    channel = ld.Channel(
        'gamma p -> (K_S K_S) p',
        edges=[
            ld.Edge('beam', particle=photon, initial_momentum=ld.InitialMomentum.p4([BEAM_ENERGY, 0, 0, BEAM_ENERGY])),
            ld.Edge('target', particle=proton, initial_momentum=ld.InitialMomentum.momentum([0, 0, 0])),
            ld.Edge('X', p4='X', output=True, mass_proposal=ld.MassProposal(MASS_RANGE[0], high=MASS_RANGE[1])),
            ld.Edge('recoil', particle=proton),
            ld.Edge('ks1', particle=kaon),
            ld.Edge('ks2', particle=kaon),
        ],
        vertices=[
            ld.Vertex(
                'production',
                incoming=['beam', 'target'],
                outgoing=['X', 'recoil'],
                generation=ld.VertexProposal.t_exchange(incoming='beam', outgoing='X'),
            ),
            ld.Vertex('decay', incoming=['X'], outgoing=['ks1', 'ks2'], generation=ld.VertexProposal.isotropic()),
        ],
    )
    return ld.Generator(channel)


def build_model(
    mass_squared: ld.Expr,
    mass: ld.Expr,
    *,
    continuum: float | ld.Expr = 0.55,
    second_coupling: complex | ld.Expr = SECOND_COUPLING,
) -> ld.Model:
    """Interfere two scalar Breit-Wigners and a continuum over an incoherent floor."""
    first = POLE_STRENGTH / ld.complex(mass**2 - mass_squared, -mass * WIDTH)
    second = (SECOND_MASS * SECOND_WIDTH) / ld.complex(SECOND_MASS**2 - mass_squared, -SECOND_MASS * SECOND_WIDTH)
    amplitude = first + second_coupling * second + continuum
    return ld.Model(amplitude.norm_sqr() + 0.2)


def export_search_fixtures(
    output: Path, model: ld.Model, mass_squared: ld.Expr, data: ld.Dataset, mc: ld.Dataset
) -> None:
    """Write fixed binary64 rows and source graphs for the Rust search benchmark."""
    low, high = FIT_BOUNDS
    mass_bounds_mev = (low * 1000, high * 1000)
    mass = 0.001 * ld.parameter('mass_mev', initial=mass_bounds_mev, bounds=mass_bounds_mev, unit='MeV')
    continuum_bounds = (0.35, 0.8)
    continuum = ld.parameter('continuum', initial=continuum_bounds, bounds=continuum_bounds)
    magnitude_bounds = (0.45, 0.9)
    phase_bounds = (0.4, 1.25)
    magnitude = ld.parameter('second_magnitude', initial=magnitude_bounds, bounds=magnitude_bounds)
    phase = ld.parameter('second_phase', initial=phase_bounds, bounds=phase_bounds)
    models = {
        1: model,
        2: build_model(mass_squared, mass=mass, continuum=continuum),
        4: build_model(mass_squared, mass=mass, continuum=continuum, second_coupling=magnitude * ld.cis(phase)),
    }
    for dimension, candidate in models.items():
        (output / f'model-{dimension}.json').write_text(candidate.to_json(), encoding='utf-8')
    for name, dataset in (('data', data), ('mc', mc)):
        with (output / f'{name}.bin').open('wb') as handle:
            for batch in dataset.batches():
                weights = batch.weights
                if weights is None:
                    weights = np.ones(len(batch))
                np.column_stack((batch.p4s['X'], weights)).astype('<f8').tofile(handle)


def style_axes(ax: plt.Axes, *, grid: bool = True) -> None:
    """Keep data, reference lines, and labels visually distinct."""
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#8b9caa')
    ax.tick_params(color='#8b9caa', labelcolor=INK)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    if grid:
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def plot_spectrum(
    output: Path, model: ld.Model, data: ld.Dataset, mass_squared: ld.Expr, global_mass: float, local_mass: float
) -> None:
    """Overlay the exact mass marginal up to overall normalization."""
    observed = np.sqrt(ld.Model(mass_squared).evaluate(data, real=True))
    edges = np.linspace(*MASS_RANGE, 26)
    counts, _ = np.histogram(observed, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]
    grid = np.linspace(*MASS_RANGE, 900)

    # The amplitude depends only on the invariant mass, so X can be at rest here.
    momenta = np.zeros((len(grid), 4))
    momenta[:, 0] = grid
    mass_scan = ld.Dataset.from_arrays(p4s={'X': momenta}, scalars={})
    proton_mass = ld.particles.PROTON.mass
    kaon_mass = ld.particles.K_SHORT.mass
    cm_squared = proton_mass**2 + 2.0 * proton_mass * BEAM_ENERGY
    pair_momentum = np.sqrt((cm_squared - (grid + proton_mass) ** 2) * (cm_squared - (grid - proton_mass) ** 2))
    pair_momentum /= 2.0 * np.sqrt(cm_squared)
    # The two integrated phase spaces multiply the intensity by a factor proportional to p_X * p_K / M.
    phase_space = pair_momentum * np.sqrt((grid / 2.0) ** 2 - kaon_mass**2) / grid

    fig, ax = plt.subplots(figsize=(9.6, 4.9), layout='constrained')
    style_axes(ax)
    ax.stairs(counts, edges, fill=True, color='#e6eef4', linewidth=0)
    ax.errorbar(
        centers, counts, yerr=np.sqrt(counts), fmt='o', color=INK, markersize=3.5, capsize=2, label='Pseudo-data'
    )
    for mass, label, color, line_style in [
        (TRUE_MASS, f'Generated · {TRUE_MASS:.3f} GeV', TRUTH_COLOR, '--'),
        (global_mass, f'Global fit · {global_mass:.3f} GeV', GLOBAL_COLOR, '-'),
        (local_mass, f'Other L-BFGS-B minimum · {local_mass:.3f} GeV', LOCAL_COLOR, ':'),
    ]:
        density = phase_space * model.evaluate(mass_scan, parameters={'mass': mass}, real=True)
        expected = density * (len(observed) * bin_width / np.trapezoid(density, grid))
        ax.plot(grid, expected, label=label, color=color, linestyle=line_style, linewidth=2.3)

    ax.set(xlim=MASS_RANGE, ylim=(0, None), xlabel=r'$K_S K_S$ invariant mass (GeV)', ylabel='Events per bin')
    ax.set_title(r'Certified pseudo-data for $\gamma p \to (K_S K_S)\,p$', loc='left', color=INK, weight='bold', pad=12)
    ax.legend(loc='upper right', frameon=False, labelcolor=INK)
    fig.savefig(output, dpi=175, facecolor='white')
    plt.close(fig)


def plot_landscape(
    output: Path,
    likelihood: ld.Likelihood,
    minimum: tuple[float, float],
    restarts: list[ld.FitResult],
    global_mass: float,
    local_mass: float,
) -> None:
    """Show the likelihood on the fit box and where each restart landed."""
    reference = min(fit.objective for fit in restarts)

    def delta_objective(mass: float) -> float:
        return likelihood.value({'mass': mass}) - reference

    grid = np.linspace(*FIT_BOUNDS, 525)
    lo, hi = minimum
    zoom = np.linspace(max(FIT_BOUNDS[0], global_mass - 0.022), min(FIT_BOUNDS[1], global_mass + 0.022), 140)
    global_objective = delta_objective(global_mass)
    local_objective = delta_objective(local_mass)

    fig = plt.figure(figsize=(10.9, 7.3), layout='constrained')
    layout = fig.add_gridspec(2, 2, width_ratios=[2.0, 1.0], height_ratios=[1.05, 1.0])
    landscape = fig.add_subplot(layout[0, 0])
    detail = fig.add_subplot(layout[0, 1])
    starts = fig.add_subplot(layout[1, :], sharex=landscape)
    for ax in (landscape, detail, starts):
        style_axes(ax, grid=ax is not starts)

    landscape.plot(grid, [delta_objective(mass) for mass in grid], color=INK, linewidth=2)
    landscape.axvline(TRUE_MASS, color=TRUTH_COLOR, linestyle='--', linewidth=1.3)
    landscape.scatter(global_mass, global_objective, color=GLOBAL_COLOR, zorder=3)
    landscape.scatter(local_mass, local_objective, color=LOCAL_COLOR, zorder=3)
    landscape.annotate(
        f'Other minimum\n+{local_objective:.2f}',
        (local_mass, local_objective),
        xytext=(-6, 31),
        textcoords='offset points',
        ha='center',
        color=LOCAL_COLOR,
    )
    landscape.set(ylabel=r'$\Delta(-2\log\mathcal{L})$', xlim=FIT_BOUNDS)
    landscape.set_title('Likelihood across the shared fit bounds', loc='left', fontsize=12, weight='bold', color=INK)

    detail.axhspan(
        lo - reference, hi - reference, color=GLOBAL_COLOR, alpha=0.16, label=f'Certified gap · {hi - lo:.3f}'
    )
    detail.plot(zoom, [delta_objective(mass) for mass in zoom], color=INK, linewidth=1.8)
    detail.axvline(TRUE_MASS, color=TRUTH_COLOR, linestyle='--', linewidth=1.3, label='Generated mass')
    detail.scatter(global_mass, global_objective, color=GLOBAL_COLOR, s=25, zorder=3, label='Global fitted point')
    detail.set(xlim=(zoom[0], zoom[-1]), xlabel='Mass (GeV)')
    detail.set_title('Near the global minimum', loc='left', fontsize=12, weight='bold', color=INK)
    detail.legend(loc='upper center', edgecolor='none', facecolor='white', framealpha=0.95, fontsize=8, labelcolor=INK)

    starts.axvline(global_mass, color=GLOBAL_COLOR, linewidth=0.9, alpha=0.35)
    starts.axvline(local_mass, color=LOCAL_COLOR, linewidth=0.9, alpha=0.35)
    for index, fit in enumerate(restarts, start=1):
        initial = fit.raw.x0[0]
        final = fit.named_parameters['mass']
        color = GLOBAL_COLOR if abs(final - global_mass) <= RESTART_MASS_TOLERANCE else LOCAL_COLOR
        starts.plot([initial, final], [index, index], color=color, alpha=0.5, linewidth=1.1)
        starts.scatter(initial, index, s=18, facecolor='white', edgecolor=color, linewidth=1, zorder=3)
        starts.scatter(final, index, s=18, color=color, zorder=3)
    starts.set(
        ylim=(len(restarts) + 0.7, 0.3), yticks=[1, 5, 10, 15, 20], ylabel='Restart', xlabel='Resonance mass (GeV)'
    )
    starts.set_title(
        'L-BFGS-B restarts · open circles are starts, filled circles are endpoints',
        loc='left',
        fontsize=12,
        weight='bold',
        color=INK,
    )
    fig.savefig(output, dpi=175, facecolor='white')
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/python-certified-amplitude-fit'))
    parser.add_argument('--absolute-tolerance', type=float, default=0.35)
    parser.add_argument('--max-evaluations', type=int, default=16_000)
    parser.add_argument('--export-search-fixtures', action='store_true', help='write Rust benchmark inputs and exit')
    return parser.parse_args()


def main() -> None:
    """Generate, fit, time, and plot a seeded closure test."""
    args = _parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.switch_backend('Agg')

    generator = build_generator()
    mass_squared = ld.Vec4.event('X').m2()
    mass = ld.parameter('mass', initial=FIT_BOUNDS, bounds=FIT_BOUNDS, unit='GeV')
    model = build_model(mass_squared, mass)

    # The weighted phase-space sample is used only for likelihood normalization.
    accepted_mc, _ = generator.weighted(MC_EVENTS, seed=MC_SEED)
    (data, report), generation_seconds = timed(
        generator.unweighted,
        DATA_EVENTS,
        model=model,
        parameters={'mass': TRUE_MASS},
        proven_envelope=True,
        max_proposals=100_000,
        seed=DATA_SEED,
    )
    if (weight_interval := report.proven_weight_interval) is None or report.envelope != weight_interval[1]:
        message = 'generation did not use the certified rejection ceiling'
        raise RuntimeError(message)

    if args.export_search_fixtures:
        export_search_fixtures(args.output, model, mass_squared, data, accepted_mc)
        return

    likelihood = ld.Likelihood([ld.NLL(model, data=data, accepted_mc=accepted_mc)])
    # Each solver inherits the bounds declared on the mass parameter.
    local_config = ld.ganesh.LBFGSBConfig(error_mode='skip')
    terminators = [ld.ganesh.MaxSteps(120)]

    initial = likelihood.sample_parameters(seed=RESTART_SEED)
    single, single_seconds = timed(likelihood.fit, initial, config=local_config, terminators=terminators)
    if not isinstance(single, ld.FitResult):
        message = 'expected an L-BFGS-B fit result'
        raise TypeError(message)
    restarts, restarts_seconds = timed(
        likelihood.fit_restarts, RESTARTS, config=local_config, seed=RESTART_SEED, terminators=terminators
    )

    bounded_config = ld.BoundedFitConfig(absolute_tolerance=args.absolute_tolerance)
    bounded, bounded_seconds = timed(likelihood.fit, config=bounded_config, max_evaluations=args.max_evaluations)
    if not isinstance(bounded, ld.BoundedFitResult):
        message = 'expected a bounded fit result'
        raise TypeError(message)
    parameters, minimum = bounded.parameters, bounded.minimum
    if parameters is None or minimum is None:
        message = f'global fit returned no bounded solution ({bounded.stop_reason})'
        raise RuntimeError(message)

    global_mass = parameters['mass']
    best = min(restarts, key=lambda fit: fit.objective)
    other_fits = [fit for fit in restarts if abs(fit.named_parameters['mass'] - global_mass) > RESTART_MASS_TOLERANCE]
    if not other_fits:
        message = 'no restart reached the second basin for the seeded example'
        raise RuntimeError(message)
    local = min(other_fits, key=lambda fit: fit.objective)
    local_mass = local.named_parameters['mass']
    summary = {
        'fit_bounds_gev': FIT_BOUNDS,
        'generated_mass_gev': TRUE_MASS,
        'data_events': len(data),
        'normalization_events': len(accepted_mc),
        'generation': {
            'seconds': generation_seconds,
            'proposals': report.proposals,
            'acceptance_rate': report.acceptance_rate,
            'certified_ceiling': report.envelope,
            'largest_reported_weight': report.maximum_weight,
        },
        'single_lbfgsb': {
            'seconds': single_seconds,
            'initial_mass_gev': initial[0],
            'mass_gev': single.named_parameters['mass'],
            'objective': single.objective,
        },
        'restarts': {
            'seconds': restarts_seconds,
            'mean_seconds_per_start': restarts_seconds / len(restarts),
            'converged': sum(fit.converged for fit in restarts),
            'matching_global_within_1_mev': len(restarts) - len(other_fits),
            'best_mass_gev': best.named_parameters['mass'],
            'best_objective': best.objective,
            'other_mass_gev': local_mass,
            'other_delta_objective': local.objective - best.objective,
            'runs': [
                {
                    'initial_mass_gev': float(fit.raw.x0[0]),
                    'mass_gev': fit.named_parameters['mass'],
                    'objective': fit.objective,
                    'converged': fit.converged,
                }
                for fit in restarts
            ],
        },
        'global_fit': {
            'seconds': bounded_seconds,
            'mass_gev': global_mass,
            'stop_reason': bounded.stop_reason,
            'minimum': minimum,
            'gap': bounded.gap,
            'box_evaluations': bounded.box_evaluations,
            'singleton_evaluations': bounded.singleton_evaluations,
            'sample_objective': bounded.sample_objective,
        },
    }
    summary_json = json.dumps(summary, indent=2)
    (args.output / 'summary.json').write_text(summary_json + '\n', encoding='utf-8')
    print(summary_json)
    plot_spectrum(args.output / 'mass-spectrum.png', model, data, mass_squared, global_mass, local_mass)
    plot_landscape(args.output / 'fit-landscape.png', likelihood, minimum, restarts, global_mass, local_mass)


if __name__ == '__main__':
    main()
