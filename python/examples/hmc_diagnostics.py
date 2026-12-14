# /// script
# requires-python = ">=3.11"
# dependencies = ["laddu", "numpy>=2", "matplotlib>=3.10"]
#
# [tool.uv.sources]
# laddu = { path = "../laddu" }
# ///
"""
Compare Hamiltonian Monte Carlo trajectories against an exact Gaussian posterior.

Run from the repository root with uv run python/examples/hmc_diagnostics.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import StrMethodFormatter


def autocorrelation(x: np.ndarray, largest_lag: int) -> np.ndarray:
    """Estimate the autocorrelation from one ordered chain, including lag zero."""
    centered = x - x.mean()
    products = np.correlate(centered, centered, mode='full')
    start = len(x) - 1
    return products[start : start + largest_lag + 1] / products[start]


def draw(chains: list[np.ndarray], mean: np.ndarray, cov: np.ndarray, output: Path) -> None:
    fig, axes = plt.subplot_mosaic(
        [['short', 'joint'], ['long', 'joint'], ['acf', 'joint']],
        figsize=(10.7, 5.8),
        width_ratios=[1.35, 1],
        height_ratios=[1, 1, 1.2],
        layout='constrained',
    )
    acf, joint = axes['acf'], axes['joint']
    for key, label, chain, color in zip(
        ['short', 'long'], ['One step', 'Nine steps'], chains, ['#c0541d', '#007c73'], strict=True
    ):
        ax = axes[key]
        ax.axhline(mean[1], color='#556578', ls='--', lw=1.2)
        ax.plot(chain[:400, 1], lw=1.1, color=color)
        ax.set(ylim=(-0.3, 2.3), xlim=(0, 400), ylabel='Slope', yticks=[0, 1, 2])
        ax.set_title(label + ' per trajectory', loc='left', weight='bold', fontsize=10)
        acf.plot(autocorrelation(chain[:, 1], 100), color=color, label=label, lw=2)
    axes['long'].set_xlabel('Retained draw')
    axes['short'].tick_params(labelbottom=False)
    acf.axhline(0, lw=1, color='#8597aa')
    acf.set(xlabel='Lag (draws)', ylabel='Correlation', ylim=(-0.16, 1.1), xlim=(0, 100))
    acf.legend(loc='upper right', fontsize=9, frameon=False)
    joint.scatter(*chains[1].T, s=6, color='#007c73', alpha=0.24, linewidths=0)
    theta = np.linspace(0, 2 * np.pi, 150)
    unit = np.array([np.cos(theta), np.sin(theta)])
    for p, style in [(0.68, '-'), (0.95, '--')]:
        radius = np.sqrt(-2 * np.log(1 - p))
        points = mean[:, None] + radius * (np.linalg.cholesky(cov) @ unit)
        joint.plot(*points, color='#172d4c', lw=1.5, ls=style, label=f'Exact {p:.0%}')
    joint.set(xlabel='Offset', ylabel='Slope')
    joint.set_title('Nine steps vs. exact posterior', weight='bold', loc='left', fontsize=11)
    joint.legend(frameon=False, fontsize=9, loc='upper right')
    for ax in axes.values():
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
    t = np.linspace(0, 1, 18)
    sigma = 0.40
    rng = np.random.default_rng(177)
    y = 1.4 + 0.7 * t + rng.normal(0, sigma, len(t))
    data = ld.Dataset.from_arrays(scalars={'time': t, 'observed': y, 'sigma': np.full_like(t, sigma)})
    offset = ld.parameter('offset', initial=1.0)
    slope = ld.parameter('slope', initial=0.0)
    model = ld.Model(offset + slope * ld.scalar('time'))
    likelihood = ld.Likelihood([ld.GaussianNLL(model, data=data)])

    design = np.column_stack([np.ones_like(t), t])
    cov = np.linalg.inv(design.T @ design) * sigma**2
    mean = np.linalg.lstsq(design, y, rcond=None)[0]

    plan = ld.ganesh.SamplingPlan(warmup=500, draws=2000)
    chains = []
    for steps in (1, 9):
        config = ld.ganesh.HMCConfig(step_size=0.04, leapfrog_steps=steps, sampling_plan=plan)
        result = likelihood.sample(mean, config=config, seed=440)
        draws = np.column_stack([result.trace(name)[0] for name in ('offset', 'slope')])
        chains.append(draws)
        stats = result.diagnostics()
        print(f'{steps} leapfrog step(s), {result.mean_acceptance_rate:.1%} accepted')
        print('ESS in parameter order', stats.ess)
        print('Autocorrelation times', stats.autocorrelation_times)
        print(f'Slope correlation at lag one {autocorrelation(draws[:, 1], 1)[1]:.3f}')
        np.testing.assert_equal(draws.shape, (2000, 2))
    draw(chains, mean, cov, output)
    report = compare_budget(likelihood)
    draw_budget(report, mean[1], output.with_name('hmc-budget.png'))
    # Check this seeded run against the known posterior.
    np.testing.assert_allclose(chains[1].mean(axis=0), mean, atol=0.05, rtol=0)
    np.testing.assert_allclose(np.cov(chains[1].T), cov, rtol=0.15, atol=0)


def compare_budget(likelihood: ld.Likelihood):
    """Compare independent slope traces for the same number of gradient calls."""
    starts = [[0, 0], [0, 2], [2, 0], [2, 2]]
    report = []
    for steps in (1, 9):
        plan = ld.ganesh.SamplingPlan(warmup=4500 // steps, draws=18000 // steps)
        config = ld.ganesh.HMCConfig(step_size=0.04, leapfrog_steps=steps, sampling_plan=plan)
        runs = [likelihood.sample(start, config=config, seed=440 + i) for i, start in enumerate(starts)]
        slopes = np.stack([run.trace('slope')[0] for run in runs])
        stats = ld.ganesh.independent_chain_diagnostics(slopes)
        gradients = sum(run.evals.g for run in runs)
        acceptance = np.mean([run.mean_acceptance_rate for run in runs])
        print(steps, gradients, stats.r_hat, stats.ess_bulk, stats.ess_tail, stats.mcse_mean)
        report.append((steps, gradients, slopes, acceptance, stats))
    return report


def draw_budget(report, center: float, output: Path) -> None:
    colors = ['#087873', '#cd5416', '#7056a2', '#3571b7']
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.35), sharey=True)
    fig.subplots_adjust(left=0.081, right=0.975, top=0.713, bottom=0.335, wspace=0.12)
    fig.text(
        0.045, 0.918, 'How much precision does the same HMC budget buy?', fontsize=17, weight='bold', color='#172f44'
    )
    gradients = report[0][1]
    np.testing.assert_equal(gradients, report[1][1])
    fig.text(
        0.045,
        0.855,
        f'Four independent chains per setting  •  {gradients:,} gradient evaluations per setting, including warmup',
        fontsize=11,
        color='#40566c',
    )
    for ax, (steps, _, slopes, acceptance, stats) in zip(axes, report, strict=True):
        count = np.arange(1, slopes.shape[1] + 1)
        means = np.cumsum(slopes, axis=1) / count
        for line, color in zip(means, colors, strict=True):
            ax.plot(steps * count, line, lw=1.45, color=color, alpha=0.92)
            ax.scatter(steps * count[-1], line[-1], s=22, color=color, zorder=6, edgecolor='white', linewidth=0.6)
        ax.axhline(center, color='#192f44', ls='--', lw=1.3)
        ax.set(xlim=(0, 18400), ylim=(0.62, 1.44), xticks=[0, 4500, 9000, 13500, 18000], yticks=[0.7, 0.9, 1.1, 1.3])
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        label = '1 leapfrog step' if steps == 1 else f'{steps} leapfrog steps'
        ax.text(0, 1.084, label, weight='bold', fontsize=12, transform=ax.transAxes)
        ax.text(
            1, 1.09, f'{count[-1]:,} draws / chain', color='#40566c', ha='right', fontsize=10, transform=ax.transAxes
        )
        clean(ax)
        ax.set_xlabel('Post-warmup gradient evaluations per chain', labelpad=6)
        left, _, width, _ = ax.get_position().bounds
        fig.add_artist(
            FancyBboxPatch(
                (left, 0.082),
                width,
                0.132,
                boxstyle='round,pad=0.006,rounding_size=0.008',
                ec='none',
                fc='#f1f5fa' if steps == 1 else '#e8f5f2',
                transform=fig.transFigure,
                zorder=-1,
            )
        )
        fields = [
            ('Accepted', f'{acceptance:.2%}'),
            (r'$\widehat R$', f'{stats.r_hat:.4f}'),
            ('Bulk ESS', f'{stats.ess_bulk:,.0f}'),
            ('Tail ESS', f'{stats.ess_tail:,.0f}'),
            ('Mean MCSE', f'{stats.mcse_mean:.4f}'),
        ]
        for i, (label, value) in enumerate(fields):
            x = left + width * (i + 0.5) / len(fields)
            fig.text(x, 0.168, label, fontsize=9, color='#40566c', ha='center')
            fig.text(x, 0.107, value, fontsize=11.3, weight='bold', ha='center', color='#19324b')
    axes[0].set_ylabel('Running mean of slope', labelpad=7)
    fig.text(
        0.5,
        0.022,
        f'Each color follows one chain.  The dashed line marks the exact posterior mean of the slope ({center:.4f}).',
        fontsize=9.6,
        ha='center',
        color='#40566c',
    )
    fig.savefig(output, dpi=175, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('target/hmc-diagnostics.png'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output)
