# Check an HMC chain against an exact posterior

Hamiltonian Monte Carlo (HMC) uses gradients to propose a new
parameter vector. A high acceptance rate sounds reassuring, but how
far does the chain move? Start with a straight line so we can work
out the target distribution and check the samples against it.

```{figure} figures/hmc-diagnostics.png
:alt: The one-step slope trace wanders slowly. Nine steps reduce the autocorrelation and the sampled offset and slope follow the exact posterior ellipses.

Both runs accept about 98% of proposals. The top two panels show the
first 400 retained slopes on the same scale. The correlation panel
uses all 2,000 retained draws in each chain.
```

Run `uv run python/examples/hmc_diagnostics.py` from the repository root to
write `target/hmc-diagnostics.png` and `target/hmc-budget.png`.

## Build a target with a known answer

Measure $y=a+bt$ with independent Gaussian errors of known width
$\sigma$. Give the offset and slope flat priors over the real line.
The design matrix $X$ has columns $1$ and $t$. It has full column
rank, so the posterior is a proper Gaussian with mean equal to the
least-squares solution and covariance $\sigma^2(X^\mathsf{T}X)^{-1}$.

```{literalinclude} ../../python/examples/hmc_diagnostics.py
:language: python
:start-at: import laddu
:end-before: def draw
```

```{literalinclude} ../../python/examples/hmc_diagnostics.py
:language: python
:start-at: t = np.linspace
:end-at: mean = np.linalg
:dedent: 4
```

## Change how far each proposal travels

Pass a single starting point to `Likelihood.sample`. Start both
chains at the analytic mean to isolate the effect of trajectory
length. Hold the integration step size fixed and change the number
of leapfrog steps per proposal.

```{literalinclude} ../../python/examples/hmc_diagnostics.py
:language: python
:start-at: plan = ld.ganesh
:end-at: np.testing.assert_equal(draws.shape
:dedent: 4
```

`result.trace("slope")` selects one parameter and keeps the walker
and draw axes. HMC has a single walker, so `[0]` gives 2,000 slopes.
The acceptance counters include warmup. The stored draws exclude it.

`result.diagnostics()` returns one estimate per parameter in
`result.parameter_names` order. The integrated autocorrelation time
$\tau$ measures the effect of serial dependence on the precision of
the mean. For $N$ retained draws, the effective sample size (ESS) is
$N/\tau$. In these runs the 2,000 slopes have estimated ESS of about
27 and 611. The lag plot below shows why.

## Plot autocorrelation and the exact contours

Keep the draws in time order for autocorrelation. At lag $k$ the
helper compares the centered slope series with itself shifted by
$k$ draws, normalized by its sum of squares at lag zero.

For two independent standard normals, a disk of radius $r$ contains
probability $1-e^{-r^2/2}$. Transform its boundary by a Cholesky
factor of the covariance and shift by the mean to draw the exact
joint posterior contours.

```python
fig, (trace, acf, joint) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
for steps, chain in zip([1, 9], chains, strict=True):
    trace.plot(chain[:400, 1], alpha=0.75)
    acf.plot(autocorrelation(chain[:, 1], 100), label=f"{steps} steps")
trace.set(xlabel="Retained draw", ylabel="Slope")
acf.set(xlabel="Lag", ylabel="Autocorrelation")
acf.legend()
joint.scatter(*chains[1].T, s=4, alpha=0.2)
theta = np.linspace(0, 2 * np.pi, 150)
circle = np.array([np.cos(theta), np.sin(theta)])
for p, style in [(0.68, "-"), (0.95, "--")]:
    radius = np.sqrt(-2 * np.log(1 - p))
    ellipse = mean[:, None] + radius * (np.linalg.cholesky(cov) @ circle)
    joint.plot(*ellipse, style, color="black", label=f"{p:.0%}")
joint.set(xlabel="Offset", ylabel="Slope")
joint.legend()
plt.show()
```

In the seeded runs, the correlation of consecutive slopes falls
from 0.988 to 0.519. Nine steps cost more gradient evaluations per
draw. Does that change the conclusion?

## Give both settings the same gradient budget

Start four independent chains from dispersed points with separate
seeds. Reserve 4,500 gradient evaluations per chain for warmup
and 18,000 for sampling. Check actual counts with `run.evals.g`.
Each chain also evaluates the gradient once at its initial point.

```{literalinclude} ../../python/examples/hmc_diagnostics.py
:language: python
:start-at: def compare_budget
:end-before: def draw_budget
```

```python
report = compare_budget(likelihood)
fig, axes = plt.subplots(1, 2, sharey=True, layout="constrained")
for ax, (steps, gradients, slopes, acceptance, stats) in zip(axes, report, strict=True):
    n = np.arange(1, slopes.shape[1] + 1)
    running = slopes.cumsum(axis=1) / n
    ax.plot(steps * n, running.T)
    ax.axhline(mean[1], color="black", ls="--")
    ax.set(title=f"{steps} step(s), bulk ESS {stats.ess_bulk:.0f}", xlabel="Gradients per chain")
axes[0].set_ylabel("Running mean of slope")
plt.show()
```

```{figure} figures/hmc-budget.png
:alt: With 90,004 gradients per setting, four chains with nine leapfrog steps settle closer to the exact mean and give a larger effective sample size.

Each line uses one row of `slopes`. The dashed line gives us a check
we rarely have in a real fit.
```

Pass an array shaped `(independent runs, retained draws)` for one
quantity to `ld.ganesh.independent_chain_diagnostics`. Read the
diagnostics together.

- `r_hat` takes the larger available value of `rank_r_hat` and
  `folded_r_hat`. The first compares ranks across split chains.
  Folding around the pooled median also tests differences in spread.
  Both settings have $\widehat R$ near one, which alone says little
  about precision.
- `ess_bulk` estimates the information in the rank-transformed draws.
  `ess_tail` reports the smaller ESS for the two tail indicators
  at the 5th and 95th percentiles.
- `mcse_mean` estimates the Monte Carlo standard error of the
  estimated mean, in slope units. It falls from 0.0222 to 0.00645.
  The uncertainty of the underlying slope is the same in both runs.

Here nine steps give about **10.9 times the bulk ESS** at equal gradient
cost. Timings will depend on the likelihood and the machine. Check wall
time too when choosing settings for a new analysis. A second mode can
still escape all four chains.

**Try it.** Recenter the time column with `t = t - t.mean()` before
creating the model data and the design matrix. The columns become
orthogonal. Check how the ellipse and the correlation at lag one
change. For an example with two separated modes, see
{doc}`phase-ambiguity`.
