# Do the fit intervals cover the truth?

Suppose every event appears four times after joining two tables.
A fit finds exactly the value you got before the join. Can you still
trust its error bar? Run the whole experiment many times and count
how often the reported intervals include the true parameter.

```{figure} figures/fit-coverage.png
:alt: Four copies of each event leave fitted centers unchanged but cut interval widths in half. The resulting pulls are twice as wide and coverage falls below the diagonal.

Each pair on the left comes from the same experiment. The two plots
on the right use all 600 experiments. The marked points on the
coverage curves correspond to nominal 95% intervals.
```

Run `uv run python/examples/fit_coverage.py` from the repository root to
write `target/fit-coverage.png`.

## Generate independent experiments

Use a known angular density $p(x\mid a)=(1+ax)/2$ on $[-1,1]$,
with $a=0.45$. This makes it easy to generate independent samples
by inverting the cumulative probability. The accepted Monte Carlo
grid is symmetric, so the average of the linear term vanishes exactly
in the mathematical normalization.

```{literalinclude} ../../python/examples/fit_coverage.py
:language: python
:start-at: from statistics import NormalDist
:end-before: def draw
```

```{literalinclude} ../../python/examples/fit_coverage.py
:language: python
:start-at: rng = np.random
:end-at: experiments = 600
:dedent: 4
```

## Fit the same measurements two ways

Generate 160 fresh events per experiment. Fit them once as recorded
and once with four copies of each row. Store the fitted values and
their standard errors side by side. Stop on a failed fit so it
cannot silently disappear from the coverage count.

```{literalinclude} ../../python/examples/fit_coverage.py
:language: python
:start-at: values = np.empty
:end-at: np.testing.assert_allclose(errors
:dedent: 4
```

Repeating the rows multiplies the parameter-dependent part of
the negative log likelihood by four. Its minimum stays put and its
curvature quadruples, so the inverse-curvature standard error
shrinks by a factor of two. The independent information is unchanged.

A pull is $(\hat a-a)/\hat\sigma_a$. If the normal approximation is
accurate and the error scale is right, the pull distribution should
be centered near zero with width near one. Here the measured widths
are 1.05 and 2.09.

## Turn pulls into a calibration curve

For nominal central coverage $p$, a symmetric Gaussian interval
contains the truth exactly when the absolute pull is at most
$\Phi^{-1}((1+p)/2)$. Compare each pull to all the thresholds
at once. Averaging over experiments gives one curve per analysis.

```python
probabilities = np.linspace(0, 0.99, 100)
cutoffs = np.array([NormalDist().inv_cdf((1 + p) / 2) for p in probabilities])
fig, (hist, curve) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
curve.plot([0, 1], [0, 1], "--", color="0.4")
for j, label in enumerate(["Once", "Four copies"]):
    hist.hist(pulls[:, j], bins=np.linspace(-7, 7, 36), density=True,
              histtype="step", label=label)
    fraction = (np.abs(pulls[:, j, None]) <= cutoffs).mean(axis=0)
    curve.plot(probabilities, fraction, label=label)
    print(label, f"Coverage at 95% = {fraction[95]:.1%}")
hist.set(xlabel="Pull", ylabel="Density")
hist.legend()
curve.set(xlabel="Nominal coverage", ylabel="Observed coverage")
plt.show()
```

The seeded run covers 93.7% of the time for unique events and 65.5%
for duplicated events. At 600 independent repetitions, even a
perfectly calibrated 95% interval has a Monte Carlo standard error
of about 0.9 percentage points on the measured coverage.

**Try it.** Increase the event count while keeping the number of
experiments fixed. Which effect survives? For genuine repeated
observations, model their dependence. See {doc}`bootstrap-groups`
for keeping related rows together when resampling. Grouping the
bootstrap alone leaves the original likelihood unchanged.
