# Predict a measurement beyond the fitted range

A decay measured for only a few microseconds can be explained by a
long lifetime and a low baseline, or a shorter lifetime and a higher
baseline. What would you expect to see if you kept recording?

```{figure} figures/posterior-prediction.png
:alt: Lifetime and baseline have a curved negative correlation. A narrow band for the mean signal and a wider band for future measurements extend beyond the fit data to ten held-out observations.

Every point on the left supplies a lifetime and baseline from the
same draw. The forecast also uses the corresponding amplitude.
The ten diamonds were kept out of the fit.
```

Run `uv run python/examples/posterior_prediction.py` from the repository root to
write `target/posterior-prediction.png`.

## Save the late measurements for a test

Start with the {doc}`first-fit` decay curve. Fit the first 22
measurements and reserve ten later ones. Assume independent Gaussian
noise of known width 0.07 at every time.

```{literalinclude} ../../python/examples/posterior_prediction.py
:language: python
:start-at: import laddu
:end-before: def clean
```

```{literalinclude} ../../python/examples/posterior_prediction.py
:language: python
:start-at: rng = np.random
:end-at: data = ld.Dataset
:dedent: 4
```

## Put a prior on the lifetime

Write the mean signal as $A\exp(-t/\tau)+b$. Work in
$\log\tau$ with time in microseconds, so $\tau$ is positive.
A Gaussian prior on the log lifetime implies a lognormal prior on
the lifetime. The optimizer finds a starting point for the sampler.
The priors contribute to both calculations.

```{literalinclude} ../../python/examples/posterior_prediction.py
:language: python
:start-at: t = ld.scalar
:end-before: walkers = target
:dedent: 4
```

## Take each prediction from a complete draw

`ESSInit` selects the ensemble slice sampler. It starts here with
16 walkers and retains 600 draws per walker. Preserve the walker
and draw axes when checking traces. For the marginal predictions
below, combine those axes and keep the parameter columns together.

```{literalinclude} ../../python/examples/posterior_prediction.py
:language: python
:start-at: walkers = target
:end-at: predictive_band = np.quantile
:dedent: 4
```

Each row of `curves` is one possible mean signal at all 201 times.
Each row of `replicas` simulates fresh measurements by adding a new
noise draw at every time. The 9,600 rows are correlated MCMC draws.
In the seeded sample, lifetime and baseline have a correlation of
about $-0.96$. Shuffling the columns independently would combine
lifetimes and baselines the fit strongly disfavors.

`ld.Ensemble.from_mcmc(result, discard=0)` keeps all retained draws.
The sampling plan already removed warmup. With `parameters=ensemble`,
`model.evaluate` matches the columns by name and reads the grid once.
It works the same way for a complex amplitude. Use a real intensity
model to predict counts. A bootstrap ensemble can also go directly into
`model.evaluate`. For a large sample, budget memory for the full
`(draws, events)` result.

## Draw both intervals and reveal the late data

```python
fig, (cloud, ax) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
cloud.scatter(tau, baseline, s=3, alpha=0.12)
cloud.set(xlabel="Lifetime (μs)", ylabel="Baseline")
ax.fill_between(grid, *predictive_band, alpha=0.25, label="New reading · 90%")
ax.fill_between(grid, mean_band[0], mean_band[2], alpha=0.5, label="Mean signal · 90%")
ax.plot(grid, mean_band[1], label="Median signal")
ax.errorbar(time, y, yerr=noise, fmt=".", color="black", label="In fit")
ax.scatter(future, unseen, marker="D", facecolor="white", edgecolor="C3", label="Held out")
ax.axvline(time[-1], ls="--", color="0.4")
ax.set(xlabel="Time (μs)", ylabel="Signal")
ax.legend()
plt.show()
```

Compare the diamonds with the wider band for new readings. Both
intervals are **pointwise**. A 90% band at each time does not give
a 90% probability that an entire trajectory stays inside it.
The seeded lifetime median is 1.66 μs, with a central 90% posterior
interval of 1.23 to 2.37 μs.

**Try it.** Extend the fitted time range to 5 μs, move the held-out
times beyond it and rerun the sampler. Compare the baseline spread
and the two band widths at 7 μs. Which uncertainty can a longer run
reduce?
