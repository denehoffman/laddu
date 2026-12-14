# Fit a curve with error bars

A detector records a signal at 26 times. Each point has its own measurement
uncertainty. Estimate the decay time, draw the fitted mean and its uncertainty,
then check where the fit misses the data.

```{figure} figures/decay-fit.png
:alt: The fitted exponential approaches a constant baseline. Most standardized residuals fall within one unit of zero.

The vertical bars describe individual measurements. The green band shows
how uncertainty in the three fitted parameters affects the predicted mean.
```

Run `uv run python/examples/decay_fit.py` from the repository root to
create `target/decay-fit.png`. To build the plot yourself, run the blocks
in order. This example is independent of {doc}`first-plot`.

## Create measurements

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/decay_fit.py
:language: python
:start-at: rng =
:end-at: data = ld.Dataset
:dedent: 4
```

Use `GaussianNLL` for independent measurements with known Gaussian standard
deviations. It looks for columns named `observed` and `sigma` by default.
Each row here is a signal measurement at a given time in microseconds.
If you have individual decay events, see {doc}`angular-fit` for an
unbinned likelihood.

## Write the model and fit it

Our model is $f(t)=A e^{-t/\tau}+B$. The time $t$ changes from row to
row. The optimizer changes $A$, $\tau$, and $B$ for all rows together.
Give $\tau$ a positive lower bound to keep the decay well-defined.

```{literalinclude} ../../python/examples/decay_fit.py
:language: python
:start-at: t = ld.scalar
:end-at: print(fit.named_parameters, fit.named_errors)
:dedent: 4
```

`ld.Model` turns the expression into an evaluator. `ld.GaussianNLL` specifies
how to compare the prediction with each row. `ld.Likelihood` combines
the terms and supplies `fit()`. Here there is just one term, so the
objective is the sum of squared residuals divided by their variances.

The fitted lifetime is about $1.64\,\mu\mathrm{s}$ for data generated at
$1.60\,\mu\mathrm{s}$. Inspect the uncertainty and convergence before
interpreting the difference.

```python
print(fit.stop_reason)
print(fit.named_errors["lifetime"])
```

## Evaluate the model between measurements

Pass an evenly spaced grid as a second dataset. It only needs the `time`
column because we are predicting the signal. Use the fitted parameters
explicitly so the curve goes through the fitted solution.

```{literalinclude} ../../python/examples/decay_fit.py
:language: python
:start-at: grid = np.linspace
:end-at: curve, band = model.evaluate_with_uncertainty
:dedent: 4
```

`curve` and `band` each have 301 entries. The first gives the fitted
mean and the second gives its standard error at each time. For a real
scalar model, `evaluate_with_uncertainty` uses the model gradient $g$
and the fitted covariance $C$ to compute $\sqrt{g C g^\mathsf{T}}$.
It matches both covariance axes by name and includes the correlations
between parameters. The lifetime error is about $0.11\,\mu\mathrm{s}$.

This approximation uses the local curvature of the fit. If the covariance
is unavailable, you can still plot `model.evaluate(points, parameters=fit.named_parameters, real=True)`
without a band. Avoid interpreting the band as the expected spread of a new
measurement.

## Check the residuals and draw the plot

Evaluate at the original times to calculate a pull for each measurement.
A pull of $+2$ means the data point lies two quoted measurement errors
above the predicted mean.

```{literalinclude} ../../python/examples/decay_fit.py
:language: python
:start-at: prediction = model.evaluate
:end-at: pulls =
:dedent: 4
```

```python
fig, (top, bottom) = plt.subplots(
    2, 1, sharex=True, height_ratios=[3, 1], layout="constrained"
)
top.errorbar(time, measured, yerr=error, fmt="o", color="black")
top.plot(grid, curve, color="teal")
top.fill_between(grid, curve - band, curve + band, color="teal", alpha=0.25)
top.set_ylabel("Signal (a.u.)")
bottom.axhspan(-1, 1, color="lightgray", alpha=0.4)
bottom.axhline(0, color="gray")
bottom.scatter(time, pulls)
bottom.set(xlabel="Time (µs)", ylabel="Pull")
plt.show()
```

Check that `pulls @ pulls` agrees with `fit.objective`. Here
$\chi^2\simeq21.04$ for $26-3=23$ degrees of freedom. A run of positive
pulls late in time could indicate a missing baseline.

**Try it.** Replace `baseline` with `0.0` in the model, refit, and inspect
the last few pulls. How does the fitted lifetime compensate?

Next, {doc}`angular-fit` fits individual events, where the detector changes
the shape you observe. See {doc}`likelihoods` for combining event data and
measurements with error bars. To predict a new reading beyond the fit
range, try {doc}`posterior-prediction`.
