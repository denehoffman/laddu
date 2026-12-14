# How stable is a partial wave?

A small error bar on a wave can be misleading when another wave
is missing. Start from the {doc}`angular-fit` idea, then fit the
same sample three times. Watch what happens to the P wave when the
D and F waves can also change.

```{figure} figures/wave-stability.png
:alt: The SP fit overestimates P intensity. Adding D brings it close to the generated value. Adding F stretches the ellipse of P and D coefficients.

The shaded region has no data. The dashed lines and star mark the
generating model. All three fits use the same events and acceptance.
```

Run `uv run python/examples/wave_stability.py` from the repository root to
write `target/wave-stability.png`.

## Generate an angular sample with a blind region

Let $x=\cos\theta$. Keep only $x\geq-0.48$. Use real $m=0$ waves
in the Legendre basis, with S fixed to one to set the scale of a
shape fit. Generate P and D coefficients of 0.32 and 0.28.
The sum of their absolute values plus one bounds the amplitude
magnitude over this interval, so we can use it for rejection sampling.

```{literalinclude} ../../python/examples/wave_stability.py
:language: python
:start-at: import laddu
:end-before: def clean
```

```{literalinclude} ../../python/examples/wave_stability.py
:language: python
:start-at: rng = np.random
:end-at: mc = ld.Dataset
:dedent: 4
```

The 5,000 midpoint nodes approximate uniform accepted Monte Carlo
for the normalization. They cover exactly the region used to draw the
data. Fitting with nodes in the blind region would imply that the
detector could see events there.

## Fit three nested amplitudes

Start with $1+p x$ and add one polynomial at a time **before**
squaring. Setting the extra coefficient to zero recovers the
preceding model. A worse minimum on adding a wave is a reason to
check the optimizer and starting values.

```{literalinclude} ../../python/examples/wave_stability.py
:language: python
:start-at: x = ld.scalar
:end-at: fits.append(fit)
:dedent: 4
```

## Compare the same quantity in every fit

Over the full angular range the integrated P intensity divided by
the integrated S intensity is $\int_{-1}^1 p^2 x^2\,dx / 2=p^2/3$.
This ratio extrapolates through the blind region. It has S alone
in the denominator. Propagate the fitted standard error with the
derivative $2p/3$.

```python
fig, (curves, ratios) = plt.subplots(1, 2, layout="constrained")
grid = np.linspace(-1, 1, 401)
scan = ld.Dataset.from_arrays(scalars={"x": grid})
curves.axvspan(-1, low, color="0.9")
ratios.axhline(100 * true_p**2 / 3, color="0.4", ls="--")
for i, ((name, wave), fit) in enumerate(zip(waves.items(), fits, strict=True)):
    intensity = ld.Model(wave.norm_sqr()).evaluate(scan, parameters=fit.named_parameters, real=True)
    curves.plot(grid, intensity, label=name)
    p = fit.named_parameters["p"]
    ratio = p**2 / 3
    error = 2 * abs(p) * fit.named_errors["p"] / 3
    ratios.errorbar(i, 100 * ratio, yerr=100 * error, fmt="o", capsize=4)
    print(name, fit.aic)
curves.set(xlabel="cos θ", ylabel="Intensity")
curves.legend()
ratios.set(xticks=range(3), xticklabels=list(waves), ylabel="Integrated P / S (%)")
plt.show()
```

The input ratio is 3.41%. The SP fit gives $9.55\pm0.69$ percent.
With D it drops to $3.21\pm0.62$ percent. With F it is
$2.93\pm1.30$ percent. The restricted angular range lets the waves
partly mimic one another.

To see this directly, transform a unit circle with the Cholesky
factor of the fitted P,D covariance. `covariance_for` selects both axes
by parameter name, including when F is present. Ask for `correlation_for`
with the same names to get the normalized matrix.

```python
angle = np.linspace(0, 2 * np.pi, 101)
circle = np.array([np.cos(angle), np.sin(angle)])
for name, fit in zip(["SPD", "SPDF"], fits[1:], strict=True):
    pair = ["p", "d"]
    center = fit.values_for(pair)
    cov = fit.covariance_for(pair)
    print(name, fit.correlation_for(pair)[0, 1])
    ellipse = center[:, None] + np.linalg.cholesky(cov) @ circle
    plt.plot(*ellipse, label=name)
plt.scatter(true_p, true_d, marker="*", color="black")
plt.xlabel("P coefficient")
plt.ylabel("D coefficient")
plt.legend()
plt.show()
```

Each ellipse is one covariance radius from the fit center. It shows
the local correlation and is smaller than a joint 68% Gaussian region.

**Try it.** Set `low = -1.0`, regenerate the sample and compare the
ellipses. To measure how often an interval contains its input value,
continue to {doc}`fit-coverage`.
