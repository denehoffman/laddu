# Separate a beam asymmetry from detector acceptance

A combined fit returns 0.586 for a simulated beam asymmetry of 0.60.
That looks reassuring until we fit the two runs separately. One gives
0.031 and the other hits the upper bound at 1.000. What went wrong?

Switch between samples and watch the **joint** estimate on the right.
The second sample keeps about a quarter of the horizontal run. All
vertical events stay the same.

::::{tab-set}
:::{tab-item} Both runs in full
![Polar plots show a rotating beam modulation and two fixed detector gaps. The separate fits disagree when acceptance is omitted.](figures/beam-acceptance.png)

Both joint estimates happen to lie near the input value.
:::
:::{tab-item} Quarter of horizontal run
![With fewer horizontal events the joint estimate moves to 0.937 if acceptance is ignored and stays near 0.63 if included.](figures/beam-acceptance-quarter.png)

With the same detector and physics, the estimate that ignores
acceptance jumps to 0.937. Including acceptance gives 0.628.
:::
::::

The polar radius is the angular density divided by its mean. Orange
dashes show the fitted physics before detection. Teal includes the
detector response. The orange crosses on the right show what happens
when the fit assumes uniform acceptance.

Run `uv run python/examples/beam_acceptance.py` from the repository
root to create both figures under `target/`. The following blocks
reproduce the full sample.

## Rotate the beam and keep the detector fixed

Use a horizontal beam in one run and a vertical beam in another. In this
example the shape at linear polarization $P$ and polarization angle
$\Phi$ is

$$
I(\phi) = 1 - P\Sigma\cos[2(\phi-\Phi)].
$$

The asymmetry $\Sigma$ is common to the two runs. Rotating $\Phi$ by
$90^\circ$ flips the sign of the cosine. Inefficient detector sectors
stay at the same laboratory azimuths in both runs.

```{literalinclude} ../../python/examples/beam_acceptance.py
:language: python
:start-at: import laddu
:end-before: def polar
```

The simulation accepts candidates with probability
$\epsilon(\phi) I(\phi)/(1+P)$. The two settings also have different
polarization magnitudes. We supply the known efficiency as weights on
a uniform integration grid. A second grid, `flat`, deliberately omits it.

```{literalinclude} ../../python/examples/beam_acceptance.py
:language: python
:start-at: horizontal = period
:end-at: vertical = period
:dedent: 4
```

```{literalinclude} ../../python/examples/beam_acceptance.py
:language: python
:start-at: nodes = np.deg2rad
:end-at: flat = ld.Dataset
:dedent: 4
```

## Share the physics and normalize each run

Use the same `sigma` parameter in both models. Each `NLL` gets its
own data and its own normalization integral. The two terms can share
the integration grid because the detector is the same. For different
detector configurations, pass the corresponding accepted sample to
each term.

```{literalinclude} ../../python/examples/beam_acceptance.py
:language: python
:start-at: phi = ld.scalar
:end-at: result.named_errors)
:dedent: 4
```

Here `fit_terms([h, v])` builds `ld.Likelihood([h, v])`, calls `fit()`,
and checks convergence. The joint result is $\Sigma=0.634\pm0.024$.
The error treats the supplied efficiencies and polarizations as known.

## Repeat with one assumption changed

Keep every observed event and every parameter definition fixed. Change
only the integration weights and compare the estimates.

```{literalinclude} ../../python/examples/beam_acceptance.py
:language: python
:start-at: fits = [fit_terms
:end-at: naive = np.array
:dedent: 4
```

| Sample | With acceptance | Assuming uniform acceptance |
| --- | ---: | ---: |
| Horizontal | 0.657 | 0.031 |
| Vertical | 0.584 | 1.000 |
| Joint | 0.634 | 0.586 |

In the horizontal run, the detector's modulation nearly cancels the
beam modulation. In the vertical run it reinforces it. Combining
the runs partly cancels those biases in this sample. A different
exposure ratio can shift the combined estimate.

## Draw the two angular distributions

`model.evaluate` returns the intensity at each azimuth. To predict
the detector distribution on this uniform grid, multiply by the
efficiency weights once. The data histogram already contains only
accepted events.

```python
fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(9, 4))
edges = np.linspace(0, 2*np.pi, 37)
for ax, data, model in zip(axes, [horizontal, vertical], [model_h, model_v], strict=True):
    hist = data.histogram(phi, bin_edges=edges)
    counts = np.asarray(hist.counts)
    ideal = model.evaluate(accepted, parameters=result.named_parameters, real=True)
    detected = ideal * accepted.weights()
    ax.plot(nodes, ideal / ideal.mean(), "--", label="Before detection")
    ax.plot(nodes, detected / detected.mean(), label="After detection")
    ax.scatter(hist.bin_centers, counts / counts.mean(), color="black", s=10)
    ax.set_ylim(0, 2.3)
axes[0].set_title("Horizontal")
axes[1].set_title("Vertical")
plt.show()
```

For the comparison panel, plot the three estimates in the same order
for both fits. Only the fits that include acceptance have error bars
in this comparison. An uncertainty based on the wrong detector model
would give a misleading impression of precision.

```python
fig, ax = plt.subplots()
rows = np.array([2, 1, 0])
errors = [fit.named_errors["sigma"] for fit in fits]
ax.axvline(0.60, ls=":", color="gray", label="Input")
ax.errorbar(corrected, rows, xerr=errors, fmt="o", label="With acceptance")
ax.scatter(naive, rows + 0.15, marker="x", label="Assuming uniform")
ax.set_yticks(rows, ["Horizontal", "Vertical", "Joint"])
ax.set_xlabel("Beam asymmetry")
ax.legend()
plt.show()
```

**Try it.** To reproduce the second tab, set
`horizontal = horizontal.subsample(0.25, seed=19)` once and rerun
from `h, v = terms(accepted)`. Try thinning the vertical run instead.
Predict the direction of the bias before fitting.

For more ways to share parameters between periods, see
{doc}`simultaneous-fits`. For a photon density matrix with both
linear and circular polarization, see {doc}`polarized-photoproduction`.
