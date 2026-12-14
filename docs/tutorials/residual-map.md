# Find a correlation hidden by projections

Look at the two plots on top. The data are consistent with a flat line
in each angle. Would you accept a uniform angular model?

```{figure} figures/residual-map.png
:alt: Two flat angular projections hide a pattern of excesses and deficits that largely disappears when the fit includes a two-angle correlation.

The top panels show data with counting errors and the common prediction
of both models. Below, red means more events than predicted and blue
means fewer. All four panels use the same independent test sample.
```

Run `uv run python/examples/residual_map.py` to create
`target/residual-map.png`. The blocks below work in order.

## Choose a signal that cancels in both projections

Write $x=\cos\theta$ and add a term proportional to
$\sin(2\theta)\cos\phi$ to an isotropic intensity.

$$
I(x,\phi;\lambda) = 1 + \lambda\,2x\sqrt{1-x^2}\cos\phi.
$$

The added term is odd in $x$ and averages to zero over a full turn in
$\phi$. Integrating over either coordinate erases the entire signal.
This cancellation requires the uniform acceptance used here.

## Fit one sample and check another

Draw independent training and test samples at $\lambda=0.68$.
The helper `directions` makes an evenly spaced integration grid in
$x$ and $\phi$. Equal areas in these coordinates represent equal
solid angles.

```{literalinclude} ../../python/examples/residual_map.py
:language: python
:start-at: import laddu
:end-before: def draw
```

Only the training sample enters the unbinned likelihood. The sample
for checking predictions stays separate. Keeping $|\lambda|<1$
makes the intensity positive over the sphere.

```{literalinclude} ../../python/examples/residual_map.py
:language: python
:start-at: training = sample
:end-at: best = fit.named_parameters
:dedent: 4
```

The fit to 4,782 events gives $\hat\lambda\simeq0.715$. Now predict
the shape of the 23,795 test events.

## Average the prediction inside each cell

Use `joint_histogram` with identical edges on the test data and the
integration grid. Each cell contains $24\times24$ grid directions.
Weight each direction by the fitted intensity and normalize the sum
to the observed test count. This checks shape only.

```{literalinclude} ../../python/examples/residual_map.py
:language: python
:start-at: nx, ny =
:end-at: fit_residual =
:dedent: 4
```

Verify the surprising part directly. Summing over the second axis gives
the azimuth distribution. Summing over the first gives the polar-angle
cosine distribution. Both agree with the uniform prediction.

```python
for axis in (0, 1):
    np.testing.assert_allclose(expected.sum(axis=axis), flat.sum(axis=axis))
```

## Plot the discrepancy in two dimensions

For observed count $N$ and expected count $\mu$, plot the Pearson
residual $(N-\mu)/\sqrt{\mu}$. Use the **same** color limits and a neutral
color at zero. Transpose the arrays because `joint_histogram` puts
$\phi$ first, while `pcolormesh` expects its horizontal coordinate last.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for ax, residual in zip(axes, [null_residual, fit_residual], strict=True):
    mesh = ax.pcolormesh(np.rad2deg(phi_edges), x_edges, residual.T,
                         cmap="RdBu_r", vmin=-7, vmax=7)
    ax.set_xlabel("Azimuth (degrees)")
axes[0].set_ylabel(r"$\cos\theta$")
axes[0].set_title("Uniform prediction")
axes[1].set_title("With the correlation")
fig.colorbar(mesh, ax=axes, label="Pearson residual")
plt.show()
```

The root-mean-square residual falls from **2.48 to 1.02**. More
importantly, the large neighboring regions of the same sign disappear.
This is a visual diagnostic. Normalizing to the test count couples
the bins, and the fitted prediction also has uncertainty. Avoid reading
the color scale as a collection of independent significance tests.

**Try it.** Draw the azimuth projection using only the upper hemisphere.
The excess at $\phi=0$ should reappear. Change `x_edges[:-1] >= 0` to
`x_edges[1:] <= 0` to see it reverse.

```python
upper = x_edges[:-1] >= 0
fig, ax = plt.subplots()
for counts, label in [(observed, "Test data"), (expected, "Prediction")]:
    ax.stairs(counts[:, upper].sum(axis=1), np.rad2deg(phi_edges), label=label)
ax.set(xlabel="Azimuth (degrees)", ylabel="Events per bin")
ax.legend()
plt.show()
```

For an example where the detector itself creates angular structure,
continue to {doc}`beam-acceptance`.
