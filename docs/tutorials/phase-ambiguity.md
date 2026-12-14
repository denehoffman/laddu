# Find two phases that predict the same data

Two analyses return opposite signs for the imaginary part of a
coupling. Which sign do the data prefer? Sample from both sides,
then design a measurement that could distinguish them.

```{figure} figures/phase-ambiguity.png
:alt: Two clusters in the complex plane give overlapping angular distributions. A second hypothetical measurement makes their slopes point in opposite directions.

Each color follows one ensemble through all three panels. The
middle panel contains the observations. The last panel is a
prediction for a different interference measurement.
```

Run `uv run python/examples/phase_ambiguity.py` from the repository root to
write `target/phase-ambiguity.png`.

## Identify the symmetry before sampling

For $x=\cos\theta$, an S wave and a P wave with complex coefficient
$c$ give

$$
I(x)=|1+cx|^2=1+2\,\operatorname{Re}(c)x+|c|^2x^2.
$$

Replacing $c$ by $c^*$ leaves every event intensity unchanged.
The integral is $2(1+|c|^2/3)$ for either sign. Independent
zero-centered Gaussian priors on the two components preserve this
symmetry, so even an arbitrarily large sample cannot pick a sign.

```{literalinclude} ../../python/examples/phase_ambiguity.py
:language: python
:start-at: import laddu
:end-before: def draw
```

```{literalinclude} ../../python/examples/phase_ambiguity.py
:language: python
:start-at: rng = np.random
:end-before: chains = []
:dedent: 4
```

For this input the maximum intensity occurs at $x=1$, which sets
the scale of the rejection test. The two equally weighted nodes
at $\pm1/\sqrt{3}$ reproduce the uniform averages of $1,x,x^2$
exactly. We can therefore supply them as `accepted_mc` for this
quadratic intensity with uniform acceptance.

## Start a separate ensemble in each mode

`ld.cparameter("wave")` supplies coordinates `wave real` and
`wave imag`. Ask the likelihood to scatter 16 starting walkers near
each candidate solution. Pass those positions to the affine-invariant
ensemble sampler (AIES) and keep the two runs separate.

```{literalinclude} ../../python/examples/phase_ambiguity.py
:language: python
:start-at: chains = []
:end-at: chains.append(chain)
:dedent: 4
```

Each complex array now has shape `(16, 500)`, with one row per
walker. Check which side of the real axis each ensemble visited.

```python
for chain in chains:
    print(chain.mean(), (chain.imag > 0).mean())
    plt.scatter(chain.real, chain.imag, s=3, alpha=0.12)
plt.xlabel("Real part")
plt.ylabel("Imaginary part")
plt.show()
```

The two means are about $0.41+1.46i$ and $0.41-1.46i$.
Neither run crosses the axis in this example. The two half-planes
have equal posterior probability by symmetry. Walker counts in
separately initialized runs cannot determine their relative weights.

## Test whether the runs agree about the sign

Walkers in an ensemble propose moves using one another. Use the two
independently initialized ensembles as the independent runs. Summarize
each sweep by the fraction of its 16 walkers in the upper half-plane.

```{literalinclude} ../../python/examples/phase_ambiguity.py
:language: python
:start-at: signs = np.stack
:end-at: diagnostic.r_hat)
:dedent: 4
```

`signs` has shape `(2, 500)`. One row is always one and the other
always zero. The between-run variation persists even though the
within-run variation vanishes. An infinite $\widehat R$ for this
statistic flags the problem. Effective sample size and the Monte
Carlo error of the mean are unavailable here.

## Design a measurement sensitive to the sign

Suppose a second channel introduces a **known relative phase**
of $\pi/2$ between the waves, with the same coupling. Then
$|1+icx|^2=1-2\,\operatorname{Im}(c)x+|c|^2x^2$. The term odd in
$x$ now measures the missing sign. An overall phase change of the
original amplitude would leave the intensity unchanged.

Normalize each draw before computing its mean curve and pointwise
90% interval. Keep the predictions from the two modes separate.
Averaging the coupling itself would erase its imaginary part.

```python
grid = np.linspace(-1, 1, 201)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for ax, phase, title in zip(axes, [1, 1j], ["Measured", "Proposed"], strict=True):
    for chain, style in zip(chains, ["-", "--"], strict=True):
        curves = prediction(chain, grid, phase)
        lo, hi = np.quantile(curves, [0.05, 0.95], axis=0)
        line, = ax.plot(grid, curves.mean(axis=0), style)
        ax.fill_between(grid, lo, hi, color=line.get_color(), alpha=0.15)
    ax.set(title=title, xlabel="cos θ", ylabel="Probability density")
plt.show()
```

**Try it.** Replace `1j` with `-1`. Predict which curves will
overlap before you draw them. For the distinction between uncertainty
on a curve and on a new observation, see {doc}`posterior-prediction`.
