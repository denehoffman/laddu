# Fit individual events and plot the waves

Why are more particles going forward than backward? Two amplitudes can
each have symmetric intensities and still produce this asymmetry when
they interfere. Fit their relative strength using the angle of each
event. Choose your plot bins **after** the fit.

```{figure} figures/angular-fit.png
:alt: The coherent fit follows an asymmetric distribution. The separate S and P contributions are symmetric and the interference switches sign at zero.

The dashed orange curve keeps both fitted waves but drops their cross term.
The orange area on the right gives the missing contribution in each bin.
```

Run `uv run python/examples/angular_fit.py` from the repository root to
write `target/angular-fit.png`. The following blocks work in order.

## Make a detector and a data sample

Consider two distinguishable spinless daughters. Let $x=\cos\theta$
describe one daughter's direction relative to a chosen axis. The
simplest two-wave model has a constant $S$ wave and a $P$ wave
proportional to $x$. Take the relative coupling $r$ to be real.

$$
I(x;r) = |1+r x|^2 = 1+r^2x^2+2r x.
$$

The detector is more efficient near $x=0$ than at either end.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: import laddu
:end-before: def plot_waves
```

Generate a uniform candidate $x$ and keep it with probability
$\epsilon(x)I(x;r)/(1+r)^2$. For our positive input $r=0.65$,
$(1+r)^2$ is the maximum intensity. Only the accepted rows become data.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: rng =
:end-at: data = ld.Dataset
:dedent: 4
```

## Tell the fit about acceptance

A normalized likelihood needs the integral of the intensity over the
detector's acceptance. Here we know the efficiency exactly, so we can
represent that integral by equally spaced midpoints weighted by
$\epsilon(x)$. The common bin width cancels from the fit.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: bins = np.linspace
:end-at: mc = ld.Dataset
:dedent: 4
```

For real data, use a phase-space sample passed through detector simulation
and the same selection as the data. If the selection already accounts
for the efficiency, applying it a second time biases the fit.

## Tag the amplitudes and fit their sum

Create one `ld.Tag` per wave and attach it to the amplitude with
`.tagged(...)`. Keep the tags to select the same waves after fitting.
Fixing the reference amplitude to one sets the overall phase and scale.
Squaring the sum retains interference.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: cosine = ld.scalar
:end-at: fit.named_errors)
:dedent: 4
```

The sample contains 3,182 accepted events. The fitted ratio is about
$0.652\pm0.020$. The `NLL` term uses the individual rows throughout.
The histograms below only change what we display.

## Convert the fitted waves into event yields

A projection evaluates the chosen waves at the fitted parameters.
`generated_mc` specifies **where to evaluate them**. Use the same
efficiency-weighted rows as `accepted_mc` here because we want to overlay
what the detector sees. The returned weights already include each row's
weight.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: edges = np.linspace
:end-at: scale = len(data)
:dedent: 4
```

`s_tag | p_tag` keeps both amplitudes inside the same `norm_sqr()`.
Subtracting the two single-wave intensities leaves the interference.
An intersection (`s_tag & p_tag`) would give zero here because no term
carries both labels. See {doc}`tag-projections` for a case where labels overlap.

`NLL` estimates a shape. Multiply every component by the **same** scale
so that the full prediction sums to the observed count. Normalizing
the waves separately would erase their relative strengths. Interference
can even integrate to zero.

```{literalinclude} ../../python/examples/angular_fit.py
:language: python
:start-at: def bins_for
:end-at: cross = bins_for
:dedent: 4
```

## Overlay the result

```python
centers = observed.bin_centers
fig, (overlay, waves) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
overlay.errorbar(centers, observed.counts, yerr=observed.errors, fmt="o")
overlay.stairs(total, edges, label="Coherent fit")
overlay.stairs(s_counts + p_counts, edges, ls="--", label="Without interference")
waves.stairs(s_counts, edges, label="S")
waves.stairs(p_counts, edges, label="P")
waves.stairs(cross, edges, label="Interference", fill=True, alpha=0.5)
for ax in (overlay, waves):
    ax.set(xlabel=r"$\cos\theta$", ylabel="Events per bin")
    ax.legend()
plt.show()
```

Check the decomposition with
`np.testing.assert_allclose(total, s_counts + p_counts + cross)`.
The term $2rx$ changes sign at the origin. Since the efficiency is even,
the excess on the right cancels the deficit on the left in the integral.

**Try it.** Replace the 26 plot edges with 11. The points and steps move
but `fit.named_parameters` stays the same. To see how a complex phase
changes interference, continue to {ref}`the angular maps <angular-maps>`.
For a mass-dependent model with several minima, see
{ref}`the bounded fit <certified-fit-study>`. To check whether the
model also describes correlations between angles, try {doc}`residual-map`.

Two extensions use the same angular variable. {doc}`wave-stability`
adds D and F waves. {doc}`phase-ambiguity` lets the P coefficient
be complex and samples two equally good solutions.
