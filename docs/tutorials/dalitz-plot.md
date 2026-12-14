# Draw a Dalitz plot from four-vectors

In $D^0\to K^-\pi^+\pi^0$, a resonance in the $K^-\pi^+$ pair and
one in the $\pi^+\pi^0$ pair can contribute to the same event. Plot the
two squared pair masses against one another to see both structures at once.

```{figure} figures/dalitz-plot.png
:alt: Phase space fills a curved triangular region. Weighting the same events by two interfering P waves creates a vertical K-star band and a horizontal rho band.

Both panels use the same generated events, bin edges and color scale.
White bins are empty. The right panel adds an intensity weight to each event.
```

Run `uv run python/examples/dalitz_plot.py` from the repository root to
make `target/dalitz-plot.png`. The following blocks build the plot in order.

## Generate the three four-vectors

Generate a $D^0$ at rest. First decay it to a pair and a spectator
$\pi^0$, then decay the pair to $K^-\pi^+$. The intermediate mass can
range from the two-daughter threshold to the parent mass minus the
spectator mass. This choice of generation order still lets us model
resonances in **any** pair.

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: import laddu
:end-before: def main
```

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: d, k, pi, pi0 =
:end-at: .weighted(480_000
:dedent: 4
```

`weighted` supplies a correction for the sampling distribution.
The histogram calls below apply that weight automatically. For a fast
first pass, try 50,000 events. With measured events, start instead with
`events = ld.read_parquet("decays.parquet")` and match the four-vector
names below to `events.p4_names()`.

## Choose two axes

The squared invariant mass of a pair is $(p_a+p_b)^2$. With the
$(+---)$ metric, `.m2()` computes $E^2-|\mathbf{p}|^2$.

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: kaon = ld.Vec4
:end-at: u = (kaon + neutral)
:dedent: 4
```

Why only two axes? For on-shell particles, four-momentum conservation gives

$$
s+t+u=m_D^2+m_K^2+m_{\pi^+}^2+m_{\pi^0}^2.
$$

Check `events.evaluate(s + t + u, real=True)[:5]`. The first five
rows should each give about $3.75904$ GeV$^2$. The script checks every
row. Detector resolution can broaden this sum for real data.

## Add a toy amplitude

For each pair, boost a daughter and the spectator into the pair rest frame.
Their three-momentum dot product supplies a $P$-wave angular factor
$|\mathbf p_a||\mathbf p_c|\cos\theta$. Multiply it by a constant-width
Breit–Wigner. The order of the daughters fixes the sign of this angular factor.

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: def p_wave
:end-at: intensity =
:dedent: 4
```

The imaginary coupling sets a relative phase of $90^\circ$.
These illustrative line shapes and coefficients make both bands visible.
For a physical fit you would choose and validate the line shapes,
barrier factors, phases and detector response for the channel.

## Fill a two-dimensional histogram

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: s_edges =
:end-at: decay = events.joint_histogram
:dedent: 4
```

`phase_space` uses only the generator weights. `weight=intensity`
multiplies those weights by the model for `decay`. For an observed
Dalitz plot, use the first call on the measured dataset and label it
as data.

## Turn the bins into a color map

`laddu` indexes `values[x_bin, y_bin]` in the order you passed the axes.
Matplotlib expects rows along the vertical axis. Transpose with `.T`
so the $K^-\pi^+$ resonance runs vertically. Here `(128, 96)` becomes
`(96, 128)`.

```{literalinclude} ../../python/examples/dalitz_plot.py
:language: python
:start-at: def per_ten_thousand
:end-at: bar.outline.set_visible
:dedent: 4
```

```python
plt.show()
```

Each panel is normalized to 10,000 decays. `PowerNorm` takes a square
root for the color scale so you can see faint regions alongside the
bright bands. The color bar still reports linear counts.

**Try it.** Change `2.4j` to `-2.4j` and refill the weighted histogram.
The individual resonance intensities stay fixed. Look near the crossing
of the bands for a change in the interference.

If two daughters are identical, the two pairings can belong to
the same amplitude. See {doc}`identical-pions` for an example with
both constructive and destructive interference.

For more on proposal weights see {doc}`generating-mc`. For bin edges,
event weights, and out-of-range diagnostics see {doc}`histograms`.
