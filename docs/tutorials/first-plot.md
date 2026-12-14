# Make your first mass spectrum

Suppose you have a mass and a timing measurement for every pair of tracks.
How many pairs belong to the peak? Use the timing information to estimate
the accidental background, then draw the spectrum before and after subtraction.

```{figure} figures/first-spectrum.png
:alt: A narrow peak near 0.498 GeV rises above a nearly flat background. After subtraction the points on either side fluctuate about zero.

The step plots use bin **edges**. The points with error bars use bin **centers**.
Both panels start from the same rows.
```

## Run it

From the root of a {doc}`development checkout <../installation>`, run

```sh
uv run python/examples/first_spectrum.py
```

Open `target/first-spectrum.png`. The script supplies the data, dependencies,
and plot styling. To work interactively, run the Python blocks below in order
with `laddu`, NumPy, and Matplotlib installed. The shorter plotting code
keeps Matplotlib's default styling.

For an interactive Python session from the same checkout, let `uv`
supply those dependencies.

```sh
uv run --with ./python/laddu --with numpy --with matplotlib python
```

In a notebook, run the Python blocks in separate cells. On a headless
machine, use `fig.savefig("plot.png")` in place of `plt.show()`.

## Put one event in each row

Here we simulate a narrow $K_S^0\to\pi^+\pi^-$ peak and accidental pairs.
True pairs arrive near zero time difference. Accidentals are uniform in
time and mass. The counts of both populations fluctuate independently.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/first_spectrum.py
:language: python
:start-at: rng =
:end-at: events = ld.Dataset
:dedent: 4
```

`masses[i]` in GeV and `times[i]` in ns describe the same event. Both
measurements are scalars, so `scalars` is the only argument we need.
You can supply your own `masses` and `times` arrays or read a file with the same column
names using `events = ld.read_parquet("pairs.parquet")`. Keep `peak`
for the reference line at the end. See {doc}`data-io` for other layouts.

## Select events and fill a histogram

`ld.scalar("mass")` describes a column by name. The same expression works
on any dataset that has that column. For a real time difference, `.norm()`
takes its absolute value.

```{literalinclude} ../../python/examples/first_spectrum.py
:language: python
:start-at: mass = ld.scalar
:end-at: observed = prompt.histogram
:dedent: 4
```

The prompt selection keeps $|\Delta t|<1$ ns. The sidebands keep
$3\leq|\Delta t|<7$ ns. Parentheses around the two comparisons let `&`
combine them into a single cut. We have 51 edges for 50 bins, each 2 MeV wide.

**Your first plot** only needs the bin contents and edges. `laddu` has
already filled the histogram, so use `stairs` to draw it directly.

```python
fig, ax = plt.subplots()
ax.stairs(observed.counts, edges)
ax.set(xlabel="Pair mass (GeV)", ylabel="Events per 2 MeV")
plt.show()
```

## Estimate the background

The two sidebands together span 8 ns. The prompt window spans 2 ns,
so give each sideband event weight $2/8$.
The common factor of two cancels when using half-widths.

```{literalinclude} ../../python/examples/first_spectrum.py
:language: python
:start-at: sideband = side.histogram
:end-at: after subtraction')
:dedent: 4
```

You should see 4,138 prompt events and 11,965 sideband events. The net
yield is $4138 - 11965/4 = 1146.75$. A weighted yield can be fractional.

Why `independent=True`? These disjoint windows come from independent
Poisson counts in this simulation. In a bin with counts $P$ and $B$, the
variance estimate is $P+B/16$. The minus sign disappears when squaring
the scale factor. For two selections that share events, follow
{ref}`the paired bootstrap example <paired-cuts>` instead.

## Draw both panels and save the figure

```python
fig, (raw, cleaned) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
raw.stairs(observed.counts, edges, label="Prompt")
raw.stairs(background.counts, edges, fill=True, alpha=0.4, label="Scaled sidebands")
raw.legend()
cleaned.axhline(0, color="gray")
cleaned.errorbar(centers, net.counts, yerr=net.reported_errors, fmt="o", ms=3)
cleaned.axvline(peak, ls="--", color="tab:orange")
for ax in (raw, cleaned):
    ax.set_xlabel("Pair mass (GeV)")
raw.set_ylabel("Events per 2 MeV")
cleaned.set_ylabel("Net events per 2 MeV")
fig.savefig("spectrum.png", dpi=180)
plt.show()
```

Small negative bins away from the peak are expected. Keep them visible
so you can judge whether the subtracted baseline is consistent with zero.

**Try it.** Change `outer` from 7 to 5 and rerun the selection and plotting
steps. The background scale doubles. The average background estimate should
stay similar, but fewer sideband events make it noisier.

Continue to {doc}`first-fit` for a fit with measurement errors, or
{doc}`dalitz-plot` to reconstruct masses from particle four-vectors.
