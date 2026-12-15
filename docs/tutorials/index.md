# Tutorials

Start with a picture you want to make. The first three lessons build
from a histogram to an unbinned amplitude fit. Each lesson supplies its
own data and shows which arrays to pass to Matplotlib.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 1. Make a mass spectrum
:img-top: figures/first-spectrum.png
:img-alt: Mass spectra before and after sideband subtraction.
:link: first-plot
:link-type: doc

Select events, subtract a background and draw error bars.
:::

:::{grid-item-card} 2. Fit a decay curve
:img-top: figures/decay-fit.png
:img-alt: Exponential fit with an uncertainty band and pull plot.
:link: first-fit
:link-type: doc

Start from measurements with known errors and propagate fit uncertainties to a curve.
:::

:::{grid-item-card} 3. Separate interfering waves
:img-top: figures/angular-fit.png
:img-alt: Angular data with fitted waves and their signed interference.
:link: angular-fit
:link-type: doc

Fit individual events, account for detector acceptance and overlay the fitted components.
:::

:::{grid-item-card} Explore a three-body decay
:img-top: figures/dalitz-plot.png
:img-alt: A Dalitz plot with two resonance bands beside a phase-space sample.
:link: dalitz-plot
:link-type: doc

Generate four-vectors and turn the same events into two different Dalitz plots.
:::
::::

(analysis-checks)=
## Check an analysis

A good fit can hide a missing correlation, a detector effect or a
parameter the data cannot determine. Each study changes one assumption
and shows how to spot the difference.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} What did the projections miss?
:img-top: figures/residual-map.png
:img-alt: A two-dimensional residual map shows structure invisible in two one-dimensional distributions.
:link: residual-map
:link-type: doc

Test a model on fresh events and find a missing angular correlation.
:::

:::{grid-item-card} Does the phase turn?
:img-top: figures/phase-motion.png
:img-alt: Colored mass bins trace an arc in the complex plane.
:link: phase-motion
:link-type: doc

Fit a complex wave in 19 mass bins and draw its error ellipses.
:::

:::{grid-item-card} Do the two runs agree?
:img-top: figures/beam-acceptance.png
:img-alt: Two polar distributions share the same detector gaps and a fitted asymmetry.
:link: beam-acceptance
:link-type: doc

Compare separate and simultaneous fits with and without detector acceptance.
:::

:::{grid-item-card} Is the peak resolved?
:img-top: figures/width-profile-0.5.png
:img-alt: Calibration constrains the curved valley of equally good width combinations.
:link: width-profile
:link-type: doc

Vary the calibration precision and profile a nuisance parameter.
:::
::::

(model-tests)=
## Test an assumption

Explore five ways to check a model, a generator or a fit. Choose a
plot and follow its link for a worked example.

::::{tab-set}
:::{tab-item} Identical particles
{doc}`Exchange two positive pions <identical-pions>` and isolate their
interference in each cell of a Dalitz plot.

![The two possible pairings produce crossing resonance bands and a signed interference map.](figures/identical-pions.png)
:::
:::{tab-item} Spin axes
{doc}`Rotate a spin basis <frame-rotation>` and check each complex
amplitude against the original.

![Spin fractions change as the basis rotates while the angular intensity stays fixed.](figures/frame-rotation.png)
:::
:::{tab-item} Proposals
{doc}`Compare three transfer proposals <proposal-efficiency>` for
weighted integration and certified rejection sampling.

![Weights vary less for the mixture but a uniform proposal gives the highest measured acceptance.](figures/proposal-efficiency.png)
:::
:::{tab-item} Wave sets
{doc}`Add and remove partial waves <wave-stability>` to see how a blind
region changes the fitted intensities and correlations.

![Fits to the same angular sample give different P intensities and coefficient ellipses.](figures/wave-stability.png)
:::
:::{tab-item} Coverage
{doc}`Repeat an experiment 600 times <fit-coverage>` and measure the
cost of treating duplicate event rows as independent.

![Pulls and observed interval coverage from unique and duplicated rows.](figures/fit-coverage.png)
:::
::::

(mcmc-studies)=
## Learn MCMC by checking the predictions

Start with a posterior you can calculate by hand. Then investigate
an ambiguity and make a prediction for unseen data. Each example
builds its own likelihood and uses `Likelihood.sample`.

::::{tab-set}
:::{tab-item} HMC · Diagnose a chain
{doc}`Compare two trajectory lengths <hmc-diagnostics>` and draw exact
posterior contours over the sampled points.

![High acceptance accompanies very different autocorrelation curves for two HMC chains.](figures/hmc-diagnostics.png)
:::
:::{tab-item} AIES · Find a second mode
{doc}`Sample both signs of a complex phase <phase-ambiguity>` and find
an observable that can distinguish them.

![Two posterior modes predict the same observed angular shape and very different shapes for a second measurement.](figures/phase-ambiguity.png)
:::
:::{tab-item} ESS · Predict new data
{doc}`Extrapolate a decay curve <posterior-prediction>` with separate
uncertainty bands for the mean signal and a new reading.

![A joint lifetime and baseline posterior leads to two forecast bands and a comparison with held-out measurements.](figures/posterior-prediction.png)
:::
::::

## Run the examples

From the root of a {doc}`development checkout <../installation>`, try

```sh
uv run python/examples/first_spectrum.py
```

The scripts declare their Python dependencies inline. The first run
builds the local `laddu` extension and requires a Rust toolchain.
Open `target/first-spectrum.png` to see the result. Each lesson gives its
own command.

The scripts save light plots by default. On this site, use the theme button
in the toolbar to switch between light, dark, and automatic mode. Run
`just tutorial-plots` to generate both versions of every figure from the
same fits and samples.

(plotting-guide)=
## Which values do I plot?

| Goal | What `laddu` returns | Matplotlib call |
| --- | --- | --- |
| {doc}`Histogram <first-plot>` | `events.histogram(...)` gives `h` | `ax.stairs(h.counts, edges)` |
| {doc}`Points with errors <histograms>` | `err = h.reported_errors` when available | `ax.errorbar(h.bin_centers, h.counts, yerr=err)` |
| {doc}`Curve <first-fit>` | `model.evaluate(...)` gives `y` on a grid | `ax.plot(x, y)` |
| {doc}`Mean uncertainty <first-fit>` | `y, s = model.evaluate_with_uncertainty(points, fit=fit)` | `ax.fill_between(x, y-s, y+s)` |
| {doc}`Profile <width-profile>` | `scan = likelihood.profile(name, grid, fit=fit)` | `ax.plot(scan.grid, scan.delta_objective)` |
| {doc}`Two-dimensional histogram <dalitz-plot>` | `events.joint_histogram(...)` gives `h` | `ax.pcolormesh(xe, ye, h.values.T)` |
| {ref}`Complex trajectory <pole-scan>` | `model.evaluate(scan)` gives complex `z` | `ax.plot(z.real, z.imag)` |
| {doc}`Trace <hmc-diagnostics>` | `slopes = result.trace("slope")` for HMC | `ax.plot(slopes[0])` |
| {doc}`Predictive band <posterior-prediction>` | `y = model.evaluate(points, parameters=ensemble, real=True)`, then take quantiles along axis 0 | `ax.fill_between(t, lo, hi)` |

Use `events.evaluate(expr, real=True)` when you need a number for every
event. Use `events.histogram` when you only need the bins. It includes
event weights automatically. See {doc}`histograms` before combining
uncertainties from overlapping samples.

(illustrated-studies)=
## Start with a physics question

| Question | What to look for |
| --- | --- |
| {ref}`How does a relative phase move a peak? <angular-maps>` | Switch between three angular maps of the same pair of waves. |
| {ref}`Is the amplitude finite at a bare K-matrix pole? <pole-scan>` | Follow the complex amplitude through a threshold and enclose a whole mass window. |
| {ref}`Which photon polarizations are physical? <polarization-bounds>` | Check a density matrix over a range of beam settings and bound the interference pattern. |
| {ref}`Did my fit miss a better minimum? <certified-fit-study>` | {ref}`Generate an interfering spectrum <certified-spectrum>`, compare local fits, and bound the best possible improvement. |
| {ref}`How uncertain is the effect of a tighter cut? <paired-cuts>` | Follow the same events through two selections in each bootstrap replica. |

## Explore the full analysis workflow

1. {doc}`data-io` — read, construct, transform, bin, and write event data.
2. {doc}`quantum-numbers` — describe particles, reaction channels, frames, and angular momentum.
3. {doc}`quantum-rules` — validate decays and enumerate allowed partial waves.
4. {doc}`generating-mc` — generate model-independent phase-space Monte Carlo.
5. {doc}`expressions` — build symbolic kinematics, amplitudes, and models. Use {doc}`tag-projections` to isolate a resonance within a wave.
6. {doc}`polarized-photoproduction` — assemble a more involved helicity model.
7. {doc}`modeled-mc` — weight or unweight phase space with a model.
8. {doc}`fitting` — fit a model to unbinned event data and inspect the result.
9. {doc}`binned-fits` — fit independent model parameters across bins of event data.
10. {doc}`likelihoods` — choose normalized, extended, and regularized objectives.
11. {doc}`simultaneous-fits` — share parameters across several datasets.
12. {doc}`coupled-channel` — share resonance parameters across reaction channels.
13. {doc}`execution` — choose local, compiled, GPU, and MPI execution only when needed.
14. {doc}`histograms` — accumulate and merge signed weighted histograms.
15. {doc}`cross-sections` — turn fitted intensities and efficiencies into cross sections.
16. {doc}`bootstrap-groups` — keep repeated observations paired across bootstrap fits.

```{toctree}
:hidden:
:maxdepth: 1

first-plot
first-fit
angular-fit
dalitz-plot
residual-map
phase-motion
beam-acceptance
width-profile
identical-pions
frame-rotation
proposal-efficiency
wave-stability
fit-coverage
hmc-diagnostics
phase-ambiguity
posterior-prediction
data-io
quantum-numbers
quantum-rules
generating-mc
expressions
tag-projections
polarized-photoproduction
modeled-mc
fitting
binned-fits
likelihoods
simultaneous-fits
coupled-channel
execution
histograms
cross-sections
bootstrap-groups
```
