---
hide-toc: true
---

# `laddu`

<div class="hero">
  <img src="_static/logo.svg" alt="The laddu logo">
  <div>
    <p>Amplitude analysis made short and sweet.</p>
  </div>
</div>

Use `laddu` to describe a reaction, build an amplitude, generate events
and fit data. Start with a {doc}`mass spectrum <tutorials/first-plot>`, or
{ref}`change the phase of a partial wave <angular-maps>` and watch the
interference pattern rotate.

```{figure} tutorials/figures/angular-map-90.png
:alt: Two bright lobes on an angular map. A slice through the equator shows intensity versus azimuth.

The same two-wave model gives the map and the line through its equator.
Learn how to evaluate a model on a grid in {doc}`tutorials/expressions`.
```

::::{dropdown} Draw the equatorial curve in Python

At the equator, $\cos\theta=0$. Each row supplies one azimuth.
The coefficient `0.8j` sets a relative phase of $90^\circ$. Add
the amplitudes before taking their squared magnitude.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np

degrees = np.linspace(-180, 180, 361)
directions = ld.Dataset.from_arrays(scalars={"phi": np.deg2rad(degrees)})
phi = ld.scalar("phi")
s = ld.spherical_harmonic(0, 0, costheta=0.0, phi=phi)
d = ld.spherical_harmonic(2, 2, costheta=0.0, phi=phi)
model = ld.Model((s + 0.8j * d).norm_sqr())

fig, ax = plt.subplots()
ax.plot(degrees, model.evaluate(directions, real=True))
ax.set(xlabel="Azimuth (degrees)", ylabel="Intensity")
plt.show()
```

Replace `0.8j` with `0.8` and rerun from `model = ...`. The bright
regions move back to zero and $180^\circ$.
::::

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Learn the workflow
:link: tutorials/index
:link-type: doc
Choose a runnable example and follow the data from arrays to a finished plot.
:::

:::{grid-item-card} Build physical models
:link: tutorials/polarized-photoproduction
:link-type: doc
Combine topology, helicity amplitudes, line shapes, polarization, and coherent sums.
:::

:::{grid-item-card} Scale an analysis
:link: tutorials/execution
:link-type: doc
Choose precision, automatic differentiation, CPU/JIT/GPU execution, and MPI partitioning.
:::
::::

## Worked examples

{doc}`Isolate a resonance within a wave <tutorials/tag-projections>`
and calculate its interference with the same resonance in another wave.

{ref}`Check an analysis <analysis-checks>` with residual maps,
mass-slice fits, detector comparisons and profile likelihoods.

Try {ref}`five tests of a model or fit <model-tests>`, or
{ref}`learn MCMC <mcmc-studies>` by finding two phases that predict
the same angular distribution.

{ref}`Follow an amplitude through a bare pole <pole-scan>`,
{ref}`check a photon density matrix <polarization-bounds>`, or
{ref}`compare twenty local fits with a global bound <certified-fit-study>`.
Each {ref}`illustrated study <illustrated-studies>` includes a runnable Python example.

## Why `laddu`?

- **One symbolic model.** The same expression drives generation, likelihood evaluation, gradients, and projections.
- **Physics-native building blocks.** Four-vectors, reaction graphs, Wigner functions, relativistic line shapes, and coupled-channel amplitudes are first-class objects.
- **Expression-based architecture.** All mathematical models are built from expressions, so new users can write complex amplitudes in Python and let `laddu` handle mathematical optimizations, cached evaluations, and batched execution.
- **Reproducible performance choices.** Backends, precision, differentiation strategy, seeds, and partitioning are explicit.
- **Platform-independent execution.** Pipelines are automatically parallel and can be JIT compiled or even run directly on GPUs without writing a single kernel.
- **Distributed programming.** Code written in `laddu` is fully compatible with the MPI protocol for use on high-performance compute systems.

```{toctree}
:hidden:
:maxdepth: 2

installation
concepts
tutorials/index
reference/api
benchmarks/projection-performance
wgpu-testing
development/cas
development/releasing
```
