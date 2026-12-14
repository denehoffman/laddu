# Follow a wave through a resonance

A mass peak tells you where a wave gets large. Can you also see its
phase turn? Fit a complex amplitude independently in each mass slice,
then draw the same results three ways.

```{figure} figures/phase-motion.png
:alt: Nineteen mass bins form a peak in squared magnitude, a rising phase, and a counterclockwise arc in the complex plane.

Follow the colors from violet at low mass to yellow at high mass. The
dashed curve is the input to the simulation. Each colored point comes
from its own fit. The thin segments connect neighboring bins in mass order.
```

Run `uv run python/examples/phase_motion.py` from the repository root
to write `target/phase-motion.png`. The Python blocks below form a
complete example. If this is your first amplitude fit, start with
{doc}`angular-fit`.

## Give the phase a reference

Take a toy decay in a narrow polar-angle slice. Keep the pair mass $m$
and azimuth $\phi$ of each event. Two waves with azimuthal projections
differing by one can interfere through

$$
I(m,\phi) = |1+c(m)e^{i\phi}|^2
= 1 + |c|^2 + 2\operatorname{Re}c\cos\phi
- 2\operatorname{Im}c\sin\phi.
$$

We fix the first amplitude to one. The cosine and sine modulations then
carry the real and imaginary parts of the second amplitude relative to
the first. The sign in front of the sine follows from the choice of
$e^{+i\phi}$.

For the simulation only, give $c(m)$ a constant-width Breit–Wigner
shape. Its magnitude peaks at `strength`, so $(1+\text{strength})^2$
is a safe upper bound for rejection sampling.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/phase_motion.py
:language: python
:start-at: rng =
:end-at: data = ld.Dataset
:dedent: 4
```

## Fit the data without assuming a line shape

The fit model only reads `phi`. Mass determines which rows belong to
each fit. A uniform angular grid suffices for normalization because this
toy detector accepts every direction equally in every slice.

```{literalinclude} ../../python/examples/phase_motion.py
:language: python
:start-at: angles = np.linspace
:end-at: slices = data.bin_by
:dedent: 4
```

**Why restrict the coupling?** After normalization the shape depends on
$c/(1+|c|^2)$. Replacing a nonzero $c$ by $1/c^*$ gives exactly the
same shape. We know the reference wave dominates in this exercise.
Bounding each Cartesian component by 0.70 keeps $|c|<1$ and contains
the generated curve. An analysis without this knowledge should examine
both solutions.

```{literalinclude} ../../python/examples/phase_motion.py
:language: python
:start-at: estimates, covariances =
:end-at: centers = ld.Axis
:dedent: 4
```

`bin_by` keeps the individual events. Each `fit()` sees the azimuths
of all events in its interval. We check convergence and covariance
availability, then put both the estimate and its covariance into
**real, imaginary** order using the fitted parameter names.

The largest fitted magnitude occurs at a bin center of 0.895 GeV,
with $c\simeq 0.028 + 0.565i$. The phase there is about $87^\circ$.

## Plot the mass dependence

Use `np.angle` to recover the phase. For $c=a+ib$ the gradients of
$|c|^2$ and $\arg c$ are $(2a,2b)$ and $(-b,a)/|c|^2$.
Propagate each bin's covariance as in {doc}`first-fit`. The phase
becomes undefined at zero magnitude. Near zero, inspect the Cartesian
errors before quoting a phase.

```{literalinclude} ../../python/examples/phase_motion.py
:language: python
:start-at: def uncertainties
:end-before: def draw
```

```python
power_error, phase_error = uncertainties(z, cov)
fig, (power, phase) = plt.subplots(2, 1, sharex=True, layout="constrained")
power.errorbar(centers, np.abs(z)**2, yerr=power_error, fmt="o")
phase.errorbar(centers, np.angle(z, deg=True), yerr=phase_error, fmt="o")
power.set_ylabel("Squared magnitude")
phase.set(xlabel="Mass (GeV)", ylabel="Phase (degrees)")
plt.show()
```

## Draw the Argand diagram

The horizontal coordinate is $\operatorname{Re}c$, the vertical one
$\operatorname{Im}c$. To see how the errors correlate, transform a unit
circle with the Cholesky factor $L$ of each covariance $C=LL^\mathsf{T}$.
The resulting ellipse has radius one in covariance units. It approximates
a $\Delta(-2\log\mathcal L)=1$ contour near the optimum.

```python
fig, ax = plt.subplots()
angle = np.linspace(0, 2*np.pi, 101)
circle = np.array([np.cos(angle), np.sin(angle)])
for point, matrix in zip(z, cov, strict=True):
    dx, dy = np.linalg.cholesky(matrix) @ circle
    ax.plot(point.real + dx, point.imag + dy, color="gray", lw=0.8)
ax.plot(z.real, z.imag, color="lightgray")
dots = ax.scatter(z.real, z.imag, c=centers, cmap="plasma", zorder=3)
fig.colorbar(dots, ax=ax, label="Pair mass (GeV)")
ax.set(xlabel="Real part", ylabel="Imaginary part", aspect="equal")
plt.show()
```

**Try it.** In the notebook blocks above, replace `ld.cis(ld.scalar('phi'))`
in the fit with `ld.cis(-ld.scalar('phi'))` and fit the same data again. The fitted
coefficients should conjugate. The squared magnitudes stay the same
while the arc reflects across the real axis. This is a useful check
when comparing angular conventions.

The phase motion here is consistent with the injected resonance. An arc
alone cannot establish a pole. To see the influence of another channel
on a complex trajectory, continue to {ref}`the coupled-channel scan <pole-scan>`.
