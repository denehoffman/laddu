# Sharing resonance parameters across channels

A coupled-channel fit is a simultaneous fit whose datasets describe different
reaction or decay channels. Pole parameters are shared, while kinematics,
acceptance, and production couplings remain channel-specific.

## Build channel-specific line shapes

Use identically named parameters in both models:

```python
pole_mass = ld.parameter(
    "pole_mass",
    initial=1.50,
    bounds=(1.30, 1.70),
    unit="GeV",
)
pole_width = ld.parameter(
    "pole_width",
    initial=0.15,
    bounds=(0.01, 0.50),
    unit="GeV",
)

daughter_a1 = channel_a.particle("a1")
daughter_a2 = channel_a.particle("a2")
daughter_b1 = channel_b.particle("b1")
daughter_b2 = channel_b.particle("b2")

line_a = ld.relativistic_breit_wigner(
    channel_a.s("X"),
    mass=pole_mass,
    width=pole_width,
    mass1=daughter_a1.mass,
    mass2=daughter_a2.mass,
    l=0,
)
line_b = ld.relativistic_breit_wigner(
    channel_b.s("X"),
    mass=pole_mass,
    width=pole_width,
    mass1=daughter_b1.mass,
    mass2=daughter_b2.mass,
    l=0,
)
```

Each channel has a single amplitude and its own normalized likelihood. A
constant phase drops out of the intensity. A nonzero constant magnitude
cancels between the intensity and its normalization. Fix both couplings so
the fit varies only the shared pole mass and width.

```python
coupling_a = ld.cparameter("channel_a", fixed=1.0 + 0.0j)
coupling_b = ld.cparameter("channel_b", fixed=1.0 + 0.0j)

model_a = ld.Model((coupling_a * line_a).norm_sqr())
model_b = ld.Model((coupling_b * line_b).norm_sqr())
```

## Compose and fit the channel likelihoods

```python
joint = ld.Likelihood(
    [
        ld.NLL(model_a, data=data_a, accepted_mc=accepted_mc_a, name="channel_a"),
        ld.NLL(model_b, data=data_b, accepted_mc=accepted_mc_b, name="channel_b"),
    ]
)

fit = joint.fit(
    initial={"pole_mass": 1.52, "pole_width": 0.12},
    terminators=[ld.ganesh.MaxSteps(1000)],
)
```

With known exposure, `ExtendedNLL` can constrain the magnitude of a coupling.
Normalize each accepted-MC sample to its represented exposure as described in
{doc}`likelihoods` and {doc}`simultaneous-fits`. Measuring a relative phase
requires interference with another amplitude in the same channel.

Diagnose the coupling by fitting channels separately and jointly, releasing
shared parameters one at a time, and injecting incompatible pole values in
pseudo-data. Parameter sharing is a physical constraint, not merely a software
convenience.

(pole-scan)=
## What happens at a bare pole?

The two likelihood terms above share parameter values. A stronger assumption lets
the second channel affect the first amplitude through rescattering.
In this toy $S$ wave, hold the bare mass fixed at
$1.010$ GeV and turn on the coupling to $K^+K^-$.

```{figure} figures/pole-scan.png
:alt: The coupled pion intensity develops a cusp at the kaon threshold and a lower peak. Its complex trajectory passes through a finite rectangle around the bare pole.

The diamond marks the kaon threshold and the circle marks the bare pole.
The arrows follow increasing mass. The shaded 8 MeV slice on the left
maps into the rectangle on the right.
```

The dashed curve gives the pion channel alone. Opening the kaon channel
changes the height, shape, and phase of the pion amplitude. Even below
threshold, the real part of the kaon loop contributes to the denominator.

For a single pole with production coefficient one and no backgrounds, set
$g=(g_\pi,g_K)^\mathsf{T}$ and $C=\operatorname{diag}(C_\pi,C_K)$.
The individual terms $K=gg^\mathsf{T}/(m_0^2-s)$ and
$P=g/(m_0^2-s)$ diverge at the bare pole. Solving $(I+KC)F=P$ in pole
space gives

$$
F_\pi(s)=\frac{g_\pi}
{m_0^2-s+g_\pi^2 C_\pi(s)+g_K^2 C_K(s)}.
$$

At $s=m_0^2$ the loop terms still give a nonzero denominator in this
example. Pass the matching `k_matrix` and `p_vector` expressions to
`f_vector` so the solver can use their shared factors. There is no need
to shift the scan points away from the pole.

Start a fresh session with these imports, then run the model definition
and plotting blocks in order.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
```

```{literalinclude} ../../python/examples/pole_scan.py
:language: python
:start-at: POLE =
:end-before: def equal_mass_loop
```

The script evaluates the same model with `g_K` set to zero and to 0.46.
The scan includes the threshold and the pole exactly. As a separate check,
ask for an enclosure of the **whole** mass slice, including points
between the plotted samples.

```python
model = pion_amplitude()
(re_lo, re_hi), (im_lo, im_hi) = model.evaluate_bounded(
    parameters={"g_K": G_K},
    event_bounds={"scalars": {"mass": WINDOW}},
)
```

At the pole, $F_\pi \simeq 1.102 + 1.693i$. The rectangle encloses
all values on $[1.006,1.014]$ GeV. Its corners need not be physically
attainable, since the two coordinates vary together.

For the figure, the dataset is a scan grid. Each row gives one
complex amplitude. Use its squared magnitude for the spectrum and
its real and imaginary parts for the trajectory. Keep the rows in mass order.

```python
masses = np.unique(np.r_[np.linspace(0.90, 1.14, 1201), THRESHOLD, POLE])
scan = ld.Dataset.from_arrays(scalars={"mass": masses})
fig, (spectrum, plane) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for coupling, label in [(0.0, "Pion only"), (G_K, "Both channels")]:
    z = model.evaluate(scan, parameters={"g_K": coupling})
    spectrum.plot(masses, np.abs(z)**2, label=label)
    plane.plot(z.real, z.imag)
spectrum.axvspan(*WINDOW, alpha=0.12)
spectrum.set(xlabel="Mass (GeV)", ylabel="Pion intensity")
spectrum.legend()
plane.add_patch(Rectangle((re_lo, im_lo), re_hi - re_lo, im_hi - im_lo, alpha=0.2))
plane.set(xlabel="Real part", ylabel="Imaginary part", aspect="equal")
plt.show()
```

```sh
uv run python/examples/pole_scan.py
```

Try halving the width of `WINDOW`. The rectangle should tighten around
the same point. The script also checks both complex curves against the
one-pole formula above, using an independent equal-mass loop calculation.

(production-tags)=
## Separate production terms with the same rescattering

Add a constant background to the pion entry of the production vector.
In `pion_amplitude`, the `SOURCE` tag on the whole P-vector covers both
the pole and this background. Only the pole coefficient carries
`POLE_TERM`. Use the same `scan` as above, including the bare pole.

```python
full = pion_amplitude(background=ld.vector([0.1, 0.0]))
pole = full.projection(SOURCE & POLE_TERM)
background = full.projection(SOURCE & ~POLE_TERM)
np.testing.assert_allclose(
    full.evaluate(scan),
    pole.evaluate(scan) + background.evaluate(scan),
)
```

Both projections use the same $I+KC$ in the solve. The **complex
amplitudes** add back to the original result. Squaring each separately
would drop their interference. `ld.f_vector` rejects a tagged K-matrix,
since removing it would change the rescattering. Tag the result of
`ld.f_vector` to select the entire amplitude in a larger model.
See {doc}`tag-projections` for more on nested tags.
