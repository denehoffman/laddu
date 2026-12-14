# How much of a peak's width comes from the detector?

The peak in a measured spectrum has an observed width of about 5 MeV.
How much can we learn about its intrinsic width if we know the detector
resolution only approximately?

Switch tabs to change the uncertainty on a separate measurement of the
resolution. The same 700 signal events enter every fit.

::::{tab-set}
:::{tab-item} Calibration ±0.2 MeV
![A precise calibration picks out a short section of the curved valley and gives a narrow profile.](figures/width-profile-0.2.png)

The intrinsic widths with $\Delta Q\leq1$ on this grid run from
2.52 to 3.21 MeV.
:::
:::{tab-item} Calibration ±0.5 MeV
![The allowed region stretches along the valley and refitting the detector width broadens the scan.](figures/width-profile-0.5.png)

The range expands to 2.01–3.51 MeV. Fixing the resolution gives
2.70–3.12 MeV.
:::
:::{tab-item} Calibration ±1.0 MeV
![The profile reaches zero intrinsic width below the horizontal reference line.](figures/width-profile-1.0.png)

Even zero intrinsic width now lies below the $\Delta Q=1$ line.
The fitted minimum remains near 2.90 MeV.
:::
::::

Run `uv run python/examples/width_profile.py` from the repository
root to create all three figures under `target/width-profile/`.
The following blocks reproduce the middle case.

## Recognize the ambiguity

Assume a Gaussian intrinsic distribution with standard deviation $s$
and independent Gaussian measurement errors with standard deviation
$r$. The measured variance is

$$
s_\mathrm{obs}^2=s^2+r^2.
$$

The pairs $(s,r)=(3,4)$ and $(4,3)$ MeV give identical spectra.
Every point on the same quarter-circle does too. Adding more signal
events can narrow the curved valley in the left panel, but the spectrum
alone cannot select a point along it. This variance formula is specific
to the Gaussian model used here.

```python
import laddu as ld
import matplotlib.pyplot as plt
import numpy as np
```

```{literalinclude} ../../python/examples/width_profile.py
:language: python
:start-at: rng =
:end-at: spectrum = ld.Likelihood
:dedent: 4
```

`offset` is the measured mass minus a known peak position, in MeV.
The uniform grid supplies the normalization integral for `NLL`.
A prefactor common to all events at a parameter point cancels in
this shape likelihood. That is why the model only needs the exponential.

## Add an independent calibration

Let the control measurement be $r=4.0\pm0.5$ MeV. A
`GaussianLikelihoodTerm` adds $[(r-4.0)/0.5]^2$ to the objective
$Q=-2\log\mathcal L$. Its parameter name must match `detector` in the
signal model.

```python
error = 0.50
```

```{literalinclude} ../../python/examples/width_profile.py
:language: python
:start-at: control = ld.Gaussian
:end-at: best.named_parameters)
:dedent: 4
```

The orange point in the center panel is the joint optimum. Compare it
with the dashed line, which follows the best detector resolution
for each candidate intrinsic width.

## Scan one parameter and refit the other

At each trial width, `joint.profile` holds `intrinsic` fixed and refits
the detector resolution. Supply `fit=best` to use the previous optimum
and its bounds. Omitting `fit` requests a fresh reference fit.
The resulting **profile** is

$$
\Delta Q_\mathrm{profile}(w)=\min_r Q(w,r)-Q(\hat s,\hat r).
$$

For comparison, the fixed scan uses $Q(w,\hat r)-Q(\hat s,\hat r)$.
The profile can only lie at or below that curve when each refit
finds the minimum.

```python
widths = np.linspace(0, 5.1, 171)
```

```{literalinclude} ../../python/examples/width_profile.py
:language: python
:start-at: scan = joint.profile
:end-at: fixed -= best.objective
:dedent: 4
```

The scan uses bounded L-BFGS-B and skips conditional covariance
calculations. Starting at the reference fit, it walks outwards on
each side, using the previous successful nuisance values as the next
starting point. The projected gradient tolerance here is in the units
of this objective and these coordinates. Check the scan again if you
change the number of events or the parameter scales.

`scan.grid` keeps your input order. For each index `i`, `scan.fits[i]`
contains the conditional fit of the remaining parameters when available.
A failed point has `scan.converged[i] == False`, an explanation in
`scan.failures[i]` and a missing value (`NaN`) in `delta_objective`.
A negative difference may mean the scan found a better solution.
With multiple local minima, compare several starting points at suspect
widths using `joint.fit(bounds={"intrinsic": (w, w)})`.

## Plot the scan and check it against a grid

```python
resolutions = np.linspace(1.0, 5.6, 145)
delta = np.array([
    [joint.value({"intrinsic": w, "detector": r}) - best.objective for w in widths]
    for r in resolutions
])
assert np.all(profile <= np.minimum(fixed, delta.min(axis=0)) + 1e-5)

fig, (contour, curves) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
contour.contour(widths, resolutions, delta, levels=[1, 4, 9])
contour.plot(widths, refitted, "--")
contour.set(xlabel="Intrinsic width (MeV)", ylabel="Detector resolution (MeV)")
curves.plot(widths, fixed, "--", label="Fixed")
curves.plot(widths, profile, label="Refitted")
curves.axhline(1, color="gray", ls=":")
curves.set(xlabel="Intrinsic width (MeV)", ylabel="Change in objective", ylim=(0, 6))
curves.legend()
plt.show()
```

The grid check can catch a poor refit when a sampled point scores better.
It cannot rule out a minimum between sampled points. For a certified
search over a finite region see {ref}`the bounded fit <certified-fit-study>`.

The quoted ranges use the first and last grid points below a chosen
objective threshold. They illustrate sensitivity to the calibration.
In particular, when the range reaches the physical boundary at zero,
establish interval coverage before reporting a confidence level.

**Try it.** Repeat from `error = 0.50` with `error = 1.0`. Inspect
`refitted[0]` to see how much detector smearing the fit needs if the
intrinsic width is exactly zero.
