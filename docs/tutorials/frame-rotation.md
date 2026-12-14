# Rotate a spin basis without changing the decay

A spin component can change dramatically when you choose a new
quantization axis. The predicted intensity for a particular physical
event must stay the same. Use this check when comparing two helicity
conventions.

```{figure} figures/frame-rotation.png
:alt: Three spin component fractions vary with the rotation angle. On a polar plot the original and consistently rotated intensities overlap, while the angles-only prediction points in another direction.

The dots mark a $55^\circ$ rotation. On the right, radius is intensity
and the polar angle follows the original physical direction in the
$xz$ plane. The solid and dashed curves overlap.
```

Run `uv run python/examples/frame_rotation.py` from the repository root to
write `target/frame-rotation.png`.

## Choose a convention

Take a spin-one state decaying to two spinless particles. Order the
components of the complex production vector $h$ by $m=-1,0,+1$.
In the parent rest frame write

$$
F(\hat n)=h^\mathsf{T} f(\hat n), \qquad
f_m(\hat n)=D^{1*}_{m0}(\phi,\theta,0).
$$

`ld.WignerD(1, m, n).d(beta=...)` builds one element of the
small rotation matrix. `.D(...)` includes the azimuthal phase.
The conjugation is already in `decay`. Use `@` for the bilinear
sum here, since `vdot` would also conjugate `h`.

```{literalinclude} ../../python/examples/frame_rotation.py
:language: python
:start-at: import laddu
:end-before: def clean
```

## Rotate the axes about the original y axis

This is a passive rotation in a single rest frame. The daughter
direction expressed in the new coordinates is

$$
x'=x\cos\beta-z\sin\beta,\qquad
y'=y,\qquad z'=x\sin\beta+z\cos\beta.
$$

With the convention above, $h'=d^1(\beta)^\dagger h$ and
$f(\hat n')=d^1(\beta)^\mathsf{T} f(\hat n)$. The small $d$ matrix is
real and orthogonal, so $h'^\mathsf{T} f(\hat n')=F(\hat n)$.

```{literalinclude} ../../python/examples/frame_rotation.py
:language: python
:start-at: h = ld.vector
:end-at: check_rotation(original, consistent)
:dedent: 4
```

The check compares **complex amplitudes** for 1,000 random directions
and tilts. This can catch a phase error that an intensity comparison
would miss. The seeded run agrees to about $2\times10^{-15}$.

## Plot the component fractions and a slice through the decay

Use a grid of rotation angles for the fractions. For the polar
plot, fix the rotation and trace $\hat n=(\sin\psi,0,\cos\psi)$
through a full circle. Both datasets supply angles in radians.

```{literalinclude} ../../python/examples/frame_rotation.py
:language: python
:start-at: angles = np.deg2rad
:end-at: np.testing.assert_allclose(curves['Original']
:dedent: 4
```

```python
fig = plt.figure(figsize=(10, 4), layout="constrained")
left = fig.add_subplot(121)
for label, values in fractions.items():
    left.plot(np.rad2deg(angles), values, label=f"m = {label}")
left.set(xlabel="Rotation (degrees)", ylabel="Component fraction")
left.legend()
right = fig.add_subplot(122, projection="polar")
right.set_theta_zero_location("N")
right.set_theta_direction(-1)
for (label, values), style in zip(curves.items(), ["-", "--", ":"], strict=True):
    right.plot(psi, values, style, label=label)
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
plt.show()
```

**Try it.** Replace the production vector with `ld.vector([0, 1, 0])`.
For this purely longitudinal state the $m=0$ fraction is
$\cos^2\beta$ and the other two are each $\sin^2\beta/2$.

For axes constructed from measured momenta, see
{doc}`polarized-photoproduction`. If the two axis systems depend
on the event, the rotation must follow that dependence too. This
example assumes the same parent rest frame throughout.
