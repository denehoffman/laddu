# Building a polarized photoproduction model

This chapter applies the expression tools to a sequential helicity amplitude
for $\gamma p\to Xp$, followed by $X\to ab$. The purpose is the construction
pattern: an analysis must still document and validate its own phase, frame, and
polarization conventions.

To check your choice of axes, {doc}`rotate a spin-one state <frame-rotation>`
and compare complex amplitudes for the same decay directions.

## Sequential helicity amplitude

For photon, target, recoil, and resonance helicities
$\lambda_\gamma,\lambda_t,\lambda_r,\lambda_X$, a typical term is

$$
\mathcal A_{\lambda_\gamma\lambda_t\lambda_r}
=\mathcal R(s)\sum_{\lambda_X}
C_\mathrm{prod}
D^{J_P*}_{\lambda_\gamma-\lambda_t,\lambda_X-\lambda_r}
(\phi_P,\theta_P,0)
C_\mathrm{dec}
D^{J_X*}_{\lambda_X,\lambda_a-\lambda_b}
(\phi_H,\theta_H,0).
$$

Build the production and decay angles from named vertices:

```python
production = generation_channel.vertex("production")
decay = generation_channel.vertex("decay")

beam_axis = production.vec3("gamma")
helicity_axis = production.vec3("X")
production_normal = beam_axis.cross(helicity_axis)

theta_p = production.theta("X", z_axis=beam_axis)
phi_p = production.phi("X", z_axis=beam_axis, y_hint=ld.Vec3.y_axis())
theta_h = decay.theta("ks1", z_axis=helicity_axis)
phi_h = decay.phi("ks1", z_axis=helicity_axis, y_hint=production_normal)
```

For one helicity combination, typed quantum numbers enter Wigner functions and
Clebsch–Gordan coefficients directly:

```python
d_production = ld.WignerD(J_production, m_initial, m_final).D(
    alpha=phi_p, beta=theta_p
).conj()
d_decay = ld.WignerD(J_x, lambda_x, lambda_decay).D(
    alpha=phi_h, beta=theta_h
).conj()

helicity_term = line_shape * cg_production * d_production * cg_decay * d_decay
```

The discrete values `J_production`, `m_initial`, and the Clebsch–Gordan factors
come from the wave hypothesis developed in {doc}`quantum-numbers` and
{doc}`quantum-rules`. Sum amplitudes coherently over indistinguishable states
and intensities incoherently over unobserved orthogonal states.

## Linear beam polarization

In the photon-helicity basis,

$$
\rho^\gamma=\frac12
\begin{pmatrix}
1 & -P_\gamma e^{-2i\Phi}\\
-P_\gamma e^{2i\Phi} & 1
\end{pmatrix}.
$$

If $\mathcal A_+$ and $\mathcal A_-$ are the two photon-helicity amplitudes,
the intensity is $\boldsymbol{\mathcal A}^\dagger\rho^\gamma
\boldsymbol{\mathcal A}$:

```python
polarization = ld.scalar("beam_polarization")
polarization_angle = ld.scalar("polarization_angle")

rho_gamma = 0.5 * ld.matrix(
    [
        [1.0, -polarization * ld.cis(-2.0 * polarization_angle)],
        [-polarization * ld.cis(2.0 * polarization_angle), 1.0],
    ]
)
rho_gamma = rho_gamma.verify(ld.MatrixChecks(psd=True, trace=1))
helicity_amplitudes = ld.vector([amplitude_plus, amplitude_minus])
intensity = rho_gamma.quadratic_form(helicity_amplitudes)
model = ld.Model(intensity)
```

This contraction preserves interference between photon helicities. Adding
their intensities would discard the off-diagonal polarization information.

During certified generation, laddu verifies these properties on each
proposal box and uses them in the intensity enclosure. In this example
$0\le P_\gamma\le1$ is enough for PSD over the entire azimuth range.
Verify the final scaled matrix because its trace is one.

(circular-density)=
## Linear and circular beam polarization

Use the same check when the beam has circular polarization. In the helicity
order $(+,-)$, a positive circular polarization $P_C$ favors positive
helicity.

$$
\rho^\gamma=\frac12
\begin{pmatrix}
1+P_C & -P_L e^{-2i\Phi}\\
-P_L e^{2i\Phi} & 1-P_C
\end{pmatrix}.
$$

```python
import laddu as ld

polarization = ld.scalar("beam_polarization")
polarization_angle = ld.scalar("polarization_angle")
circular = ld.scalar("beam_circular_polarization")
rho_gamma = (0.5 * ld.matrix(
    [
        [1.0 + circular, -polarization * ld.cis(-2.0 * polarization_angle)],
        [-polarization * ld.cis(2.0 * polarization_angle), 1.0 - circular],
    ]
)).verify(ld.MatrixChecks(psd=True, trace=1))
```

Use `ld.Model(rho_gamma.quadratic_form(helicity_amplitudes))` with the
same helicity vector as in the linear case.

The eigenvalues are $(1\pm\sqrt{P_L^2+P_C^2})/2$. The joint support must
satisfy $P_L^2+P_C^2\le1$. For example, independent sources with
$P_L\in[0.25,0.75]$, $P_C\in[-0.5,0.5]$, and $\Phi\in[0,\pi]$ satisfy
this condition everywhere on their box. For pure circular polarization,
$P_L=0$ and $P_C=\pm1$ select the corresponding helicity intensity.
See [Glazier and Mathieu, Appendix A](https://arxiv.org/html/2509.18827v2#A2).

(polarization-bounds)=
### How much can the beam change the intensity?

Freeze the kinematics at one point and take
$\boldsymbol{\mathcal A}=(1,i/2)^\mathsf{T}$. Which intensities can the
beam produce if both polarization components vary? The two dots below
give individual settings. The rectangle covers the entire
range of both components.

```{figure} figures/polarization-bounds.png
:alt: A box of linear and circular beam polarizations lies inside the physical semicircle. Both intensity curves stay in the shaded angular bounds.

The two curves use $P_L=0.5$ and opposite circular polarizations.
Each step of the shaded band covers all beam settings in the box and
all angles in a $7.5^\circ$ bin.
```

Run the {ref}`density matrix block <circular-density>` above first. Then
pair the verified `rho_gamma` with a fixed helicity vector.
The event inputs are intervals, so one evaluation covers a full bin.

```python
import math

fixed = ld.vector([1.0, 0.5j])
scan = ld.Model(rho_gamma.quadratic_form(fixed))

def bound_bin(left, right):
    return scan.evaluate_bounded(event_bounds={"scalars": {
        "beam_polarization": (0.25, 0.75),
        "beam_circular_polarization": (-0.5, 0.5),
        "polarization_angle": (left, right),
    }}, real=True)

lo, hi = bound_bin(0.0, math.pi / 24)
```

For these amplitudes you can check the sign of the interference by hand.

$$
I(\Phi)=\frac58+\frac38 P_C-\frac12 P_L\sin(2\Phi).
$$

Reversing $P_C$ from $-0.5$ to $+0.5$ raises the intensity by $3/8$
at **every** angle. The depth of the modulation depends on $P_L$.
The band describes allowed values given the input ranges. It carries
no probability or confidence level.

Draw the band with `stairs`. Its upper and lower edges each have one
value per bin. The angles passed to `laddu` are in radians. Convert the
edges to degrees for display.

```python
import matplotlib.pyplot as plt
import numpy as np

edges = np.linspace(0, np.pi, 25)
limits = np.array([bound_bin(a, b) for a, b in zip(edges[:-1], edges[1:])])
fig, ax = plt.subplots()
ax.stairs(limits[:, 1], np.rad2deg(edges), baseline=limits[:, 0], fill=True, alpha=0.25)
phi = np.linspace(0, np.pi, 361)
for pc in (-0.5, 0.5):
    settings = ld.Dataset.from_arrays(scalars={
        "beam_polarization": np.full_like(phi, 0.5),
        "beam_circular_polarization": np.full_like(phi, pc),
        "polarization_angle": phi,
    })
    ax.plot(np.rad2deg(phi), scan.evaluate(settings, real=True), label=f"PC = {pc:+.1f}")
ax.set(xlabel="Polarization angle (degrees)", ylabel="Intensity")
ax.legend()
plt.show()
```

```sh
uv run python/examples/polarization_bounds.py
```

Try raising the upper limit on $P_L$ to $0.9$ while keeping
$|P_C|\le 0.5$. The corner $(0.9,0.5)$ lies outside the physical region.
Checking that corner alone gives a negative eigenvalue. If an instrument
imposes a correlation between the two components, use smaller boxes
that stay inside its allowed region.

## Expose the same intensity as a sum of squares

For linear polarization, a second construction can give a tighter envelope.
Write the two polarization modes as columns $u_i$ with weights $w_i$. Then

$$
\rho^\gamma=\sum_i w_i u_i u_i^\dagger,\qquad
\mathcal A^\dagger\rho^\gamma\mathcal A
=\sum_i w_i\,|u_i^\dagger\mathcal A|^2.
$$

For the helicity order $(+,-)$ and the off-diagonal sign above, the minus
combination has weight $(1+P_\gamma)/2$. The plus combination has weight
$(1-P_\gamma)/2$.

```python
import math

phase = ld.cis(polarization_angle)
u1 = ld.vector([phase.conj(), -phase]) / math.sqrt(2.0)
u2 = ld.vector([phase.conj(), phase]) / math.sqrt(2.0)
w1 = (1.0 + polarization) / 2.0
w2 = (1.0 - polarization) / 2.0
rho_gamma = w1 * u1.projector() + w2 * u2.projector()
model = ld.Model(rho_gamma.quadratic_form(helicity_amplitudes))
```

During bounded evaluation laddu recognizes the projectors and encloses
`w1 * u1.vdot(helicity_amplitudes).norm_sqr() + w2 * u2.vdot(helicity_amplitudes).norm_sqr()`.
The same rule applies to complex mode vectors in any basis or dimension.

The scalar source for `beam_polarization` must supply the physical range
$0\le P_\gamma\le1$. Both weight intervals then have nonnegative lower
endpoints. At full polarization $w_2=0$ and a helicity combination can have
exactly zero intensity. Each `norm_sqr()` preserves this lower bound even on
a wide angular box. Certification of the full event weight also needs finite
bounds on the amplitudes and the proposal correction. If both helicities
share a line shape $R$, its contribution factors out as `R.norm_sqr()`.

Validate parity relations, rotations of the polarization plane, the
$P_\gamma\to0$ limit, positivity over generated MC, and recovery of injected
parameters in pseudo-data before applying the model to observations.
