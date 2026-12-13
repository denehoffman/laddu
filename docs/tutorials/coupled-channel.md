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
