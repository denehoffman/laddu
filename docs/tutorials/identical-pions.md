# Which positive pion belongs to the resonance?

In $D^+\to\pi^-\pi^+_a\pi^+_b$, either positive pion can form a
resonance with the negative pion. A track label distinguishes rows in
a detector record. It cannot tell you which assignment occurred.

```{figure} figures/identical-pions.png
:alt: A single vertical resonance band acquires a horizontal partner after symmetrization. The interference map has red constructive and blue destructive regions.

The first two maps use the same yield scale. In the last map, red
means the two amplitudes reinforce each other and blue means they cancel.
```

Run `uv run python/examples/identical_pions.py` from the repository root to
write `target/identical-pions.png`. For the basics of this plot, see {doc}`dalitz-plot`.

## Start from a labeled sample

Generate one three-body phase-space sample. The intermediate pair in
the generator specifies how we sample momenta. Both assignments are
available in every generated event. We use one toy scalar line shape
to keep the exchange effect visible.

```{literalinclude} ../../python/examples/identical_pions.py
:language: python
:start-at: import laddu
:end-before: def main
```

## Exchange the tracks before squaring

Define $s=(p_-+p_a)^2$, $t=(p_-+p_b)^2$ and the amplitudes $a=A(s)$
and $b=A(t)$. The identical pions have spin zero. Their amplitude
must be symmetric under exchange.

$$
I_{\rm sym}=|a+b|^2=|a|^2+|b|^2+2\operatorname{Re}(a^*b).
$$

```{literalinclude} ../../python/examples/identical_pions.py
:language: python
:start-at: events = sample()
:end-at: coherent = (a
:dedent: 4
```

We compare shapes and keep a common normalization. For an absolute
rate integrated over the full labeled phase space, account for the
identical-particle factor $1/2!$ exactly once. Integrating over one
ordered half of phase space is another convention.

## Measure the interference in each bin

Fill the same cells with different weights. The local contrast is
$(H_{\rm sym}-H_{\rm diag})/H_{\rm diag}$, where $H_{\rm diag}$ uses
just the two squared magnitudes. Take the ratio **after** summing the
weights in each bin. For nonnegative phase-space weights it lies
between $-1$ and $+1$.

```{literalinclude} ../../python/examples/identical_pions.py
:language: python
:start-at: edges = np.linspace
:end-at: interference = np.divide
:dedent: 4
```

The integrated yield is about 10% higher than the incoherent sum in
this sample. Local changes can be much larger. On the diagonal $s=t$,
the two amplitudes are equal, giving $4|a|^2$ compared with $2|a|^2$.

## Plot all three maps

```python
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 4), layout="constrained")
for ax, grid in zip(axes[:2], [one, both], strict=True):
    ax.pcolormesh(edges, edges, np.ma.masked_where(base.T == 0, grid.T),
                  cmap="magma", norm=PowerNorm(0.5, vmin=0, vmax=both.max()))
image = axes[2].pcolormesh(edges, edges, np.ma.masked_where(base.T == 0, interference.T),
                          cmap="RdBu_r", vmin=-1, vmax=1)
fig.colorbar(image, ax=axes[2], label="Local interference")
for ax, title in zip(axes, ["One pairing", "Both pairings", "Interference"], strict=True):
    ax.set(title=title, xlabel=r"$s$ (GeV$^2$)", aspect="equal")
axes[0].set_ylabel(r"$t$ (GeV$^2$)")
plt.show()
```

**Check your model.** Compare `both - base` with
`fill(2 * (a.conj() * b).real)`. The two calculations should agree
up to rounding. If you include angular factors, exchange the daughter
and spectator everywhere in each term, including in the frame
construction. See {doc}`frame-rotation`.
