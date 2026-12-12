use laddu_compile::{CheckedQuadratic, MatrixProof};

use super::{
    ComplexBounds, EnclosureOps, Interval, IntervalError, IntervalOps, Value, intersection,
    multiply, real,
};

/// A required matrix property could not be verified on an input box.
#[derive(Clone, Debug, thiserror::Error)]
#[error("matrix{matrix_name} {property} check {outcome}{row_suffix}", matrix_name = matrix.as_ref().map_or(String::new(), |name| format!(" `{name}`")), row_suffix = row.map_or(String::new(), |row| format!(" (row {row})")))]
pub struct MatrixVerificationError {
    /// Name of the checked property.
    pub property: &'static str,
    /// Matrix expression name, when available.
    pub matrix: Option<String>,
    /// Zero-based dataset row, when applicable.
    pub row: Option<usize>,
    /// Whether the property was disproved or remained unresolved.
    pub outcome: MatrixVerificationOutcome,
}

/// Possible failures to verify a required property.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixVerificationOutcome {
    /// The enclosure proves that the property fails.
    Violated,
    /// The available enclosure could neither prove nor disprove the property.
    Inconclusive,
}

impl std::fmt::Display for MatrixVerificationOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Violated => "violated",
            Self::Inconclusive => "inconclusive",
        })
    }
}

#[derive(Debug, Clone)]
pub(super) struct MatrixVerification {
    matrices: Vec<MatrixProof>,
    ready: Vec<Vec<usize>>,
    contractions: Vec<Vec<CheckedQuadratic>>,
}

impl MatrixVerification {
    pub(super) fn new(
        matrices: Vec<MatrixProof>,
        contractions: Vec<CheckedQuadratic>,
        slots: usize,
    ) -> Option<Self> {
        if matrices.is_empty() {
            return None;
        }
        let mut ready = vec![Vec::new(); slots];
        for (i, m) in matrices.iter().enumerate() {
            let last = m
                .entries
                .iter()
                .chain(&m.off_diagonal_norms)
                .chain(&m.hermitian)
                .chain(&m.trace)
                .chain(&m.unitary)
                .chain(m.nonnegative_weights.iter().flatten())
                .map(|id| id.index())
                .max()
                .unwrap_or(0);
            ready[last].push(i);
        }
        let mut by_value = vec![Vec::new(); slots];
        for q in contractions {
            by_value[q.value.index()].push(q);
        }
        Some(Self {
            matrices,
            ready,
            contractions: by_value,
        })
    }

    pub(super) fn workspace(&self) -> Vec<Option<Interval>> {
        vec![None; self.matrices.len()]
    }

    pub(super) fn advance(
        &self,
        i: usize,
        values: &mut [Option<Value>],
        spectra: &mut [Option<Interval>],
        row: Option<usize>,
    ) -> Result<(), IntervalError> {
        let Some(ready) = self.ready.get(i) else {
            return Ok(());
        };
        for &m in ready {
            spectra[m] = verify(&self.matrices[m], values, row)?;
        }
        for q in &self.contractions[i] {
            if let Some(spectrum) = spectra[q.matrix]
                && q.vector_norm.index() < i
            {
                let norm = Value::at(values, q.vector_norm)
                    .scalar()
                    .re
                    .max(Interval::ZERO);
                let value = Value::at(values, q.value).scalar();
                let narrowed = intersection(value, real(spectrum * norm));
                if !narrowed.is_empty() {
                    values[i] = Some(Value::Scalar(narrowed));
                }
            }
        }
        Ok(())
    }
}

fn verify(
    m: &MatrixProof,
    values: &[Option<Value>],
    row: Option<usize>,
) -> Result<Option<Interval>, MatrixVerificationError> {
    use MatrixVerificationOutcome::{Inconclusive, Violated};
    let error = |property, outcome| MatrixVerificationError {
        property,
        matrix: m.name.clone(),
        row,
        outcome,
    };
    let at = |id| Value::at(values, id).scalar();
    let equal_zero = |property, ids: &[laddu_kernel::ir::KernelValueId]| {
        let mut inconclusive = false;
        for &id in ids {
            let value = at(id);
            if !super::includes_zero(value) {
                return Err(error(property, Violated));
            }
            inconclusive |= !value.re.equal(Interval::ZERO) || !value.im.equal(Interval::ZERO);
        }
        if inconclusive {
            Err(error(property, Inconclusive))
        } else {
            Ok(())
        }
    };
    equal_zero("hermitian", &m.hermitian)?;
    equal_zero("trace", m.trace.as_slice())?;
    equal_zero("unitary", &m.unitary)?;
    let checks = m.checks;
    if !(checks.hermitian || checks.psd || checks.pd) {
        return Ok(None);
    }
    let count = m.size;
    if count == 0 {
        return Ok(Some(Interval::ZERO));
    }
    let mut entries = m.entries.iter().map(|&id| at(id)).collect::<Vec<_>>();
    let diagonal = (0..count)
        .map(|i| entries[i * count + i].re)
        .collect::<Vec<_>>();
    let mut radii = vec![Interval::ZERO; count];
    let mut off_squared = Interval::ZERO;
    let mut negative_minor = false;
    let mut nonpositive_minor = false;
    let mut norms = m.off_diagonal_norms.iter();
    for i in 0..count {
        entries[i * count + i] = real(diagonal[i]);
        for j in 0..i {
            let ij = i * count + j;
            let ji = j * count + i;
            let shared = intersection(entries[ij], entries[ji].conj());
            if !shared.is_empty() {
                entries[ij] = shared;
                entries[ji] = shared.conj();
            }
            let other = at(*norms.next().expect("one norm per off-diagonal pair")).re;
            let ordinary = entries[ij].norm_sqr();
            let norm = ordinary.intersection(other);
            let norm = if norm.is_empty() { ordinary } else { norm };
            let radius = norm.sqrt();
            radii[i] += radius;
            radii[j] += radius;
            off_squared += norm;
            let minor = diagonal[i] * diagonal[j] - norm;
            negative_minor |= minor.sup() < 0.;
            nonpositive_minor |= minor.sup() <= 0.;
        }
    }
    let trace = checks.trace.map_or_else(
        || diagonal.iter().copied().sum(),
        |trace| Interval::from(trace.re),
    );
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for (&d, r) in diagonal.iter().zip(radii) {
        low = low.min((d - r).inf());
        high = high.max((d + r).sup());
    }
    if count > 1 {
        let n = count as f64;
        let center = trace / n;
        let squared = 2. * off_squared
            + diagonal
                .iter()
                .map(|&d| (d - center).sqr())
                .sum::<Interval>();
        let radius = (((Interval::from(n) - 1.) / n) * squared).sqrt();
        low = low.max((center - radius).inf());
        high = high.min((center + radius).sup());
    }

    if checks.psd || checks.pd {
        let psd = m
            .nonnegative_weights
            .as_ref()
            .is_some_and(|ws| ws.iter().all(|&id| at(id).re.inf() >= 0.));
        if psd {
            low = low.max(0.);
        }
        if checks.pd && (nonpositive_minor || diagonal.iter().any(|&d| d.sup() <= 0.)) {
            return Err(error("pd", Violated));
        }
        if negative_minor || diagonal.iter().any(|&d| d.sup() < 0.) {
            return Err(error(if checks.pd { "pd" } else { "psd" }, Violated));
        }
        if (checks.pd && low <= 0.) || (!checks.pd && low < 0.) {
            let property = if checks.pd { "pd" } else { "psd" };
            factor(entries, count, checks.pd).map_err(|outcome| error(property, outcome))?;
            low = low.max(0.);
        }
        high = high.min(trace.sup());
    }
    Ok(Some(Interval::new(low, high)))
}

// Interval Schur complements implement Hermitian LDL†. A zero pivot can
// only be skipped for PSD when the rest of its column is identically zero.
fn factor(
    mut a: Vec<ComplexBounds>,
    n: usize,
    strict: bool,
) -> Result<(), MatrixVerificationOutcome> {
    use MatrixVerificationOutcome::{Inconclusive, Violated};
    for k in 0..n {
        let pivot = a[k * n + k].re;
        if pivot.is_empty() {
            return Err(Inconclusive);
        }
        if pivot.sup() < 0. || (strict && pivot.sup() == 0.) {
            return Err(Violated);
        }
        if pivot.inf() <= 0. {
            if !strict
                && pivot.equal(Interval::ZERO)
                && (k + 1..n).all(|i| {
                    let entry = a[i * n + k];
                    entry.re.equal(Interval::ZERO) && entry.im.equal(Interval::ZERO)
                })
            {
                continue;
            }
            return Err(Inconclusive);
        }
        for i in k + 1..n {
            let x = a[i * n + k];
            a[i * n + i] = real(a[i * n + i].re - x.norm_sqr() / pivot);
            let scaled = ComplexBounds::new(x.re / pivot, x.im / pivot);
            for j in k + 1..i {
                a[i * n + j] = a[i * n + j] - multiply(scaled, a[j * n + k].conj());
            }
        }
    }
    Ok(())
}
