use laddu_physics::math::{
    BarrierKind, Sheet, blatt_weisskopf as rust_blatt_weisskopf,
    blatt_weisskopf_custom as rust_blatt_weisskopf_custom, chew_mandelstam as rust_chew_mandelstam,
    q as rust_q, rho as rust_rho, spherical_harmonic as rust_spherical_harmonic,
};
use pyo3::{prelude::*, types::PyAny};

use super::{
    error::to_py_err,
    expr::{PyExpr, extract_expr},
    quantum::{PyL, extract_projection},
};

#[pyclass(name = "Sheet", module = "laddu", frozen)]
#[derive(Clone, Copy)]
/// Riemann sheet used by analytically continued two-body functions.
///
/// Attributes
/// ----------
/// PHYSICAL : Sheet
///     Physical sheet with the conventional threshold branch.
/// UNPHYSICAL : Sheet
///     Adjacent unphysical sheet used for resonance continuation.
pub struct PySheet {
    inner: Sheet,
}

#[pymethods]
impl PySheet {
    #[classattr]
    #[pyo3(name = "PHYSICAL")]
    /// Physical Riemann sheet.
    fn physical() -> Self {
        Self {
            inner: Sheet::Physical,
        }
    }
    #[classattr]
    #[pyo3(name = "UNPHYSICAL")]
    /// Adjacent unphysical Riemann sheet.
    fn unphysical() -> Self {
        Self {
            inner: Sheet::Unphysical,
        }
    }
    fn __repr__(&self) -> &'static str {
        match self.inner {
            Sheet::Physical => "Sheet.PHYSICAL",
            Sheet::Unphysical => "Sheet.UNPHYSICAL",
        }
    }
}

#[pyclass(name = "BarrierKind", module = "laddu", frozen)]
#[derive(Clone, Copy)]
/// Normalization convention for Blatt-Weisskopf barrier factors.
///
/// Attributes
/// ----------
/// FULL : BarrierKind
///     Full centrifugal-barrier factor.
/// TENSOR : BarrierKind
///     Tensor-form-factor convention.
pub struct PyBarrierKind {
    inner: BarrierKind,
}

#[pymethods]
impl PyBarrierKind {
    #[classattr]
    #[pyo3(name = "FULL")]
    /// Full centrifugal-barrier convention.
    fn full() -> Self {
        Self {
            inner: BarrierKind::Full,
        }
    }
    #[classattr]
    #[pyo3(name = "TENSOR")]
    /// Tensor-form-factor convention.
    fn tensor() -> Self {
        Self {
            inner: BarrierKind::Tensor,
        }
    }
    fn __repr__(&self) -> &'static str {
        match self.inner {
            BarrierKind::Full => "BarrierKind.FULL",
            BarrierKind::Tensor => "BarrierKind.TENSOR",
        }
    }
}

#[pyfunction]
/// Construct a complex spherical-harmonic expression.
///
/// Parameters
/// ----------
/// l : L, float, or fractions.Fraction
///     Nonnegative integer-valued orbital angular momentum.
/// m : M, float, or fractions.Fraction
///     Integer-valued magnetic projection satisfying ``-l <= m <= l``.
/// costheta : Expr or float
///     Cosine of the polar angle.
/// phi : Expr or float
///     Azimuthal angle in radians.
///
/// Returns
/// -------
/// Expr
///     Complex Condon-Shortley spherical harmonic ``Y_l^m``.
///
/// Raises
/// ------
/// TypeError
///     If a quantum number or angle cannot be converted.
/// LadduError
///     If `l` and `m` are incompatible.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> costheta = ld.scalar("costheta")
/// >>> amplitude = ld.spherical_harmonic(1, 0, costheta=costheta, phi=0.0)
#[pyo3(signature = (
    l: "L | float | fractions.Fraction",
    m: "M | float | fractions.Fraction",
    *,
    costheta: "Expr | float",
    phi: "Expr | float"
))]
pub fn spherical_harmonic(
    l: PyL,
    m: &Bound<'_, PyAny>,
    costheta: &Bound<'_, PyAny>,
    phi: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    rust_spherical_harmonic(
        l.inner,
        extract_projection(m)?,
        extract_expr(costheta)?,
        extract_expr(phi)?,
    )
    .map(PyExpr::from)
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (
    s: "Expr | complex",
    *,
    mass1: "Expr | float",
    mass2: "Expr | float",
    sheet=None
))]
/// Construct the two-body breakup momentum.
///
/// Parameters
/// ----------
/// s : Expr or complex
///     Squared invariant mass of the two-body system.
/// mass1, mass2 : Expr or float
///     Daughter masses.
/// sheet : Sheet, optional
///     Analytic-continuation sheet; defaults to :attr:`Sheet.PHYSICAL`.
///
/// Returns
/// -------
/// Expr
///     Complex breakup momentum
///     ``sqrt(lambda(s, mass1**2, mass2**2) / (4*s))``.
///
/// Raises
/// ------
/// TypeError
///     If an argument cannot be converted to an expression.
pub fn q(
    s: &Bound<'_, PyAny>,
    mass1: &Bound<'_, PyAny>,
    mass2: &Bound<'_, PyAny>,
    sheet: Option<&PySheet>,
) -> PyResult<PyExpr> {
    Ok(rust_q(
        extract_expr(s)?,
        extract_expr(mass1)?,
        extract_expr(mass2)?,
        sheet.map_or(Sheet::Physical, |sheet| sheet.inner),
    )
    .into())
}

#[pyfunction]
#[pyo3(signature = (
    s: "Expr | complex",
    *,
    mass1: "Expr | float",
    mass2: "Expr | float",
    sheet=None
))]
/// Construct the dimensionless two-body phase-space factor.
///
/// Parameters
/// ----------
/// s : Expr or complex
///     Squared invariant mass.
/// mass1, mass2 : Expr or float
///     Daughter masses.
/// sheet : Sheet, optional
///     Analytic-continuation sheet; defaults to the physical sheet.
///
/// Returns
/// -------
/// Expr
///     Complex phase-space expression proportional to ``2*q/sqrt(s)``.
///
/// Raises
/// ------
/// TypeError
///     If an argument cannot be converted to an expression.
pub fn rho(
    s: &Bound<'_, PyAny>,
    mass1: &Bound<'_, PyAny>,
    mass2: &Bound<'_, PyAny>,
    sheet: Option<&PySheet>,
) -> PyResult<PyExpr> {
    Ok(rust_rho(
        extract_expr(s)?,
        extract_expr(mass1)?,
        extract_expr(mass2)?,
        sheet.map_or(Sheet::Physical, |sheet| sheet.inner),
    )
    .into())
}

#[pyfunction]
#[pyo3(signature = (
    s: "Expr | complex",
    *,
    mass1: "Expr | float",
    mass2: "Expr | float"
))]
/// Construct the Chew-Mandelstam two-body function.
///
/// Parameters
/// ----------
/// s : Expr or complex
///     Squared invariant mass.
/// mass1, mass2 : Expr or float
///     Daughter masses.
///
/// Returns
/// -------
/// Expr
///     Complex dispersive phase-space function on the physical sheet.
///
/// Raises
/// ------
/// TypeError
///     If an argument cannot be converted to an expression.
pub fn chew_mandelstam(
    s: &Bound<'_, PyAny>,
    mass1: &Bound<'_, PyAny>,
    mass2: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    Ok(rust_chew_mandelstam(extract_expr(s)?, extract_expr(mass1)?, extract_expr(mass2)?).into())
}

#[pyfunction]
#[pyo3(signature = (
    q: "Expr | complex",
    *,
    l: "L | float | fractions.Fraction",
    kind
))]
/// Construct a normalized Blatt-Weisskopf barrier factor.
///
/// Parameters
/// ----------
/// q : Expr or complex
///     Breakup momentum. The full factor preserves the phase of the explicit
///     momentum power. The tensor factor stays finite at zero momentum.
/// l : L, float, or fractions.Fraction
///     Nonnegative integer-valued orbital angular momentum.
/// kind : BarrierKind
///     Barrier-factor convention.
///
/// Returns
/// -------
/// Expr
///     Symbolic barrier factor with reference momentum ``q_r = 0.1973`` GeV.
///
/// Raises
/// ------
/// TypeError
///     If `q` or `l` cannot be converted.
/// LadduError
///     If the angular momentum is unsupported.
pub fn blatt_weisskopf(q: &Bound<'_, PyAny>, l: PyL, kind: &PyBarrierKind) -> PyResult<PyExpr> {
    rust_blatt_weisskopf(extract_expr(q)?, l.inner, kind.inner)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (
    q: "Expr | complex",
    *,
    l: "L | float | fractions.Fraction",
    kind,
    q_r: "Expr | float"
))]
/// Construct a Blatt-Weisskopf factor with a custom reference momentum.
///
/// Parameters
/// ----------
/// q : Expr or complex
///     Breakup momentum. The full factor preserves the phase of the explicit
///     momentum power. The tensor factor stays finite at zero momentum.
/// l : L, float, or fractions.Fraction
///     Nonnegative integer-valued orbital angular momentum.
/// kind : BarrierKind
///     Barrier-factor convention.
/// q_r : Expr or float
///     Reference momentum or inverse barrier radius in GeV. Must remain real,
///     positive, and finite; use a bounded parameter to vary it in a fit.
///
/// Returns
/// -------
/// Expr
///     Symbolic barrier factor with the specified reference momentum.
///
/// Raises
/// ------
/// TypeError
///     If `q`, `l`, or `q_r` cannot be converted.
/// LadduError
///     If the angular momentum or reference momentum is invalid.
pub fn blatt_weisskopf_custom(
    q: &Bound<'_, PyAny>,
    l: PyL,
    kind: &PyBarrierKind,
    q_r: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    rust_blatt_weisskopf_custom(extract_expr(q)?, l.inner, kind.inner, extract_expr(q_r)?)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

impl_json_methods!(PySheet);
impl_json_methods!(PyBarrierKind);
