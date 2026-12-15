use std::path::PathBuf;

use num::complex::Complex64;
use numpy::{PyArrayDescr, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::{
    class::basic::CompareOp,
    exceptions::{PyIndexError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyEllipsis, PySlice, PySliceMethods, PyTuple},
};

use laddu_expr::parameters::Parameter;
use laddu_expr::{
    Expr, ExprIndex, ExprShape, MatrixChecks, acos as expr_acos, atan2 as expr_atan2,
    block as expr_block, cis as expr_cis, complex as expr_complex, concatenate as expr_concatenate,
    diag as expr_diag, dot as expr_dot, event_scalar, eye as expr_eye, matmul as expr_matmul,
    matrix_from_flat, matvec as expr_matvec, ones as expr_ones,
    polar_complex as expr_polar_complex, solve as expr_solve, stack as expr_stack,
    vector as expr_vector, zeros as expr_zeros,
};

use super::query::PyPredicate;
use super::{
    error::to_py_err,
    visualization::{
        PyNodeStyleRule, expression_dot, expression_equation, expression_latex, expression_svg,
        expression_tree,
    },
};

#[pyclass(name = "MatrixChecks", module = "laddu", frozen)]
/// Exact properties to verify over every matrix input box.
pub struct PyMatrixChecks {
    inner: MatrixChecks,
}

#[pymethods]
impl PyMatrixChecks {
    #[new]
    #[pyo3(signature = (*, hermitian=false, psd=false, pd=false, trace=None, unitary=false))]
    fn new(
        hermitian: bool,
        psd: bool,
        pd: bool,
        trace: Option<Complex64>,
        unitary: bool,
    ) -> PyResult<Self> {
        if trace.is_some_and(|value| !value.re.is_finite() || !value.im.is_finite()) {
            return Err(PyValueError::new_err("trace target must be finite"));
        }
        Ok(Self {
            inner: MatrixChecks {
                hermitian,
                psd,
                pd,
                trace,
                unitary,
            },
        })
    }
}

#[pyclass(name = "Expr", module = "laddu", frozen)]
#[derive(Clone)]
/// A symbolic expression evaluated once per event.
///
/// Expressions form an immutable computation graph. Arithmetic with Python
/// complex values or other expressions builds a new graph; it does not
/// immediately compute a value. Compile the expression as part of a model or
/// likelihood to evaluate it efficiently over a dataset.
///
/// Parameters
/// ----------
/// value : Expr or complex
///     Value from which to construct the expression.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> mass = ld.parameter("mass", initial=1.0, bounds=(0.5, 2.0))
/// >>> intensity = (mass * mass + 1.0).named("intensity")
pub struct PyExpr {
    pub(crate) inner: Expr,
}

impl From<Expr> for PyExpr {
    fn from(inner: Expr) -> Self {
        Self { inner }
    }
}

/// Convert a Python expression-like value to its Rust expression graph.
///
/// # Errors
///
/// Returns [`PyTypeError`] unless `value` is an [`Expr`][PyExpr] or a complex value.
pub fn extract_expr(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(expression) = value.extract::<PyRef<'_, PyExpr>>() {
        return Ok(expression.inner.clone());
    }
    // NumPy complex scalars implement __float__, which discards the imaginary
    // part. Keep real inputs as real nodes for real-only operations.
    let complex_dtype = value
        .getattr(pyo3::intern!(value.py(), "dtype"))
        .is_ok_and(|dtype| {
            dtype
                .cast::<PyArrayDescr>()
                .is_ok_and(|dtype| dtype.kind() == b'c')
        });
    if !complex_dtype && let Ok(value) = value.extract::<f64>() {
        return Ok(Expr::from(value));
    }
    if let Ok(value) = value.extract::<Complex64>() {
        return Ok(Expr::from(value));
    }
    Err(PyTypeError::new_err("expected an Expr, float, or complex"))
}

fn binary(
    lhs: &Expr,
    rhs: &Bound<'_, PyAny>,
    operation: impl FnOnce(&Expr, &Expr) -> Expr,
) -> PyResult<PyExpr> {
    let rhs = extract_expr(rhs)?;
    Ok(operation(lhs, &rhs).into())
}

fn reflected(
    lhs: &Bound<'_, PyAny>,
    rhs: &Expr,
    operation: impl FnOnce(&Expr, &Expr) -> Expr,
) -> PyResult<PyExpr> {
    let lhs = extract_expr(lhs)?;
    Ok(operation(&lhs, rhs).into())
}

fn matrix_product(lhs: Expr, rhs: Expr) -> PyResult<PyExpr> {
    let product = match (
        lhs.shape().map_err(to_py_err)?,
        rhs.shape().map_err(to_py_err)?,
    ) {
        (ExprShape::Matrix { .. }, ExprShape::Matrix { .. }) => expr_matmul(lhs, rhs),
        (ExprShape::Matrix { .. }, ExprShape::Vector { .. }) => expr_matvec(lhs, rhs),
        (ExprShape::Vector { .. }, ExprShape::Vector { .. }) => expr_dot(lhs, rhs),
        (lhs, rhs) => {
            return Err(PyTypeError::new_err(format!(
                "the @ operator requires matrix @ matrix, matrix @ vector, or vector @ vector operands, got {lhs:?} @ {rhs:?}"
            )));
        }
    };
    product.shape().map_err(to_py_err)?;
    Ok(product.into())
}

fn extract_shape(shape: &Bound<'_, PyAny>) -> PyResult<ExprShape> {
    if let Ok(len) = shape.extract::<usize>() {
        return Ok(ExprShape::Vector { len });
    }
    let dimensions = shape.extract::<Vec<usize>>()?;
    match dimensions.as_slice() {
        [] => Ok(ExprShape::Scalar),
        &[len] => Ok(ExprShape::Vector { len }),
        &[rows, cols] => Ok(ExprShape::Matrix { rows, cols }),
        _ => Err(PyValueError::new_err(
            "expression shape must have at most two dimensions",
        )),
    }
}

fn resolve_index(index: isize, len: usize) -> PyResult<usize> {
    if index < 0 {
        if let Some(index) = len.checked_sub(index.unsigned_abs()) {
            return Ok(index);
        }
    } else if (index as usize) < len {
        return Ok(index as usize);
    }
    Err(PyIndexError::new_err(format!(
        "index {index} is out of bounds for axis of length {len}"
    )))
}

fn extract_indices(expr: &Expr, index: &Bound<'_, PyAny>) -> PyResult<Vec<ExprIndex>> {
    let shape = match expr.shape().map_err(to_py_err)? {
        ExprShape::Vector { len } => vec![len],
        ExprShape::Matrix { rows, cols } => vec![rows, cols],
        ExprShape::Scalar => {
            return Err(PyTypeError::new_err(
                "a scalar expression cannot be indexed",
            ));
        }
    };
    let keys: Vec<_> = match index.cast::<PyTuple>() {
        Ok(tuple) => tuple.iter().collect(),
        Err(_) => vec![index.clone()],
    };
    let ellipses = keys
        .iter()
        .filter(|key| key.is_instance_of::<PyEllipsis>())
        .count();
    if ellipses > 1 {
        return Err(PyIndexError::new_err(
            "an index can contain only one ellipsis",
        ));
    }
    let full_axes = shape
        .len()
        .checked_sub(keys.len() - ellipses)
        .ok_or_else(|| PyIndexError::new_err("too many indices for expression"))?;
    let mut indices = Vec::with_capacity(shape.len());
    for key in keys {
        let axis = indices.len();
        if key.is_instance_of::<PyEllipsis>() {
            indices.extend(
                shape[axis..axis + full_axes]
                    .iter()
                    .copied()
                    .map(ExprIndex::full),
            );
        } else if let Ok(slice) = key.cast::<PySlice>() {
            let slice = slice.indices(isize::try_from(shape[axis]).map_err(to_py_err)?)?;
            indices.push(ExprIndex::Slice {
                start: slice.start.max(0) as usize,
                len: slice.slicelength,
                step: slice.step,
            });
        } else {
            indices.push(ExprIndex::Index(resolve_index(
                key.extract()?,
                shape[axis],
            )?));
        }
    }
    indices.extend(shape[indices.len()..].iter().copied().map(ExprIndex::full));
    Ok(indices)
}

fn extract_replacement(value: &Bound<'_, PyAny>, indices: &[ExprIndex]) -> PyResult<Expr> {
    if value.is_instance_of::<PyExpr>() {
        return extract_expr(value);
    }
    let rank = indices
        .iter()
        .filter(|index| matches!(index, ExprIndex::Slice { .. }))
        .count();
    let mut array_cols = None;
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        let dimensions = array.shape();
        if dimensions.is_empty() {
            return extract_expr(value);
        }
        if dimensions.len() != rank {
            return Err(PyValueError::new_err(format!(
                "replacement array must have rank {rank}, got {}",
                dimensions.len()
            )));
        }
        array_cols = dimensions.get(1).copied();
    }
    if rank == 0 {
        return extract_expr(value);
    }
    let Ok(entries) = value.extract::<Vec<Bound<'_, PyAny>>>() else {
        return extract_expr(value);
    };
    if let [ExprIndex::Slice { .. }, ExprIndex::Slice { len: cols, .. }] = indices {
        let rows = entries
            .iter()
            .map(|row| row.extract::<Vec<Bound<'_, PyAny>>>())
            .collect::<PyResult<Vec<_>>>()?;
        extract_matrix_rows(&rows, array_cols.unwrap_or(*cols))
    } else {
        Ok(expr_vector(
            entries
                .iter()
                .map(extract_expr)
                .collect::<PyResult<Vec<_>>>()?,
        ))
    }
}

#[pymethods]
impl PyExpr {
    /// Create a symbolic expression from an expression or numeric constant.
    ///
    /// Parameters
    /// ----------
    /// value : Expr or complex
    ///     Symbolic expression or constant to wrap.
    ///
    /// Returns
    /// -------
    /// Expr
    ///     An immutable symbolic expression.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If `value` cannot be converted to an expression.
    #[new]
    #[pyo3(signature = (value: "Expr | complex"))]
    fn new(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(extract_expr(value)?.into())
    }

    fn __repr__(&self) -> String {
        format!("Expr({})", self.inner.to_graph())
    }

    fn __str__(&self) -> String {
        self.inner.to_graph().to_string()
    }

    /// Return the expression as a compact mathematical equation.
    ///
    /// Parameters
    /// ----------
    /// colors : {'light', 'dark', 'none'}, optional
    ///     Built-in ANSI color palette. The default emits no color.
    /// style_rules : sequence of NodeStyleRule, optional
    ///     Custom rules applied after the preset; later rules take precedence.
    #[pyo3(signature = (*, colors=None, style_rules=None))]
    fn equation(
        &self,
        colors: Option<&Bound<'_, PyAny>>,
        style_rules: Option<Vec<PyNodeStyleRule>>,
    ) -> PyResult<String> {
        expression_equation(&self.inner.to_graph(), colors, style_rules)
    }

    /// Return the expression as a LaTeX math-mode fragment.
    ///
    /// Parameters
    /// ----------
    /// colors : {'light', 'dark', 'none'}, optional
    ///     Built-in ``\\color[RGB]`` palette. Colored output requires the
    ///     LaTeX ``xcolor`` package. The default emits no color commands.
    /// style_rules : sequence of NodeStyleRule, optional
    ///     Custom foreground-color rules applied after the preset.
    #[pyo3(signature = (*, colors=None, style_rules=None))]
    fn latex(
        &self,
        colors: Option<&Bound<'_, PyAny>>,
        style_rules: Option<Vec<PyNodeStyleRule>>,
    ) -> PyResult<String> {
        expression_latex(&self.inner.to_graph(), colors, style_rules)
    }

    /// Return an indented tree representation of the expression graph.
    ///
    /// Parameters
    /// ----------
    /// colors : {'light', 'dark', 'none'}, optional
    ///     Color palette for ANSI terminal output. The default emits no color.
    /// expand_repeated : bool, default=True
    ///     Expand shared subtrees at every occurrence. If false, later
    ///     occurrences are printed as references.
    /// style_rules : sequence of NodeStyleRule, optional
    ///     Custom rules applied after the preset; later rules take precedence.
    #[pyo3(signature = (*, colors=None, expand_repeated=true, style_rules=None))]
    fn tree(
        &self,
        colors: Option<&Bound<'_, PyAny>>,
        expand_repeated: bool,
        style_rules: Option<Vec<PyNodeStyleRule>>,
    ) -> PyResult<String> {
        expression_tree(&self.inner.to_graph(), colors, expand_repeated, style_rules)
    }

    /// Return the expression graph as Graphviz DOT source.
    ///
    /// Parameters
    /// ----------
    /// colors : {'light', 'dark', 'none'}, optional
    ///     Color palette for graph text, fills, and borders.
    /// expand_repeated : bool, default=True
    ///     Duplicate shared subtrees at every occurrence. If false, emit a
    ///     shared directed acyclic graph.
    /// style_rules : sequence of NodeStyleRule, optional
    ///     Custom rules applied after the preset; later rules take precedence.
    #[pyo3(signature = (*, colors=None, expand_repeated=true, style_rules=None))]
    fn dot(
        &self,
        colors: Option<&Bound<'_, PyAny>>,
        expand_repeated: bool,
        style_rules: Option<Vec<PyNodeStyleRule>>,
    ) -> PyResult<String> {
        expression_dot(&self.inner.to_graph(), colors, expand_repeated, style_rules)
    }

    /// Render the expression graph to an SVG file.
    ///
    /// Parameters
    /// ----------
    /// path : str or os.PathLike
    ///     Destination SVG path. An existing file is replaced.
    /// colors : {'light', 'dark', 'none'}, optional
    ///     Color palette for graph text, fills, and borders.
    /// expand_repeated : bool, default=True
    ///     Duplicate shared subtrees at every occurrence. If false, render a
    ///     shared directed acyclic graph.
    /// style_rules : sequence of NodeStyleRule, optional
    ///     Custom rules applied after the preset; later rules take precedence.
    ///
    /// Returns
    /// -------
    /// None
    #[pyo3(signature = (path, *, colors=None, expand_repeated=true, style_rules=None))]
    fn svg(
        &self,
        path: PathBuf,
        colors: Option<&Bound<'_, PyAny>>,
        expand_repeated: bool,
        style_rules: Option<Vec<PyNodeStyleRule>>,
    ) -> PyResult<()> {
        expression_svg(
            &self.inner.to_graph(),
            &path,
            colors,
            expand_repeated,
            style_rules,
        )
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary(&self.inner, other, |lhs, rhs| lhs + rhs)
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        reflected(other, &self.inner, |lhs, rhs| lhs + rhs)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary(&self.inner, other, |lhs, rhs| lhs - rhs)
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        reflected(other, &self.inner, |lhs, rhs| lhs - rhs)
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary(&self.inner, other, |lhs, rhs| lhs * rhs)
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        reflected(other, &self.inner, |lhs, rhs| lhs * rhs)
    }

    /// Multiply matrices or take a vector dot product.
    ///
    /// ``matrix @ matrix`` constructs a matrix product, ``matrix @ vector``
    /// constructs a matrix-vector product, and ``vector @ vector`` constructs
    /// a dot product. Incompatible shapes are rejected immediately.
    fn __matmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        matrix_product(self.inner.clone(), extract_expr(other)?)
    }

    fn __rmatmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        matrix_product(extract_expr(other)?, self.inner.clone())
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        binary(&self.inner, other, |lhs, rhs| lhs / rhs)
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        reflected(other, &self.inner, |lhs, rhs| lhs / rhs)
    }

    fn __neg__(&self) -> Self {
        Self::from(-&self.inner)
    }

    fn __pow__(&self, power: i32, modulo: Option<i32>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "modular exponentiation is not defined for expressions",
            ));
        }
        Ok(self.inner.powi(power).into())
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<PyPredicate> {
        let rhs = extract_expr(other)?;
        let inner = match op {
            CompareOp::Lt => laddu_runtime::Predicate::lt(self.inner.clone(), rhs),
            CompareOp::Le => laddu_runtime::Predicate::le(self.inner.clone(), rhs),
            CompareOp::Eq => laddu_runtime::Predicate::eq(self.inner.clone(), rhs),
            CompareOp::Ne => laddu_runtime::Predicate::ne(self.inner.clone(), rhs),
            CompareOp::Gt => laddu_runtime::Predicate::gt(self.inner.clone(), rhs),
            CompareOp::Ge => laddu_runtime::Predicate::ge(self.inner.clone(), rhs),
        };
        Ok(PyPredicate { inner })
    }

    /// Select elements with integers, slices, or an ellipsis.
    fn __getitem__(&self, index: &Bound<'_, PyAny>) -> PyResult<Self> {
        let indices = extract_indices(&self.inner, index)?;
        self.inner
            .select(&indices)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return a new expression with the selected entries replaced.
    ///
    /// The index follows the same rules as bracket indexing. Use ``numpy.s_[...]``
    /// to write slice syntax. A scalar fills the selection. A vector or matrix
    /// expression, NumPy array, or sequence of entries must match its shape.
    #[pyo3(signature = (
        index: "object",
        value: "Expr | complex | Sequence[Expr | complex] | Sequence[Sequence[Expr | complex]] | numpy.typing.NDArray"
    ))]
    fn set(&self, index: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let indices = extract_indices(&self.inner, index)?;
        let value = extract_replacement(value, &indices)?;
        self.inner
            .with_selection(&indices, &value)
            .map(Self::from)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (row, col))]
    /// Select an element from a matrix-valued expression.
    ///
    /// Parameters
    /// ----------
    /// row : int
    ///     Zero-based row index.
    /// col : int
    ///     Zero-based column index.
    ///
    /// Returns
    /// -------
    /// Expr
    ///     Scalar expression representing the selected element.
    fn at(&self, row: usize, col: usize) -> Self {
        self.inner.matrix_element(row, col).into()
    }

    #[getter]
    /// Expr: The real part of this scalar expression.
    fn real(&self) -> Self {
        self.inner.real().into()
    }

    #[getter]
    /// Expr: The imaginary part of this scalar expression.
    fn imag(&self) -> Self {
        self.inner.imag().into()
    }

    /// Return the complex conjugate of this expression.
    fn conj(&self) -> Self {
        self.inner.conj().into()
    }

    /// Return the sum of squared magnitudes of this expression's elements.
    fn norm_sqr(&self) -> Self {
        self.inner.norm_sqr().into()
    }

    /// Return the transpose of a matrix. Vectors and scalars retain their shape.
    fn transpose(&self) -> PyResult<Self> {
        self.inner.transpose().map(Self::from).map_err(to_py_err)
    }

    /// Return the conjugate transpose, or the conjugate of a vector or scalar.
    fn dagger(&self) -> PyResult<Self> {
        self.inner.dagger().map(Self::from).map_err(to_py_err)
    }

    #[getter(T)]
    /// The transpose of this expression.
    fn t(&self) -> PyResult<Self> {
        self.transpose()
    }

    #[getter(H)]
    /// The conjugate transpose of this expression.
    fn h(&self) -> PyResult<Self> {
        self.dagger()
    }

    /// Sum the entries on the main diagonal of a matrix.
    fn trace(&self) -> PyResult<Self> {
        self.inner.trace().map(Self::from).map_err(to_py_err)
    }

    /// Extract the main diagonal of a matrix as a vector.
    fn diagonal(&self) -> PyResult<Self> {
        self.inner.diagonal().map(Self::from).map_err(to_py_err)
    }

    /// Extract a matrix row as a vector. Negative indices count from the end.
    fn row(&self, i: isize) -> PyResult<Self> {
        let ExprShape::Matrix { rows, .. } = self.inner.shape().map_err(to_py_err)? else {
            return Err(PyTypeError::new_err("row requires a matrix expression"));
        };
        self.inner
            .row(resolve_index(i, rows)?)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Extract a matrix column as a vector. Negative indices count from the end.
    fn col(&self, j: isize) -> PyResult<Self> {
        let ExprShape::Matrix { cols, .. } = self.inner.shape().map_err(to_py_err)? else {
            return Err(PyTypeError::new_err("col requires a matrix expression"));
        };
        self.inner
            .col(resolve_index(j, cols)?)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return the elements as a vector in row-major order.
    fn flatten(&self) -> PyResult<Self> {
        self.inner.flatten().map(Self::from).map_err(to_py_err)
    }

    /// Rearrange the elements in row-major order. An integer gives a vector length.
    #[pyo3(signature = (shape: "int | Sequence[int]"))]
    fn reshape(&self, shape: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.inner
            .reshape(extract_shape(shape)?)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the outer product of two vectors without conjugating either.
    fn outer(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .outer(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the dot product of two vectors after conjugating this vector.
    fn vdot(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .vdot(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the cross product of two three-component vectors.
    fn cross(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .cross(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return the absolute, Euclidean, or Frobenius norm, according to rank.
    fn norm(&self) -> Self {
        self.inner.norm().into()
    }

    /// Divide the expression by its norm. A zero norm yields an undefined quotient.
    fn normalize(&self) -> Self {
        self.inner.normalize().into()
    }

    /// Compute the outer product of this vector and its conjugate.
    fn projector(&self) -> PyResult<Self> {
        self.inner.projector().map(Self::from).map_err(to_py_err)
    }

    /// Compute a Kronecker product. Mixed ranks align on the right.
    fn kron(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .kron(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Keep the main diagonal and entries below it.
    fn tril(&self) -> PyResult<Self> {
        self.inner.tril().map(Self::from).map_err(to_py_err)
    }

    /// Keep the main diagonal and entries above it.
    fn triu(&self) -> PyResult<Self> {
        self.inner.triu().map(Self::from).map_err(to_py_err)
    }

    /// Return the average of a square matrix and its adjoint.
    fn hermitian_part(&self) -> PyResult<Self> {
        self.inner
            .hermitian_part()
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Return a square matrix with the requested bounded-evaluation checks.
    fn verify(&self, checks: &PyMatrixChecks) -> PyResult<Self> {
        self.inner
            .verify(checks.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the scalar quadratic form of this matrix with vector `v`.
    fn quadratic_form(&self, v: &Self) -> PyResult<Self> {
        self.inner
            .quadratic_form(&v.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the matrix commutator ``self @ other - other @ self``.
    fn commutator(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .commutator(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Compute the matrix anticommutator ``self @ other + other @ self``.
    fn anticommutator(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .anticommutator(&other.inner)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Raise a square matrix to an integer power. Negative powers use linear solves.
    fn matrix_power(&self, n: i32) -> PyResult<Self> {
        self.inner
            .matrix_power(n)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Trace out zero-based subsystem axes from a square matrix.
    ///
    /// ``dims`` gives the subsystem dimensions in row-major tensor order.
    /// The retained subsystems stay in their original order. Tracing out all
    /// subsystems returns a 1-by-1 matrix.
    #[pyo3(signature = (dims: "Sequence[int]", axes: "int | Sequence[int]"))]
    fn partial_trace(&self, dims: Vec<usize>, axes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let axes = match axes.extract::<usize>() {
            Ok(axis) => vec![axis],
            Err(_) => axes.extract::<Vec<usize>>()?,
        };
        self.inner
            .partial_trace(&dims, &axes)
            .map(Self::from)
            .map_err(to_py_err)
    }

    /// Apply the real square root. Negative values give NaN and complex operands are rejected.
    fn sqrt(&self) -> Self {
        self.inner.sqrt().into()
    }

    /// Apply the principal complex square root of a real or complex expression.
    fn csqrt(&self) -> Self {
        self.inner.csqrt().into()
    }

    /// Apply the exponential function.
    fn exp(&self) -> Self {
        self.inner.exp().into()
    }

    /// Apply the real natural logarithm. Negative values give NaN and zero gives negative infinity.
    fn log(&self) -> Self {
        self.inner.log().into()
    }

    /// Apply the principal complex logarithm to a real or complex expression.
    fn clog(&self) -> Self {
        self.inner.clog().into()
    }

    /// Apply the sine function.
    fn sin(&self) -> Self {
        self.inner.sin().into()
    }

    /// Apply the cosine function.
    fn cos(&self) -> Self {
        self.inner.cos().into()
    }

    /// Apply the real inverse cosine on [-1, 1].
    fn acos(&self) -> Self {
        self.inner.acos().into()
    }

    /// Attach a display name to the root node of this expression.
    ///
    /// Names make generated graphs and diagnostics easier to read but do not
    /// change the numerical result.
    fn named(&self, name: String) -> Self {
        self.inner.clone().named(name).into()
    }

    /// Label every contribution in this expression with a string or a :class:`Tag`.
    ///
    /// Inner labels remain selectable. Call ``tagged`` again to attach
    /// another label, then combine labels when calling :meth:`project`.
    #[pyo3(signature = (tag: "str | Tag"))]
    fn tagged(&self, tag: super::tags::Label) -> PyResult<Self> {
        Ok(self.inner.clone().tagged(tag.into_tag()?).into())
    }

    /// Select terms before forming each coherent intensity with ``norm_sqr()``.
    ///
    /// Products carry the labels of both factors. An untagged factor stays
    /// with its term. An untagged summand matches ``~signal`` but fails ``signal``.
    ///
    /// Parameters
    /// ----------
    /// tags : Tag, TagSelection, or sequence of str
    ///     Use ``wave & resonance`` for a resonance within a wave, ``wave | resonance``
    ///     for their union and ``wave & ~resonance`` for the rest of the wave.
    ///     A list of names selects their union. An empty list selects nothing.
    ///
    /// Returns
    /// -------
    /// Expr
    ///     Projected symbolic expression.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If a tag is unknown, the selection splits a nonlinear operation,
    ///     or it targets a tag in a denominator or solve matrix.
    ///
    /// Examples
    /// --------
    /// >>> import laddu as ld
    /// >>> wave, pole = ld.Tag("wave"), ld.Tag("pole")
    /// >>> amplitude = (ld.Expr(2j).tagged(pole) + 3).tagged(wave)
    /// >>> signal = amplitude.project(wave & pole)
    /// >>> ld.Model(signal.norm_sqr()).evaluate(real=True)
    /// 4.0
    #[pyo3(signature = (tags: "Tag | TagSelection | Sequence[str]"))]
    fn project(&self, tags: super::tags::Selection) -> PyResult<Self> {
        self.inner
            .project(&tags.into_selection())
            .map(Into::into)
            .map_err(to_py_err)
    }

    #[getter]
    /// tuple of int: The expression dimensions; scalars have shape ``()``.
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let dimensions = match self.inner.shape().map_err(to_py_err)? {
            ExprShape::Scalar => vec![],
            ExprShape::Vector { len } => vec![len],
            ExprShape::Matrix { rows, cols } => vec![rows, cols],
        };
        PyTuple::new(py, dimensions)
    }
}

#[derive(Clone, Copy)]
enum ComplexParameterCoordinates {
    Cartesian,
    Polar,
}

impl ComplexParameterCoordinates {
    fn parse(value: &str) -> PyResult<Self> {
        match value {
            "cartesian" => Ok(Self::Cartesian),
            "polar" => Ok(Self::Polar),
            _ => Err(PyValueError::new_err(
                "coordinates must be 'cartesian' or 'polar'",
            )),
        }
    }

    fn components(self, value: Complex64) -> (f64, f64) {
        match self {
            Self::Cartesian => (value.re, value.im),
            Self::Polar => (value.norm(), value.arg()),
        }
    }

    fn default_suffixes(self) -> (String, String) {
        match self {
            Self::Cartesian => (" real".into(), " imag".into()),
            Self::Polar => (" magnitude".into(), " phase".into()),
        }
    }
}

#[derive(Clone, Copy)]
enum ComplexParameterInitial {
    Value(f64),
    Range(f64, f64),
}

type ComplexParameterPair<T> = (T, T);
type ComplexParameterBounds = (Option<f64>, Option<f64>);

struct ComplexParameterComponent {
    initial: Option<ComplexParameterInitial>,
    bounds: Option<ComplexParameterBounds>,
    fixed: Option<f64>,
    periodic: bool,
    scale: Option<f64>,
    unit: Option<String>,
    latex: Option<String>,
    description: Option<String>,
}

impl ComplexParameterComponent {
    fn into_parameter(self, name: String) -> Parameter {
        let mut parameter = match self.fixed {
            Some(value) => Parameter::fixed(name, value),
            None => Parameter::free(name),
        };
        parameter = match self.initial {
            Some(ComplexParameterInitial::Value(value)) => parameter.with_initial(value),
            Some(ComplexParameterInitial::Range(minimum, maximum)) => {
                parameter.with_initial((minimum, maximum))
            }
            None => parameter,
        };
        if let Some((minimum, maximum)) = self.bounds {
            parameter = parameter.with_bounds(minimum, maximum);
        }
        parameter = parameter.with_periodicity(self.periodic);
        if let Some(scale) = self.scale {
            parameter = parameter.with_scale(scale);
        }
        if let Some(unit) = self.unit {
            parameter = parameter.with_unit(unit);
        }
        if let Some(latex) = self.latex {
            parameter = parameter.with_latex(latex);
        }
        if let Some(description) = self.description {
            parameter = parameter.with_description(description);
        }
        parameter
    }
}

fn extract_complex_initial_part(value: &Bound<'_, PyAny>) -> PyResult<ComplexParameterInitial> {
    if let Ok(value) = value.extract::<f64>() {
        return Ok(ComplexParameterInitial::Value(value));
    }
    if let Ok((minimum, maximum)) = value.extract::<(f64, f64)>() {
        return Ok(ComplexParameterInitial::Range(minimum, maximum));
    }
    Err(PyTypeError::new_err(
        "each initial component must be a float or a (minimum, maximum) tuple",
    ))
}

fn extract_complex_initial(
    value: Option<&Bound<'_, PyAny>>,
    coordinates: ComplexParameterCoordinates,
) -> PyResult<ComplexParameterPair<Option<ComplexParameterInitial>>> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if let Ok(value) = value.extract::<Complex64>() {
        let (first, second) = coordinates.components(value);
        return Ok((
            Some(ComplexParameterInitial::Value(first)),
            Some(ComplexParameterInitial::Value(second)),
        ));
    }
    let (first, second) = value
        .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
        .map_err(|_| {
            PyTypeError::new_err("initial must be a number or a pair of component values or ranges")
        })?;
    Ok((
        Some(extract_complex_initial_part(&first)?),
        Some(extract_complex_initial_part(&second)?),
    ))
}

fn extract_complex_bounds(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComplexParameterPair<Option<ComplexParameterBounds>>> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if let Ok(bounds) = value.extract::<(Option<f64>, Option<f64>)>() {
        return Ok((Some(bounds), Some(bounds)));
    }
    if let Ok((first, second)) =
        value.extract::<((Option<f64>, Option<f64>), (Option<f64>, Option<f64>))>()
    {
        return Ok((Some(first), Some(second)));
    }
    Err(PyTypeError::new_err(
        "bounds must be a (minimum, maximum) tuple or a pair of bounds tuples",
    ))
}

fn extract_complex_fixed(
    value: Option<&Bound<'_, PyAny>>,
    coordinates: ComplexParameterCoordinates,
) -> PyResult<ComplexParameterPair<Option<f64>>> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if let Ok(value) = value.extract::<Complex64>() {
        let (first, second) = coordinates.components(value);
        return Ok((Some(first), Some(second)));
    }
    value.extract::<(Option<f64>, Option<f64>)>().map_err(|_| {
        PyTypeError::new_err("fixed must be a number or a pair containing floats or None")
    })
}

fn extract_complex_periodicity(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComplexParameterPair<bool>> {
    let Some(value) = value else {
        return Ok((false, false));
    };
    if let Ok(value) = value.extract::<bool>() {
        return Ok((value, value));
    }
    value
        .extract::<(bool, bool)>()
        .map_err(|_| PyTypeError::new_err("periodic must be a bool or a pair of bools"))
}

fn extract_complex_scale(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComplexParameterPair<Option<f64>>> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if let Ok(value) = value.extract::<f64>() {
        return Ok((Some(value), Some(value)));
    }
    value
        .extract::<(Option<f64>, Option<f64>)>()
        .map_err(|_| PyTypeError::new_err("scale must be a float or a pair of floats or None"))
}

fn extract_complex_strings(
    value: Option<&Bound<'_, PyAny>>,
    field: &str,
) -> PyResult<ComplexParameterPair<Option<String>>> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if let Ok(value) = value.extract::<String>() {
        return Ok((Some(value.clone()), Some(value)));
    }
    value
        .extract::<(Option<String>, Option<String>)>()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "{field} must be a string or a pair of strings or None"
            ))
        })
}

#[pyfunction]
#[pyo3(signature = (
    name,
    *,
    initial: "float | tuple[float, float] | None" = None,
    bounds=None,
    fixed=None,
    periodic=false,
    scale=None,
    unit=None,
    latex=None,
    description=None
))]
#[allow(clippy::too_many_arguments)]
/// Create a named fit parameter expression.
///
/// Parameters
/// ----------
/// name : str
///     Unique parameter name used when compiling models and supplying values.
/// initial : float or tuple of float, optional
///     Initial value, or a ``(minimum, maximum)`` range from which an optimizer
///     may choose an initial value.
/// bounds : tuple of float or None, optional
///     Inclusive ``(minimum, maximum)`` bounds. Either endpoint may be ``None``.
/// fixed : float, optional
///     Fix the parameter at this value instead of fitting it.
/// periodic : bool, default=False
///     Wrap values into the finite interval given by `bounds`.
/// scale : float, optional
///     Positive characteristic scale supplied to optimizers.
/// unit : str, optional
///     Human-readable unit label.
/// latex : str, optional
///     LaTeX label for plots and reports.
/// description : str, optional
///     Longer human-readable description.
///
/// Returns
/// -------
/// Expr
///     Scalar expression referring to the parameter.
///
/// Raises
/// ------
/// TypeError
///     If `initial` is neither a float nor a pair of floats.
/// ValueError
///     If the name, bounds, initial value, periodicity, or scale is invalid.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> width = ld.parameter(
/// ...     "width", initial=0.15, bounds=(0.0, 1.0), unit="GeV"
/// ... )
pub fn parameter(
    name: String,
    initial: Option<&Bound<'_, PyAny>>,
    bounds: Option<(Option<f64>, Option<f64>)>,
    fixed: Option<f64>,
    periodic: bool,
    scale: Option<f64>,
    unit: Option<String>,
    latex: Option<String>,
    description: Option<String>,
) -> PyResult<PyExpr> {
    let mut parameter = match fixed {
        Some(value) => Parameter::fixed(name, value),
        None => Parameter::free(name),
    };
    if let Some(initial) = initial {
        if let Ok(initial) = initial.extract::<f64>() {
            parameter = parameter.with_initial(initial);
        } else if let Ok(initial) = initial.extract::<(f64, f64)>() {
            parameter = parameter.with_initial(initial);
        } else {
            return Err(PyTypeError::new_err(
                "initial must be a float or a (minimum, maximum) tuple",
            ));
        }
    }
    if let Some((minimum, maximum)) = bounds {
        parameter = parameter.with_bounds(minimum, maximum);
    }
    parameter = parameter.with_periodicity(periodic);
    if let Some(scale) = scale {
        parameter = parameter.with_scale(scale);
    }
    if let Some(unit) = unit {
        parameter = parameter.with_unit(unit);
    }
    if let Some(latex) = latex {
        parameter = parameter.with_latex(latex);
    }
    if let Some(description) = description {
        parameter = parameter.with_description(description);
    }
    // ParamLayout performs the same validation used during compilation, so fail early.
    laddu_expr::parameters::ParamLayout::new([parameter.clone()]).map_err(to_py_err)?;
    Ok(Expr::from(parameter).into())
}

#[pyfunction]
#[pyo3(signature = (
    name,
    *,
    initial: "complex | tuple[float | tuple[float, float], float | tuple[float, float]] | None" = None,
    coordinates: "Literal['cartesian', 'polar']" = "cartesian",
    suffixes: "tuple[str, str] | None" = None,
    bounds: "tuple[float | None, float | None] | tuple[tuple[float | None, float | None], tuple[float | None, float | None]] | None" = None,
    fixed: "complex | tuple[float | None, float | None] | None" = None,
    periodic: "bool | tuple[bool, bool] | None" = None,
    scale: "float | tuple[float | None, float | None] | None" = None,
    unit: "str | tuple[str | None, str | None] | None" = None,
    latex: "str | tuple[str | None, str | None] | None" = None,
    description: "str | tuple[str | None, str | None] | None" = None
))]
#[allow(clippy::too_many_arguments)]
/// Create a complex-valued expression backed by two real fit parameters.
///
/// Parameters
/// ----------
/// name : str
///     Base name for the two generated fit parameters.
/// initial : complex or pair, optional
///     Complex initial value, a pair of component values, or a pair of
///     ``(minimum, maximum)`` initialization ranges.
/// coordinates : {'cartesian', 'polar'}, default='cartesian'
///     Parameterize the expression by real and imaginary parts or by magnitude
///     and phase.
/// suffixes : tuple of str, optional
///     Suffixes appended to `name`. Defaults to ``(' real', ' imag')`` in
///     Cartesian coordinates and ``(' magnitude', ' phase')`` in polar
///     coordinates.
/// bounds : tuple or pair of tuples, optional
///     Bounds broadcast to both components, or separate component bounds.
/// fixed : complex or pair, optional
///     Fix both components from a complex value, or provide a pair containing
///     a fixed value or ``None`` for each component.
/// periodic : bool or pair of bool, optional
///     Periodicity broadcast to both components or specified separately.
/// scale : float or pair, optional
///     Optimizer scale broadcast to both components or specified separately.
/// unit, latex, description : str or pair of str, optional
///     Metadata broadcast to both components or specified separately.
///
/// Returns
/// -------
/// Expr
///     Complex-valued expression composed from the generated fit parameters.
///
/// Raises
/// ------
/// TypeError
///     If a component value or metadata field has an invalid shape or type.
/// ValueError
///     If the coordinate system or either generated fit parameter is invalid.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> beta = ld.cparameter("beta", initial=1.0 + 2.0j)
pub fn cparameter(
    name: String,
    initial: Option<&Bound<'_, PyAny>>,
    coordinates: &str,
    suffixes: Option<(String, String)>,
    bounds: Option<&Bound<'_, PyAny>>,
    fixed: Option<&Bound<'_, PyAny>>,
    periodic: Option<&Bound<'_, PyAny>>,
    scale: Option<&Bound<'_, PyAny>>,
    unit: Option<&Bound<'_, PyAny>>,
    latex: Option<&Bound<'_, PyAny>>,
    description: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let coordinates = ComplexParameterCoordinates::parse(coordinates)?;
    let (first_suffix, second_suffix) = suffixes.unwrap_or_else(|| coordinates.default_suffixes());
    let (first_initial, second_initial) = extract_complex_initial(initial, coordinates)?;
    let (first_bounds, second_bounds) = extract_complex_bounds(bounds)?;
    let (first_fixed, second_fixed) = extract_complex_fixed(fixed, coordinates)?;
    let (first_periodic, second_periodic) = extract_complex_periodicity(periodic)?;
    let (first_scale, second_scale) = extract_complex_scale(scale)?;
    let (first_unit, second_unit) = extract_complex_strings(unit, "unit")?;
    let (first_latex, second_latex) = extract_complex_strings(latex, "latex")?;
    let (first_description, second_description) =
        extract_complex_strings(description, "description")?;

    let first = ComplexParameterComponent {
        initial: first_initial,
        bounds: first_bounds,
        fixed: first_fixed,
        periodic: first_periodic,
        scale: first_scale,
        unit: first_unit,
        latex: first_latex,
        description: first_description,
    }
    .into_parameter(format!("{name}{first_suffix}"));
    let second = ComplexParameterComponent {
        initial: second_initial,
        bounds: second_bounds,
        fixed: second_fixed,
        periodic: second_periodic,
        scale: second_scale,
        unit: second_unit,
        latex: second_latex,
        description: second_description,
    }
    .into_parameter(format!("{name}{second_suffix}"));
    laddu_expr::parameters::ParamLayout::new([first.clone(), second.clone()]).map_err(to_py_err)?;
    let expression = match coordinates {
        ComplexParameterCoordinates::Cartesian => expr_complex(first, second),
        ComplexParameterCoordinates::Polar => expr_polar_complex(first, second),
    };
    Ok(expression.into())
}

#[pyfunction]
/// Create an expression that reads a named scalar from each event.
///
/// Parameters
/// ----------
/// name : str
///     Name of the scalar column in the event dataset.
///
/// Returns
/// -------
/// Expr
///     Event-dependent scalar expression.
pub fn scalar(name: String) -> PyExpr {
    event_scalar(name).into()
}

#[pyfunction]
#[pyo3(signature = (
    re: "Expr | float",
    im: "Expr | float"
))]
/// Construct a complex expression from Cartesian components.
///
/// Parameters
/// ----------
/// re, im : Expr or float
///     Real and imaginary components.
///
/// Returns
/// -------
/// Expr
///     Complex-valued expression ``re + 1j * im``.
///
/// Raises
/// ------
/// TypeError
///     If either component cannot be converted to an expression.
pub fn complex(re: &Bound<'_, PyAny>, im: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(expr_complex(extract_expr(re)?, extract_expr(im)?).into())
}

#[pyfunction]
#[pyo3(signature = (
    magnitude: "Expr | float",
    phase: "Expr | float"
))]
/// Construct a complex expression from polar components.
///
/// Parameters
/// ----------
/// magnitude, phase : Expr or float
///     Magnitude and phase in radians.
///
/// Returns
/// -------
/// Expr
///     Complex expression ``magnitude * exp(1j * phase)``.
///
/// Raises
/// ------
/// TypeError
///     If either argument cannot be converted to an expression.
pub fn polar_complex(magnitude: &Bound<'_, PyAny>, phase: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(expr_polar_complex(extract_expr(magnitude)?, extract_expr(phase)?).into())
}

#[pyfunction]
#[pyo3(signature = (phase: "Expr | float"))]
/// Construct the unit complex expression ``exp(1j * phase)``.
///
/// Parameters
/// ----------
/// phase : Expr or float
///     Phase in radians.
///
/// Returns
/// -------
/// Expr
///     Unit-magnitude complex expression.
///
/// Raises
/// ------
/// TypeError
///     If `phase` cannot be converted to an expression.
pub fn cis(phase: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(expr_cis(extract_expr(phase)?).into())
}

#[pyfunction]
#[pyo3(signature = (
    y: "Expr | float",
    x: "Expr | float"
))]
/// Construct the quadrant-aware angle ``atan2(y, x)``.
///
/// Parameters
/// ----------
/// y, x : Expr or float
///     Cartesian components of the angle.
///
/// Returns
/// -------
/// Expr
///     Angle in radians.
///
/// Raises
/// ------
/// TypeError
///     If either argument cannot be converted to an expression.
pub fn atan2(y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(expr_atan2(extract_expr(y)?, extract_expr(x)?).into())
}

#[pyfunction]
#[pyo3(signature = (value: "Expr | float"))]
/// Apply inverse cosine to an expression-like value.
///
/// Parameters
/// ----------
/// value : Expr or float
///     Input expression.
///
/// Returns
/// -------
/// Expr
///     Real inverse cosine of `value` on [-1, 1].
///
/// Raises
/// ------
/// TypeError
///     If `value` cannot be converted to an expression.
pub fn acos(value: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(expr_acos(extract_expr(value)?).into())
}

#[pyfunction]
#[pyo3(signature = (elements: "Sequence[Expr | complex]"))]
/// Construct a vector-valued expression.
///
/// Parameters
/// ----------
/// elements : sequence of Expr or complex
///     Vector elements in order.
///
/// Returns
/// -------
/// Expr
///     Vector-valued symbolic expression.
///
/// Raises
/// ------
/// TypeError
///     If an element cannot be converted to an expression.
pub fn vector(elements: Vec<Bound<'_, PyAny>>) -> PyResult<PyExpr> {
    let elements = elements
        .iter()
        .map(extract_expr)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(expr_vector(elements).into())
}

#[pyfunction]
#[pyo3(signature = (elements: "Sequence[Sequence[Expr | complex]]", *, verify=None))]
/// Construct a matrix-valued expression from rows.
///
/// Parameters
/// ----------
/// elements : sequence of sequence of Expr or complex
///     Rectangular matrix in row-major order.
/// verify : MatrixChecks, optional
///     Properties to prove when evaluating a bounded model.
///
/// Returns
/// -------
/// Expr
///     Matrix-valued symbolic expression.
///
/// Raises
/// ------
/// TypeError
///     If rows have unequal lengths or an element cannot be converted.
pub fn matrix(
    elements: Vec<Vec<Bound<'_, PyAny>>>,
    verify: Option<&PyMatrixChecks>,
) -> PyResult<PyExpr> {
    let matrix = extract_matrix_rows(&elements, 0)?;
    match verify {
        Some(checks) => matrix
            .verify(checks.inner)
            .map(PyExpr::from)
            .map_err(to_py_err),
        None => Ok(matrix.into()),
    }
}

fn extract_matrix_rows(elements: &[Vec<Bound<'_, PyAny>>], empty_cols: usize) -> PyResult<Expr> {
    let rows = elements.len();
    let cols = elements.first().map_or(empty_cols, Vec::len);
    if elements.iter().any(|row| row.len() != cols) {
        return Err(PyTypeError::new_err("matrix rows must have equal length"));
    }
    let flat = elements
        .iter()
        .flatten()
        .map(extract_expr)
        .collect::<PyResult<Vec<_>>>()?;
    matrix_from_flat(rows, cols, flat).map_err(to_py_err)
}

#[pyfunction]
/// Return a symbolic ``n``-by-``n`` identity matrix.
pub fn eye(n: usize) -> PyResult<PyExpr> {
    expr_eye(n).map(PyExpr::from).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (shape: "int | Sequence[int]"))]
/// Return a symbolic array filled with zero. An integer gives a vector length.
pub fn zeros(shape: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    expr_zeros(extract_shape(shape)?)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (shape: "int | Sequence[int]"))]
/// Return a symbolic array filled with one. An integer gives a vector length.
pub fn ones(shape: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    expr_ones(extract_shape(shape)?)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

#[pyfunction]
/// Build a symbolic diagonal matrix from a vector expression.
pub fn diag(v: &PyExpr) -> PyResult<PyExpr> {
    expr_diag(&v.inner).map(PyExpr::from).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (expressions: "Sequence[Expr | complex]", axis=0))]
/// Stack scalars into a vector or vectors into a matrix along a new axis.
///
/// For vectors, use axis 0 to stack rows or axis 1 to stack columns.
pub fn stack(expressions: Vec<Bound<'_, PyAny>>, axis: isize) -> PyResult<PyExpr> {
    let expressions = expressions
        .iter()
        .map(extract_expr)
        .collect::<PyResult<Vec<_>>>()?;
    expr_stack(&expressions, axis)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (expressions: "Sequence[Expr]", axis=0))]
/// Join symbolic vectors or matrices along an existing axis.
pub fn concatenate(expressions: Vec<PyRef<'_, PyExpr>>, axis: isize) -> PyResult<PyExpr> {
    let expressions = expressions
        .iter()
        .map(|expr| expr.inner.clone())
        .collect::<Vec<_>>();
    expr_concatenate(&expressions, axis)
        .map(PyExpr::from)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (blocks: "Sequence[Sequence[Expr | complex]]"))]
/// Assemble a symbolic matrix from block rows.
///
/// Scalars and vectors are treated as single-row blocks.
pub fn block(blocks: Vec<Vec<Bound<'_, PyAny>>>) -> PyResult<PyExpr> {
    let blocks = blocks
        .iter()
        .map(|row| row.iter().map(extract_expr).collect::<PyResult<Vec<_>>>())
        .collect::<PyResult<Vec<_>>>()?;
    expr_block(&blocks).map(PyExpr::from).map_err(to_py_err)
}

macro_rules! binary_function {
    ($name:ident, $function:ident, $doc:literal) => {
        #[pyfunction]
        #[pyo3(signature = (lhs: "Expr | complex", rhs: "Expr | complex"))]
        #[doc = $doc]
        pub fn $name(lhs: &Bound<'_, PyAny>, rhs: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
            Ok($function(extract_expr(lhs)?, extract_expr(rhs)?).into())
        }
    };
}

binary_function!(
    dot,
    expr_dot,
    "Compute the symbolic dot product of two vector expressions.\n\nParameters\n----------\nlhs, rhs : Expr\n    Vector-valued expressions with matching lengths.\n\nReturns\n-------\nExpr\n    Scalar dot-product expression.\n\nRaises\n------\nTypeError\n    If either operand cannot be converted to an expression."
);
binary_function!(
    matmul,
    expr_matmul,
    "Compute symbolic matrix multiplication.\n\nParameters\n----------\nlhs, rhs : Expr\n    Matrix-valued expressions with compatible dimensions.\n\nReturns\n-------\nExpr\n    Matrix product expression.\n\nRaises\n------\nTypeError\n    If either operand cannot be converted to an expression."
);
binary_function!(
    matvec,
    expr_matvec,
    "Multiply a symbolic matrix by a symbolic vector.\n\nParameters\n----------\nlhs : Expr\n    Matrix-valued expression.\nrhs : Expr\n    Vector-valued expression with a compatible length.\n\nReturns\n-------\nExpr\n    Vector product expression.\n\nRaises\n------\nTypeError\n    If either operand cannot be converted to an expression."
);
binary_function!(
    solve,
    expr_solve,
    "Solve a symbolic linear system.\n\nParameters\n----------\nlhs : Expr\n    Square coefficient-matrix expression.\nrhs : Expr\n    Right-hand-side vector or matrix expression.\n\nReturns\n-------\nExpr\n    Symbolic solution of the system.\n\nRaises\n------\nTypeError\n    If either operand cannot be converted to an expression."
);

impl_json_methods!(PyExpr);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visualization_methods_render_all_formats() {
        let shared = event_scalar("x");
        let expression = PyExpr::from((shared.clone() + 1.0) * (shared + 2.0));

        assert!(expression.equation(None, None).unwrap().contains('x'));
        assert!(expression.latex(None, None).unwrap().contains('x'));

        let expanded = expression.tree(None, true, None).unwrap();
        assert_eq!(expanded.matches("EventScalar(x)").count(), 2);

        let referenced = expression.tree(None, false, None).unwrap();
        assert_eq!(referenced.matches("EventScalar(x)").count(), 1);
        assert!(referenced.contains("<reference to #"));

        let dot = expression.dot(None, false, None).unwrap();
        assert!(dot.starts_with("digraph ExprGraph"));
        assert_eq!(dot.matches("EventScalar(x)").count(), 1);

        let path = std::env::temp_dir().join(format!(
            "laddu-expression-visualization-{}.svg",
            std::process::id()
        ));
        expression.svg(path.clone(), None, false, None).unwrap();
        let svg = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("</svg>"));
    }
}
