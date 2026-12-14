use laddu_physics::{
    histogram::Histogram,
    joint_histogram::{JointHistogram, JointHistogramDiagnostics},
};
use numpy::{
    IntoPyArray, PyArray1, PyArrayDyn,
    ndarray::{ArrayD, IxDyn},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyAny};

use super::{error::to_py_err, float_vec};

pub(super) fn bin_centers<'py>(py: Python<'py>, edges: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_iter(py, edges.windows(2).map(|p| p[0].midpoint(p[1])))
}

pub(super) fn bin_widths<'py>(py: Python<'py>, edges: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_iter(py, edges.windows(2).map(|p| p[1] - p[0]))
}

#[pyclass(name = "Histogram", module = "laddu")]
#[derive(Clone)]
/// A weighted one-dimensional histogram with explicit flow bins.
///
/// Parameters
/// ----------
/// counts : sequence of float
///     Weight stored in each regular bin.
/// bin_edges : sequence of float
///     Strictly increasing edges; there must be one more edge than count.
/// underflow, overflow : float, default=0.0
///     Weight outside the regular bin range.
/// errors : sequence of float, optional
///     Per-bin uncertainties. Defaults to the square root of the absolute count.
pub struct PyHistogram {
    pub(crate) inner: Histogram,
}

#[pymethods]
impl PyHistogram {
    /// Construct a histogram from precomputed bin contents.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If counts and edges have inconsistent lengths or invalid values.
    #[new]
    #[pyo3(signature = (
        counts: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        *,
        bin_edges: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        underflow=0.0,
        overflow=0.0,
        errors: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | None" = None
    ))]
    fn new(
        counts: &Bound<'_, PyAny>,
        bin_edges: &Bound<'_, PyAny>,
        underflow: f64,
        overflow: f64,
        errors: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut hist = Histogram::new_with_flow(
            float_vec(counts)?,
            float_vec(bin_edges)?,
            underflow,
            overflow,
        )
        .map_err(to_py_err)?;
        if let Some(errors) = errors {
            let errors = float_vec(errors)?;
            hist.set_errors(&errors).map_err(to_py_err)?;
        }

        Ok(Self { inner: hist })
    }

    #[staticmethod]
    #[pyo3(signature = (
        values: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        *,
        bins,
        limits,
        weights: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | None" = None
    ))]
    /// Histogram samples into uniform bins.
    ///
    /// Parameters
    /// ----------
    /// values : sequence of float
    ///     Samples to bin.
    /// bins : int
    ///     Positive number of equal-width bins.
    /// limits : tuple of float
    ///     Lower and upper histogram bounds.
    /// weights : sequence of float, optional
    ///     Per-sample weights; defaults to one.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If limits, bin count, values, or weights are invalid.
    fn from_values(
        values: &Bound<'_, PyAny>,
        bins: usize,
        limits: (f64, f64),
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let values = float_vec(values)?;
        let weights = weights.map(float_vec).transpose()?;
        Ok(Self {
            inner: Histogram::from_values(&values, bins, limits, weights.as_deref())
                .map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        values: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        *,
        bin_edges: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]",
        weights: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | None" = None
    ))]
    /// Histogram samples using explicit bin edges.
    ///
    /// Parameters
    /// ----------
    /// values : sequence of float
    ///     Samples to bin.
    /// bin_edges : sequence of float
    ///     Strictly increasing edges.
    /// weights : sequence of float, optional
    ///     Per-sample weights.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If edges or weights are invalid.
    fn from_values_with_edges(
        values: &Bound<'_, PyAny>,
        bin_edges: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let values = float_vec(values)?;
        let bin_edges = float_vec(bin_edges)?;
        let weights = weights.map(float_vec).transpose()?;
        Ok(Self {
            inner: Histogram::from_values_with_edges(&values, bin_edges, weights.as_deref())
                .map_err(to_py_err)?,
        })
    }

    #[getter]
    /// list of float: Regular-bin contents.
    fn counts(&self) -> Vec<f64> {
        self.inner.counts().to_vec()
    }

    #[setter(counts)]
    /// Replace all regular-bin contents without changing their uncertainties.
    fn set_counts(&mut self, counts: &Bound<'_, PyAny>) -> PyResult<()> {
        let counts = float_vec(counts)?;
        self.inner.set_counts(&counts).map_err(to_py_err)
    }

    #[getter]
    /// list of float: Uncertainties in each bin.
    fn errors(&self) -> Vec<f64> {
        self.inner.errors().to_vec()
    }

    #[getter]
    /// list of float or None: Reportable uncertainties, if covariance is known.
    fn reported_errors(&self) -> Option<Vec<f64>> {
        self.inner.reported_errors().map(<[f64]>::to_vec)
    }

    #[getter]
    /// str: ``available`` or ``unavailable_covariance``.
    fn uncertainty_status(&self) -> &'static str {
        uncertainty_status_name(self.inner.uncertainty_status())
    }

    #[setter(errors)]
    /// Replace all regular-bin uncertainties.
    fn set_errors(&mut self, errors: &Bound<'_, PyAny>) -> PyResult<()> {
        let errors = float_vec(errors)?;
        self.inner.set_errors(&errors).map_err(to_py_err)
    }

    #[pyo3(signature = (index, *, count=None, error=None))]
    /// Set the count and/or uncertainty for one regular bin.
    fn set_bin(&mut self, index: usize, count: Option<f64>, error: Option<f64>) -> PyResult<()> {
        let mut updated = self.inner.clone();
        if let Some(count) = count {
            updated.set_count(index, count).map_err(to_py_err)?;
        }
        if let Some(error) = error {
            updated.set_error(index, error).map_err(to_py_err)?;
        }
        self.inner = updated;
        Ok(())
    }

    #[pyo3(signature = (value, *, weight=1.0, error=None))]
    /// Add a value with an optional weight and explicit uncertainty.
    ///
    /// If ``error`` is omitted, the weight contributes to the bin uncertainty
    /// in quadrature.
    fn fill(&mut self, value: f64, weight: f64, error: Option<f64>) -> PyResult<()> {
        if let Some(error) = error {
            self.inner
                .fill_weighted_with_error(value, weight, error)
                .map_err(to_py_err)
        } else {
            self.inner.fill_weighted(value, weight).map_err(to_py_err)
        }
    }

    #[getter]
    /// list of float: Bin edges.
    fn bin_edges(&self) -> Vec<f64> {
        self.inner.bin_edges().to_vec()
    }

    /// Midpoints of the regular bins, in bin order.
    #[getter]
    fn bin_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        bin_centers(py, self.inner.bin_edges())
    }

    /// Widths of the regular bins, including unequal-width bins.
    #[getter]
    fn bin_widths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        bin_widths(py, self.inner.bin_edges())
    }

    #[getter]
    /// float: Accumulated weight below the first edge.
    fn underflow(&self) -> f64 {
        self.inner.underflow()
    }

    #[getter]
    /// float: Accumulated weight at or above the final edge.
    fn overflow(&self) -> f64 {
        self.inner.overflow()
    }

    /// Return regular-bin, underflow, and overflow squared-weight constituents.
    ///
    /// Flow constituents are ``None`` when a histogram was constructed from
    /// precomputed flow totals without corresponding uncertainty inputs.
    fn squared_weight_constituents(&self) -> (Vec<f64>, Option<f64>, Option<f64>) {
        (
            self.inner.sum_squared_weights().to_vec(),
            self.inner.underflow_sum_squared_weights(),
            self.inner.overflow_sum_squared_weights(),
        )
    }

    /// Merge a histogram filled from a disjoint event partition.
    ///
    /// Both histograms must have identical bin edges, empirical/manual fill
    /// policy, and flow-constituent availability. The operation is atomic: an
    /// incompatible or non-finite result leaves this histogram unchanged.
    fn merge(&mut self, other: &PyHistogram) -> PyResult<()> {
        let mut merged = self.inner.clone();
        merged.merge(&other.inner).map_err(to_py_err)?;
        self.inner = merged;
        Ok(())
    }

    #[pyo3(signature = (other, *, independent=false))]
    /// Return the sum of two compatible histograms.
    fn add(&self, other: &PyHistogram, independent: bool) -> PyResult<Self> {
        let inner = if independent {
            self.inner.add_independent(&other.inner)
        } else {
            self.inner.add(&other.inner)
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (other, *, independent=false))]
    /// Return the difference of two compatible histograms.
    fn subtract(&self, other: &PyHistogram, independent: bool) -> PyResult<Self> {
        let inner = if independent {
            self.inner.subtract_independent(&other.inner)
        } else {
            self.inner.subtract(&other.inner)
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }

    /// Return a copy scaled by a finite factor.
    fn scaled(&self, factor: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.scaled(factor).map_err(to_py_err)?,
        })
    }

    fn __add__(&self, other: &PyHistogram) -> PyResult<Self> {
        self.add(other, false)
    }

    fn __sub__(&self, other: &PyHistogram) -> PyResult<Self> {
        self.subtract(other, false)
    }

    fn __mul__(&self, factor: f64) -> PyResult<Self> {
        self.scaled(factor)
    }

    fn __rmul__(&self, factor: f64) -> PyResult<Self> {
        self.scaled(factor)
    }

    #[getter]
    /// int: Number of regular bins.
    fn bins(&self) -> usize {
        self.inner.bins()
    }

    #[getter]
    /// tuple of float: Lower and upper histogram limits.
    fn limits(&self) -> (f64, f64) {
        self.inner.limits()
    }

    #[pyo3(signature = (*, include_flow=false))]
    /// Return the sum of bin weights.
    ///
    /// Parameters
    /// ----------
    /// include_flow : bool, default=False
    ///     Include underflow and overflow weights.
    fn total_weight(&self, include_flow: bool) -> f64 {
        if include_flow {
            self.inner.total_weight_with_flow()
        } else {
            self.inner.total_weight()
        }
    }

    /// Return the regular-bin index containing a value, or ``None`` for flow.
    fn bin_index(&self, value: f64) -> Option<usize> {
        self.inner.bin_index(value)
    }

    /// Return a regular bin's center, or ``None`` for an invalid index.
    fn bin_center(&self, index: usize) -> Option<f64> {
        self.inner.bin_center(index)
    }

    #[pyo3(signature = (*, include_flow=false))]
    /// Return a copy normalized to unit total weight.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If the selected total weight is zero or nonfinite.
    fn normalized(&self, include_flow: bool) -> PyResult<Self> {
        let inner = if include_flow {
            self.inner.normalized_with_flow()
        } else {
            self.inner.normalized()
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (*, signed=false))]
    /// Convert bin weights to a probability density.
    ///
    /// Parameters
    /// ----------
    /// signed : bool, default=False
    ///     Preserve a signed total instead of requiring positive normalization.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If normalization is undefined or a bin width is invalid.
    fn density(&self, signed: bool) -> PyResult<Self> {
        let inner = if signed {
            self.inner.signed_density()
        } else {
            self.inner.density()
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }
}

impl_json_methods!(PyHistogram);

#[pyclass(name = "JointHistogramDiagnostics", module = "laddu", frozen)]
#[derive(Clone)]
/// Aggregate diagnostics for events excluded from a joint histogram.
pub struct PyJointHistogramDiagnostics {
    pub(crate) inner: JointHistogramDiagnostics,
}

#[pymethods]
impl PyJointHistogramDiagnostics {
    #[getter]
    fn nonfinite_count(&self) -> u64 {
        self.inner.nonfinite_count()
    }
    #[getter]
    fn nonfinite_weight(&self) -> f64 {
        self.inner.nonfinite_weight()
    }
    #[getter]
    fn out_of_range_count(&self) -> u64 {
        self.inner.out_of_range_count()
    }
    #[getter]
    fn out_of_range_weight(&self) -> f64 {
        self.inner.out_of_range_weight()
    }
}

#[pyclass(name = "JointHistogram", module = "laddu")]
#[derive(Clone)]
/// An N-dimensional empirical histogram with row-major flattened values.
pub struct PyJointHistogram {
    pub(crate) inner: JointHistogram,
}

#[pymethods]
impl PyJointHistogram {
    #[getter]
    fn axes(&self) -> Vec<Vec<f64>> {
        self.inner.axes().to_vec()
    }
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        joint_array(py, self.inner.shape(), self.inner.values().to_vec())
    }
    #[getter]
    fn errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        joint_array(py, self.inner.shape(), self.inner.errors())
    }
    #[getter]
    fn reported_errors<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArrayDyn<f64>>>> {
        self.inner
            .reported_errors()
            .map(|values| joint_array(py, self.inner.shape(), values))
            .transpose()
    }
    #[getter]
    fn uncertainty_status(&self) -> &'static str {
        uncertainty_status_name(self.inner.uncertainty_status())
    }
    #[getter]
    fn squared_weight_constituents<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        joint_array(
            py,
            self.inner.shape(),
            self.inner.sum_squared_weights().to_vec(),
        )
    }
    #[getter]
    fn diagnostics(&self) -> PyJointHistogramDiagnostics {
        PyJointHistogramDiagnostics {
            inner: self.inner.diagnostics().clone(),
        }
    }
    /// Merge a compatible histogram filled from a disjoint event partition.
    fn merge(&mut self, other: &PyJointHistogram) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(to_py_err)
    }
    #[pyo3(signature = (other, *, independent=false))]
    fn add(&self, other: &PyJointHistogram, independent: bool) -> PyResult<Self> {
        let inner = if independent {
            self.inner.add_independent(&other.inner)
        } else {
            self.inner.add(&other.inner)
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }
    #[pyo3(signature = (other, *, independent=false))]
    fn subtract(&self, other: &PyJointHistogram, independent: bool) -> PyResult<Self> {
        let inner = if independent {
            self.inner.subtract_independent(&other.inner)
        } else {
            self.inner.subtract(&other.inner)
        };
        Ok(Self {
            inner: inner.map_err(to_py_err)?,
        })
    }
    fn scaled(&self, factor: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.scaled(factor).map_err(to_py_err)?,
        })
    }
    fn __add__(&self, other: &PyJointHistogram) -> PyResult<Self> {
        self.add(other, false)
    }
    fn __sub__(&self, other: &PyJointHistogram) -> PyResult<Self> {
        self.subtract(other, false)
    }
    fn __mul__(&self, factor: f64) -> PyResult<Self> {
        self.scaled(factor)
    }
    fn __rmul__(&self, factor: f64) -> PyResult<Self> {
        self.scaled(factor)
    }
}

fn uncertainty_status_name(
    status: laddu_physics::histogram::HistogramUncertaintyStatus,
) -> &'static str {
    match status {
        laddu_physics::histogram::HistogramUncertaintyStatus::Available => "available",
        laddu_physics::histogram::HistogramUncertaintyStatus::UnavailableCovariance => {
            "unavailable_covariance"
        }
    }
}

fn joint_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    ArrayD::from_shape_vec(IxDyn(shape), values)
        .map(|array| array.into_pyarray(py))
        .map_err(|error| PyValueError::new_err(format!("invalid joint histogram shape: {error}")))
}

impl_json_methods!(PyJointHistogram);
