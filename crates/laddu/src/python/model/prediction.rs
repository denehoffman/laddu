//! Prediction from named draws or the local covariance of a fit.

use laddu_data::data::Dataset;
use laddu_expr::{ValueKind, parameters::ParamValues};
use laddu_runtime::{Execution, PreparedModel, ValueGradient};
use num::complex::Complex64;
use numpy::{Element, PyArray1, PyArray2, ndarray::Array2};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyMemoryError, PyValueError},
    prelude::*,
};

use super::{PyDataset, PyEnsemble, PyExecution, PyModel, to_py_err};
use crate::python::fit::{PyFitResult, parameter_indices};

impl PyModel {
    pub(super) fn evaluate_ensemble<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&PyDataset>,
        ensemble: &PyEnsemble,
        execution: &PyExecution,
        real: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let indices = parameter_indices(ensemble.inner.parameter_names(), &self.parameter_names())?;
        if dataset.is_none() {
            self.validate_without_dataset(execution.inner.requested_device())?;
        }
        let layout = self.inner.params();
        let draws = ensemble.inner.draws();
        // Validate the full parameter set before opening a streaming source.
        let parameters = py.detach(|| {
            draws
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let free: Vec<_> = indices.iter().map(|&k| row[k]).collect();
                    layout
                        .validate_free_values_classified(&free)
                        .map_err(|err| to_py_err(format!("ensemble draw {i}: {err}")))?;
                    layout.values(&free).map_err(to_py_err)
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let plan = PreparedModel::prepare(&self.inner, &execution.inner).map_err(to_py_err)?;
        let Some(dataset) = dataset else {
            let values = py
                .detach(|| match &plan {
                    PreparedModel::Cpu(cpu) => parameters
                        .iter()
                        .map(|p| cpu.evaluate(p))
                        .collect::<laddu_runtime::RuntimeResult<Vec<_>>>(),
                    #[cfg(feature = "wgpu")]
                    PreparedModel::Wgpu(_) => Err(laddu_runtime::RuntimeError::Wgpu(
                        "model evaluation without a dataset is not supported by the GPU backend"
                            .into(),
                    )),
                })
                .map_err(to_py_err)?;
            return if real {
                Ok(PyArray1::from_iter(py, values.iter().map(|z| z.re)).into_any())
            } else {
                Ok(PyArray1::from_vec(py, values).into_any())
            };
        };
        let dataset = &dataset.inner;
        let execution = &execution.inner;
        if real {
            let array =
                py.detach(|| evaluate_batches(&plan, execution, dataset, &parameters, |z| z.re))?;
            Ok(PyArray2::from_owned_array(py, array).into_any())
        } else {
            let array =
                py.detach(|| evaluate_batches(&plan, execution, dataset, &parameters, |z| z))?;
            Ok(PyArray2::from_owned_array(py, array).into_any())
        }
    }
}

// Append event-major blocks in a single traversal, even when the row count is
// unknown. Reversing the two axes changes only strides, without a second copy.
fn evaluate_batches<T: Element + Copy + Default + Send>(
    plan: &PreparedModel,
    execution: &Execution,
    dataset: &Dataset,
    parameters: &[ParamValues],
    convert: fn(Complex64) -> T,
) -> PyResult<Array2<T>> {
    let draws = parameters.len();
    let mut output = Vec::new();
    for batch in dataset.batches().map_err(to_py_err)? {
        let batch = batch.map_err(to_py_err)?;
        let _workspace = execution
            .host_memory()
            .reserve(plan.batch_memory_estimate(batch.len()) as u64)
            .map_err(to_py_err)?;
        let offset = output.len();
        let count = draws
            .checked_mul(batch.len())
            .ok_or_else(|| PyMemoryError::new_err("ensemble output size overflow"))?;
        output
            .try_reserve(count)
            .map_err(|err| PyMemoryError::new_err(err.to_string()))?;
        output.resize(offset + count, T::default());
        let block = &mut output[offset..];
        plan.visit_batch_many(execution, parameters, &batch, |i, values| {
            for (row, &value) in block.chunks_exact_mut(draws).zip(values) {
                row[i] = convert(value);
            }
            Ok(())
        })
        .map_err(to_py_err)?;
    }
    let events = output.len() / draws;
    Ok(Array2::from_shape_vec((events, draws), output)
        .map_err(to_py_err)?
        .reversed_axes())
}

#[pymethods]
impl PyModel {
    /// Propagate a fit covariance through a real scalar model to first order.
    ///
    /// The returned pair contains the prediction and its pointwise standard
    /// error, as floats without a dataset or one-dimensional arrays with one.
    /// Only fit uncertainty is included. Measurement noise is excluded.
    /// Parameters and both covariance axes are selected by name. A simultaneous
    /// fit may contain additional parameters. Use a real expression such as
    /// ``amplitude.norm_sqr()`` or ``amplitude.real`` for complex amplitudes.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the model is complex, the covariance is unavailable, or propagation fails.
    /// KeyError
    ///     If a free model parameter is absent from the fit.
    #[pyo3(signature = (dataset=None, *, fit, execution=None, real=true) -> "tuple[float | numpy.typing.NDArray[numpy.float64], float | numpy.typing.NDArray[numpy.float64]]")]
    fn evaluate_with_uncertainty<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&PyDataset>,
        fit: &PyFitResult,
        execution: Option<&PyExecution>,
        real: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if !real
            || !self
                .inner
                .node_facts(self.inner.graph().root())
                .is_some_and(|facts| facts.value_kind == ValueKind::Real)
        {
            return Err(PyValueError::new_err(
                "uncertainty propagation requires a real scalar expression and real=True",
            ));
        }
        let indices = parameter_indices(fit.inner.parameter_names(), &self.parameter_names())?;
        let free: Vec<_> = indices.iter().map(|&i| fit.inner.values()[i]).collect();
        self.inner
            .params()
            .validate_free_values_classified(&free)
            .map_err(to_py_err)?;
        let covariance = match fit.inner.covariance() {
            Some(cov) => cov,
            None if indices.is_empty() => &[],
            None => return Err(PyValueError::new_err("fit covariance is unavailable")),
        };
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let evaluations = self.gradient_evaluations(py, dataset, &free, &execution)?;
        let errors = py.detach(|| {
            evaluations
                .iter()
                .map(|e| standard_error(e, covariance, &indices))
                .collect::<PyResult<Vec<_>>>()
        })?;
        if dataset.is_none() {
            return Ok((
                evaluations[0].value().re.into_bound_py_any(py)?,
                errors[0].into_bound_py_any(py)?,
            ));
        }
        Ok((
            PyArray1::from_iter(py, evaluations.iter().map(|e| e.value().re)).into_any(),
            PyArray1::from_vec(py, errors).into_any(),
        ))
    }
}

fn standard_error(
    evaluation: &ValueGradient,
    covariance: &[Vec<f64>],
    indices: &[usize],
) -> PyResult<f64> {
    let gradient = evaluation.gradient();
    let mut variance = 0.0;
    let mut scale = 0.0;
    for (g, &i) in gradient.iter().zip(indices) {
        for (h, &j) in gradient.iter().zip(indices) {
            let term = g.re * covariance[i][j] * h.re;
            variance += term;
            scale += term.abs();
        }
    }
    // Only tolerate roundoff in a quadratic form with cancelling terms.
    let tolerance = f64::EPSILON * (indices.len() as f64).powi(2) * scale;
    if !variance.is_finite() || !scale.is_finite() || variance < -tolerance {
        return Err(PyValueError::new_err(
            "propagated variance is negative or non-finite",
        ));
    }
    Ok(variance.max(0.0).sqrt())
}
