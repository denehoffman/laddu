use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

mod bounded;
mod profile;
pub use bounded::{PyBoundedFitConfig, PyBoundedFitResult};
pub use profile::PyProfileResult;
pub use solvers::PyLeastSquaresResult;

use laddu_fit::{
    AnalysisSnapshot, BoundFitState, FitArtifact, FitEnsembleArtifact, FitError, FitOutcome,
    FitProblem, InformationCriteria, MinimizationResult,
    ganesh::{
        Bounds, NalgebraProvider, Vector,
        algorithms::{
            gradient::{
                Adam, AdamConfig, AdamEMATerminator, ConjugateGradient,
                ConjugateGradientGTerminator, GradientStatus, LBFGSB, LBFGSBConfig,
                LBFGSBFTerminator, LBFGSBGTerminator, LBFGSBInfNormGTerminator, TrustRegion,
                TrustRegionGTerminator,
            },
            gradient_free::{
                CMAES, CMAESConditionCovTerminator, CMAESEqualFunValuesTerminator,
                CMAESNoEffectAxisTerminator, CMAESNoEffectCoordTerminator, CMAESSigmaTerminator,
                CMAESStagnationTerminator, CMAESTolFunTerminator, CMAESTolXTerminator,
                CMAESTolXUpTerminator, DifferentialEvolution, GradientFreeStatus, NelderMead,
                NelderMeadFTerminator, NelderMeadXTerminator, SimulatedAnnealing,
                SimulatedAnnealingTerminator,
            },
            mcmc::{
                AIES, AIESConfig, AutocorrelationTerminator, ESS, ESSConfig, EnsembleStatus, HMC,
                ParallelEnsemble,
            },
            particles::PSO,
        },
        core::{Callbacks, DebugObserver, EvaluationBudget, MaxSteps, ProgressObserver},
        error::GaneshError,
        python::{
            PyAIESConfig, PyAIESInit, PyAdamConfig, PyAdamEMATerminator,
            PyAutocorrelationTerminator, PyCMAESConditionCovTerminator, PyCMAESConfig,
            PyCMAESEqualFunValuesTerminator, PyCMAESNoEffectAxisTerminator,
            PyCMAESNoEffectCoordTerminator, PyCMAESSigmaTerminator, PyCMAESStagnationTerminator,
            PyCMAESTolFunTerminator, PyCMAESTolXTerminator, PyCMAESTolXUpTerminator,
            PyConjugateGradientConfig, PyConjugateGradientGTerminator, PyDebugObserver,
            PyDifferentialEvolutionConfig, PyESSConfig, PyESSInit, PyHMCConfig, PyLBFGSBConfig,
            PyLBFGSBFTerminator, PyLBFGSBGTerminator, PyLBFGSBInfNormGTerminator,
            PyLevenbergMarquardtConfig, PyMCMCSummary, PyMaxSteps, PyMinimizationSummary,
            PyNelderMeadConfig, PyNelderMeadFTerminator, PyNelderMeadXTerminator, PyPSOConfig,
            PyProgressObserver, PyProjectedGradientConfig, PySimulatedAnnealingConfig,
            PySimulatedAnnealingTerminator, PyTrustRegionConfig, PyTrustRegionGTerminator,
            PyVectorInit, PythonCallbackBundle, process_with_python_callbacks,
        },
        traits::{
            Algorithm, CostFunction, DifferentiableLogDensity, Gradient, LogDensity,
            SupportsParameterNames, Transform,
        },
    },
};
use laddu_likelihood::{
    BootstrapFitError, Ensemble, Likelihood, LikelihoodEvaluation, Objective, StochasticObjective,
};
use numpy::{PyArray1, PyArray2};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyDict, PyInt, PyMapping},
};

use super::{
    cross_section::{PyCrossSection, PyEnsemble, PyLuminosity, PyYield},
    data::PyDataset,
    error::{
        BootstrapFitError as PyBootstrapFitError, FitDomainError, ReplicaDidNotConverge, to_py_err,
        to_py_fit_err,
    },
    interval::parameter_box,
    likelihood::{PyLikelihood, free_values},
};

#[pyclass(name = "InformationCriteria", module = "laddu", frozen)]
#[derive(Clone, Copy)]
/// AIC, BIC, and their inputs. Addition combines independent fits with disjoint free parameters.
pub struct PyInformationCriteria {
    inner: InformationCriteria,
}

#[pymethods]
impl PyInformationCriteria {
    #[new]
    fn new(data_objective: f64, n_free_parameters: usize, n_observations: usize) -> PyResult<Self> {
        InformationCriteria::new(data_objective, n_free_parameters, n_observations)
            .map(|inner| Self { inner })
            .ok_or_else(|| PyValueError::new_err("data_objective must be finite"))
    }

    #[getter]
    /// Data likelihood in ``-2 ln L`` units at the fitted parameters, excluding penalties.
    fn data_objective(&self) -> f64 {
        self.inner.data_objective()
    }

    #[getter]
    /// Number of free parameters used in the information criteria.
    fn n_free_parameters(&self) -> usize {
        self.inner.n_free_parameters()
    }

    #[getter]
    /// Number of observed event rows before weighting plus independent auxiliary measurements.
    fn n_observations(&self) -> usize {
        self.inner.n_observations()
    }

    #[getter]
    /// Akaike information criterion, or None if there are no observations.
    fn aic(&self) -> Option<f64> {
        self.inner.aic()
    }

    #[getter]
    /// Bayesian information criterion, or None if there are no observations.
    fn bic(&self) -> Option<f64> {
        self.inner.bic()
    }

    fn __add__(&self, other: &Self) -> PyResult<Self> {
        self.inner
            .checked_add(other.inner)
            .map(|inner| Self { inner })
            .ok_or_else(|| {
                PyOverflowError::new_err("combined information criteria inputs overflow")
            })
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if other.is_exact_instance_of::<PyInt>() && other.extract::<i64>().ok() == Some(0) {
            Ok((*self).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(py.NotImplemented())
        }
    }
}

#[pyclass(name = "FitResult", module = "laddu", frozen)]
#[derive(Clone)]
/// Stable result of deterministic minimization owned by `laddu`.
pub struct PyFitResult {
    pub(super) inner: MinimizationResult,
    // The optimizer can store bounds in transformed coordinates. Preserve
    // explicit external overrides for conditional fits.
    bounds: Option<FitBox>,
}

/// Select the coordinates of one model from a possibly larger simultaneous fit.
pub(super) fn parameter_indices(available: &[String], names: &[String]) -> PyResult<Vec<usize>> {
    let mut by_name = HashMap::with_capacity(available.len());
    for (index, name) in available.iter().enumerate() {
        if by_name.insert(name, index).is_some() {
            return Err(PyValueError::new_err(format!(
                "ambiguous parameter '{name}'"
            )));
        }
    }
    names
        .iter()
        .map(|name| {
            by_name
                .get(name)
                .copied()
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.clone()))
        })
        .collect()
}

impl PyFitResult {
    fn selected_matrix<'py>(
        &self,
        py: Python<'py>,
        names: &[String],
        correlation: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let indices = parameter_indices(self.inner.parameter_names(), names)?;
        let cov = self
            .inner
            .covariance()
            .ok_or_else(|| PyValueError::new_err("fit covariance is unavailable"))?;
        let matrix =
            numpy::ndarray::Array2::from_shape_fn((indices.len(), indices.len()), |(i, j)| {
                let (r, c) = (indices[i], indices[j]);
                if !correlation {
                    cov[r][c]
                } else if cov[r][r] > 0.0 && cov[c][c] > 0.0 {
                    cov[r][c] / cov[r][r].sqrt() / cov[c][c].sqrt()
                } else {
                    f64::NAN
                }
            });
        Ok(PyArray2::from_owned_array(py, matrix))
    }

    fn from_summary(
        summary: laddu_fit::ganesh::core::MinimizationSummary,
        parameter_names: &[String],
        likelihood: &Likelihood,
        bounds: Option<FitBox>,
    ) -> Result<Self, FitError> {
        Ok(Self {
            bounds,
            inner: MinimizationResult::from_objective(summary, likelihood, parameter_names)?
                .with_likelihood_fingerprint(likelihood.artifact_fingerprint_v1())
                .with_strong_compatibility(likelihood.artifact_compatibility_is_strong()),
        })
    }
}

#[pyclass(name = "BootstrapFitResult", module = "laddu", frozen)]
/// Partial bootstrap results indexed by original draw ID and resample seed.
pub struct PyBootstrapFitResult {
    ensemble: Option<PyEnsemble>,
    successes: Vec<(usize, u64, PyFitResult)>,
    failures: Vec<(usize, u64, PyErr)>,
}

#[pymethods]
impl PyBootstrapFitResult {
    /// Paired successful draws, or None when every replica failed.
    #[getter]
    fn ensemble(&self) -> Option<PyEnsemble> {
        self.ensemble.clone()
    }

    /// Ordered (draw ID, resample seed, fit) records.
    #[getter]
    fn successes(&self) -> Vec<(usize, u64, PyFitResult)> {
        self.successes.clone()
    }

    /// Ordered (draw ID, resample seed, exception) records.
    #[getter]
    fn failures(&self, py: Python<'_>) -> Vec<(usize, u64, Py<PyAny>)> {
        self.failures
            .iter()
            .map(|(index, seed, error)| {
                (*index, *seed, error.clone_ref(py).into_value(py).into_any())
            })
            .collect()
    }
}

fn bootstrap_error(py: Python<'_>, error: BootstrapFitError<PyErr>) -> PyErr {
    match error {
        BootstrapFitError::Likelihood(error) => to_py_err(error),
        BootstrapFitError::Fit {
            index,
            seed,
            source,
        } => {
            let error = PyBootstrapFitError::new_err(format!(
                "bootstrap fit {index} (resample seed {seed}) failed: {source}"
            ));
            let value = error.value(py);
            if let Err(error) = value
                .setattr("draw_id", index)
                .and_then(|()| value.setattr("seed", seed))
            {
                return error;
            }
            error.set_cause(py, Some(source));
            error
        }
    }
}

#[pymethods]
impl PyFitResult {
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.values().to_vec())
    }
    #[getter]
    fn named_parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let output = PyDict::new(py);
        for (name, value) in self.inner.parameter_names().iter().zip(self.inner.values()) {
            output.set_item(name, value)?;
        }
        Ok(output)
    }

    /// Fitted values in the requested name order, including any subset of a joint fit.
    #[pyo3(signature = (names: "Sequence[str]") -> "numpy.typing.NDArray[numpy.float64]")]
    fn values_for<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let indices = parameter_indices(self.inner.parameter_names(), &names)?;
        Ok(PyArray1::from_iter(
            py,
            indices.into_iter().map(|i| self.inner.values()[i]),
        ))
    }

    /// Physical covariance with both axes in the requested name order.
    /// Raises ValueError when covariance estimation was skipped or failed.
    #[pyo3(signature = (names: "Sequence[str]") -> "numpy.typing.NDArray[numpy.float64]")]
    fn covariance_for<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.selected_matrix(py, &names, false)
    }

    /// Correlations in the requested name order. Zero-variance entries are NaN.
    /// Raises ValueError when covariance estimation was skipped or failed.
    #[pyo3(signature = (names: "Sequence[str]") -> "numpy.typing.NDArray[numpy.float64]")]
    fn correlation_for<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.selected_matrix(py, &names, true)
    }

    /// Correlations in fit order, or None without a covariance matrix.
    #[getter]
    fn correlation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        self.inner
            .covariance()
            .map(|_| self.selected_matrix(py, self.inner.parameter_names(), true))
            .transpose()
    }

    /// Physical standard errors by parameter name, or None if unavailable.
    #[getter]
    fn named_errors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(errors) = self.inner.standard_errors() else {
            return Ok(None);
        };
        let result = PyDict::new(py);
        for (name, err) in self.inner.parameter_names().iter().zip(errors) {
            result.set_item(name, err)?;
        }
        Ok(Some(result))
    }

    #[getter]
    /// Final objective in the ``-2 ln L`` convention.
    fn objective(&self) -> f64 {
        self.inner.objective()
    }
    #[getter]
    /// Information criteria and their inputs, or None if unavailable.
    fn information_criteria(&self) -> Option<PyInformationCriteria> {
        self.inner
            .information_criteria()
            .map(|inner| PyInformationCriteria { inner })
    }
    #[getter]
    /// Akaike information criterion at the fitted endpoint, or None if unavailable.
    fn aic(&self) -> Option<f64> {
        self.inner.aic()
    }
    #[getter]
    /// Bayesian information criterion using the observation count, or None if unavailable.
    fn bic(&self) -> Option<f64> {
        self.inner.bic()
    }
    #[getter]
    fn outcome(&self) -> &'static str {
        match self.inner.outcome() {
            FitOutcome::Converged => "converged",
            FitOutcome::NotConverged => "not_converged",
        }
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged()
    }
    #[getter]
    fn terminal_message(&self) -> &str {
        self.inner.terminal_message()
    }
    #[getter]
    fn stop_reason(&self) -> Option<&'static str> {
        self.inner
            .raw_ganesh_summary()
            .message
            .stop_reason()
            .map(|reason| reason.as_str())
    }
    #[getter]
    fn completed_steps(&self) -> Option<usize> {
        self.inner.raw_ganesh_summary().message.completed_steps()
    }
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        Ok(self
            .inner
            .covariance()
            .map(|matrix| PyArray2::from_vec2(py, matrix))
            .transpose()?)
    }
    #[getter]
    fn standard_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .standard_errors()
            .map(|values| PyArray1::from_vec(py, values.to_vec()))
    }
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let diagnostics = self.inner.diagnostics();
        let output = PyDict::new(py);
        output.set_item("function_evaluations", diagnostics.function_evaluations())?;
        output.set_item("gradient_evaluations", diagnostics.gradient_evaluations())?;
        output.set_item("hessian_evaluations", diagnostics.hessian_evaluations())?;
        Ok(output)
    }
    #[getter]
    /// Unchanged ganesh result, whose inverse-Hessian covariance is half the
    /// physical covariance reported by this FitResult for ``-2 ln L``.
    fn raw(&self) -> PyMinimizationSummary {
        self.inner.raw_ganesh_summary().clone().into()
    }
    fn artifact(&self) -> PyResult<PyFitArtifact> {
        self.inner
            .artifact()
            .map(|inner| PyFitArtifact { inner })
            .map_err(to_py_err)
    }
}

#[pyclass(name = "FitArtifact", module = "laddu", frozen)]
#[derive(Clone)]
/// Dataset-free, versioned fit artifact.
pub struct PyFitArtifact {
    inner: FitArtifact,
}
#[pymethods]
impl PyFitArtifact {
    #[staticmethod]
    fn load(path: std::path::PathBuf) -> PyResult<Self> {
        FitArtifact::load(path)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }
    #[pyo3(signature = (path, *, overwrite=false))]
    fn save(&self, path: std::path::PathBuf, overwrite: bool) -> PyResult<()> {
        self.inner.save(path, overwrite).map_err(to_py_err)
    }
    fn with_ensemble(&self, ensemble: &PyEnsemble) -> PyResult<Self> {
        self.inner
            .clone()
            .with_ensemble(&ensemble.inner)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }
    fn with_failed_replicas(&self, failures: Vec<(usize, Option<u64>, String)>) -> PyResult<Self> {
        self.inner
            .clone()
            .with_failed_replicas(
                failures
                    .into_iter()
                    .map(|(index, seed, message)| laddu_fit::FailedReplica {
                        index,
                        seed,
                        message,
                    })
                    .collect(),
            )
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }
    #[getter]
    fn ensemble(&self) -> Option<PyFitEnsembleArtifact> {
        self.inner
            .ensemble()
            .cloned()
            .map(|inner| PyFitEnsembleArtifact { inner })
    }
    #[pyo3(signature = (likelihood, term_name, *, generated_mc))]
    /// Bind explicitly, then reconstruct a yield context without optimization.
    fn yield_context(
        &self,
        likelihood: &PyLikelihood,
        term_name: &str,
        generated_mc: &PyDataset,
    ) -> PyResult<PyYield> {
        let bound = self.inner.bind(&likelihood.inner).map_err(to_py_err)?;
        let ensemble = self
            .inner
            .ensemble()
            .map(|ensemble| ensemble.to_ensemble_for(&likelihood.inner))
            .transpose()
            .map_err(to_py_err)?;
        laddu_likelihood::Yield::with_ensemble(
            std::sync::Arc::clone(&likelihood.inner),
            term_name,
            generated_mc.inner.clone(),
            bound.values().to_vec(),
            ensemble,
        )
        .map(Into::into)
        .map_err(to_py_err)
    }
    #[pyo3(signature = (likelihood, term_name, *, generated_mc, luminosity))]
    /// Bind the stored fit values and evaluate the fitted generated-MC cross section.
    fn cross_section(
        &self,
        likelihood: &PyLikelihood,
        term_name: &str,
        generated_mc: &PyDataset,
        luminosity: &PyLuminosity,
    ) -> PyResult<PyCrossSection> {
        let bound = self.inner.bind(&likelihood.inner).map_err(to_py_err)?;
        let ensemble = self
            .inner
            .ensemble()
            .map(|ensemble| ensemble.to_ensemble_for(&likelihood.inner))
            .transpose()
            .map_err(to_py_err)?;
        likelihood
            .inner
            .cross_section(
                term_name,
                generated_mc.inner.clone(),
                luminosity.inner.clone(),
                bound.values().to_vec(),
                ensemble,
            )
            .map(|inner| PyCrossSection { inner })
            .map_err(to_py_err)
    }
    #[getter]
    fn artifact_kind(&self) -> &str {
        self.inner.artifact_kind()
    }
    #[getter]
    fn schema_version(&self) -> u32 {
        self.inner.schema_version()
    }
    #[getter]
    fn laddu_version(&self) -> &str {
        self.inner.laddu_version()
    }
    #[getter]
    fn fingerprint_version(&self) -> u32 {
        self.inner.fingerprint_version()
    }
    #[getter]
    fn likelihood_fingerprint(&self) -> &str {
        self.inner.likelihood_fingerprint()
    }
    #[getter]
    fn strong_compatibility(&self) -> bool {
        self.inner.strong_compatibility()
    }
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.values().to_vec())
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective()
    }
    #[getter]
    /// Stored information criteria and their inputs, or None if unavailable.
    fn information_criteria(&self) -> Option<PyInformationCriteria> {
        self.inner
            .information_criteria()
            .map(|inner| PyInformationCriteria { inner })
    }
    #[getter]
    /// Stored Akaike information criterion, or None if unavailable.
    fn aic(&self) -> Option<f64> {
        self.inner.aic()
    }
    #[getter]
    /// Stored Bayesian information criterion, or None if unavailable.
    fn bic(&self) -> Option<f64> {
        self.inner.bic()
    }
    #[getter]
    fn outcome(&self) -> &'static str {
        match self.inner.outcome() {
            FitOutcome::Converged => "converged",
            FitOutcome::NotConverged => "not_converged",
        }
    }
    #[getter]
    fn terminal_message(&self) -> &str {
        self.inner.terminal_message()
    }
    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let diagnostics = self.inner.diagnostics();
        let output = PyDict::new(py);
        output.set_item("function_evaluations", diagnostics.function_evaluations())?;
        output.set_item("gradient_evaluations", diagnostics.gradient_evaluations())?;
        output.set_item("hessian_evaluations", diagnostics.hessian_evaluations())?;
        Ok(output)
    }
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        Ok(self
            .inner
            .covariance()
            .map(|matrix| PyArray2::from_vec2(py, matrix))
            .transpose()?)
    }
    #[getter]
    fn standard_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .standard_errors()
            .map(|values| PyArray1::from_vec(py, values.to_vec()))
    }
    fn bind(&self, likelihood: &PyLikelihood) -> PyResult<PyBoundFitState> {
        self.inner
            .bind(&likelihood.inner)
            .map(|inner| PyBoundFitState { inner })
            .map_err(to_py_err)
    }
    fn bind_with_parameter_map(
        &self,
        likelihood: &PyLikelihood,
        mapping: HashMap<String, String>,
    ) -> PyResult<PyBoundFitState> {
        self.inner
            .bind_with_parameter_map(&likelihood.inner, &mapping)
            .map(|inner| PyBoundFitState { inner })
            .map_err(to_py_err)
    }
}

#[pyclass(name = "FitEnsembleArtifact", module = "laddu", frozen)]
#[derive(Clone)]
/// Dataset-free ordered ensemble contents and pairing identity.
pub struct PyFitEnsembleArtifact {
    inner: FitEnsembleArtifact,
}
#[pymethods]
impl PyFitEnsembleArtifact {
    #[getter]
    fn source_id(&self) -> u64 {
        self.inner.source_id()
    }
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }
    #[getter]
    fn draws(&self) -> Vec<Vec<f64>> {
        self.inner.draws().to_vec()
    }
    #[getter]
    fn draw_ids(&self) -> Vec<u64> {
        self.inner.draw_ids().to_vec()
    }
    #[getter]
    fn bootstrap_seed(&self) -> Option<u64> {
        self.inner.bootstrap_seed()
    }
    #[getter]
    fn requires_external_datasets(&self) -> bool {
        self.inner.requires_external_datasets()
    }
    #[getter]
    fn failures(&self) -> Vec<(usize, Option<u64>, String)> {
        self.inner
            .failures()
            .iter()
            .map(|failure| (failure.index, failure.seed, failure.message.clone()))
            .collect()
    }
    fn to_ensemble(&self) -> PyResult<PyEnsemble> {
        self.inner
            .to_parameter_ensemble()
            .map(|inner| PyEnsemble { inner })
            .map_err(to_py_err)
    }
}

#[pyclass(name = "BoundFitState", module = "laddu", frozen)]
#[derive(Clone)]
/// Fit state validated and reordered for a reconstructed likelihood.
pub struct PyBoundFitState {
    inner: BoundFitState,
}

#[pyclass(name = "AnalysisSnapshot", module = "laddu")]
#[derive(Default)]
/// Passive object graph for shared fit-artifact references.
pub struct PyAnalysisSnapshot {
    fits: HashMap<String, Py<PyFitArtifact>>,
}
#[pymethods]
impl PyAnalysisSnapshot {
    #[new]
    fn new() -> Self {
        Self::default()
    }
    fn add_fit(&mut self, path: String, artifact: Py<PyFitArtifact>) -> PyResult<()> {
        if path.is_empty() || path.contains("..") {
            return Err(to_py_err(format!("invalid snapshot object path `{path}`")));
        }
        if self.fits.contains_key(&path) {
            return Err(to_py_err(format!(
                "duplicate snapshot object path `{path}`"
            )));
        }
        self.fits.insert(path, artifact);
        Ok(())
    }
    fn alias_fit(&mut self, py: Python<'_>, path: String, existing: &str) -> PyResult<()> {
        let artifact = self
            .fits
            .get(existing)
            .map(|artifact| artifact.clone_ref(py))
            .ok_or_else(|| to_py_err(format!("snapshot fit path `{existing}` is missing")))?;
        self.add_fit(path, artifact)
    }
    fn fit(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyFitArtifact>> {
        self.fits
            .get(path)
            .map(|artifact| artifact.clone_ref(py))
            .ok_or_else(|| to_py_err(format!("snapshot fit path `{path}` is missing")))
    }
    #[pyo3(signature = (path, *, overwrite=false))]
    fn save(&self, py: Python<'_>, path: std::path::PathBuf, overwrite: bool) -> PyResult<()> {
        let mut snapshot = AnalysisSnapshot::new();
        let mut shared = HashMap::<usize, Arc<FitArtifact>>::new();
        for (object_path, artifact) in &self.fits {
            let pointer = artifact.as_ptr() as usize;
            let inner = shared
                .entry(pointer)
                .or_insert_with(|| Arc::new(artifact.borrow(py).inner.clone()))
                .clone();
            snapshot
                .insert_fit(object_path.clone(), inner)
                .map_err(to_py_err)?;
        }
        snapshot.save(path, overwrite).map_err(to_py_err)
    }
    #[staticmethod]
    fn load(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let snapshot = AnalysisSnapshot::load(path).map_err(to_py_err)?;
        let mut fits = HashMap::new();
        let mut shared = HashMap::<usize, Py<PyFitArtifact>>::new();
        for object_path in snapshot.fit_paths() {
            let artifact = snapshot.fit(object_path).expect("path came from snapshot");
            let pointer = Arc::as_ptr(artifact) as usize;
            let object = if let Some(object) = shared.get(&pointer) {
                object.clone_ref(py)
            } else {
                let object = Py::new(
                    py,
                    PyFitArtifact {
                        inner: artifact.as_ref().clone(),
                    },
                )?;
                shared.insert(pointer, object.clone_ref(py));
                object
            };
            fits.insert(object_path.to_owned(), object);
        }
        Ok(Self { fits })
    }
}
#[pymethods]
impl PyBoundFitState {
    #[getter]
    fn parameter_names(&self) -> Vec<String> {
        self.inner.parameter_names().to_vec()
    }
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.values().to_vec())
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective()
    }
    #[getter]
    /// Preserved information criteria and inputs from the original fit, or None if unavailable.
    fn information_criteria(&self) -> Option<PyInformationCriteria> {
        self.inner
            .information_criteria()
            .map(|inner| PyInformationCriteria { inner })
    }
    #[getter]
    /// Preserved Akaike information criterion from the original fit.
    fn aic(&self) -> Option<f64> {
        self.inner.aic()
    }
    #[getter]
    /// Preserved Bayesian information criterion from the original fit.
    fn bic(&self) -> Option<f64> {
        self.inner.bic()
    }
    #[getter]
    fn outcome(&self) -> &'static str {
        match self.inner.outcome() {
            FitOutcome::Converged => "converged",
            FitOutcome::NotConverged => "not_converged",
        }
    }
    #[getter]
    fn migration(&self) -> Vec<(String, String)> {
        self.inner.migration().to_vec()
    }
}

#[derive(Clone)]
struct OwnedProblem {
    objective: Arc<Likelihood>,
    budget: Option<Arc<EvaluationBudget>>,
}

impl OwnedProblem {
    fn new(objective: Arc<Likelihood>, max_evaluations: Option<usize>) -> Self {
        Self {
            objective,
            budget: max_evaluations.map(EvaluationBudget::new).map(Arc::new),
        }
    }
    fn metadata(&self) -> FitProblem<'_, Likelihood, f64> {
        FitProblem::new(&self.objective)
    }
    fn external(x: &Vector) -> Vec<f64> {
        (0..x.len()).map(|index| x.get(index)).collect()
    }

    fn evaluate_counted<T>(
        &self,
        evaluate: impl FnOnce() -> Result<T, FitError>,
    ) -> Result<T, FitError> {
        match &self.budget {
            Some(budget) => budget.evaluate(evaluate).map_err(|error| match error {
                GaneshError::Evaluation(error) => error,
                GaneshError::EvaluationLimit { limit } => FitError::EvaluationLimit(limit),
                _ => unreachable!("the evaluation gate only returns callback and budget errors"),
            }),
            None => evaluate(),
        }
    }
}

impl CostFunction<f64, NalgebraProvider, (), FitError> for OwnedProblem {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, FitError> {
        self.evaluate_counted(|| Ok(self.objective.value(&Self::external(x))?))
    }

    fn is_recoverable_trial_error(&self, error: &FitError) -> bool {
        error.is_objective_domain()
    }

    fn exhausted_evaluation_limit(&self, error: &FitError) -> Option<usize> {
        match error {
            FitError::EvaluationLimit(limit) => Some(*limit),
            _ => None,
        }
    }
}

impl Gradient<f64, NalgebraProvider, (), FitError> for OwnedProblem {
    fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, FitError> {
        self.evaluate_counted(|| {
            Ok(Vector::from_vec(
                self.objective
                    .value_gradient(&Self::external(x))?
                    .gradient()
                    .to_vec(),
            ))
        })
    }

    fn evaluate_with_gradient(&self, x: &Vector, _: &()) -> Result<(f64, Vector), FitError> {
        self.evaluate_counted(|| {
            let evaluation = self.objective.value_gradient(&Self::external(x))?;
            Ok((
                evaluation.value(),
                Vector::from_vec(evaluation.gradient().to_vec()),
            ))
        })
    }
}

impl LogDensity<f64, NalgebraProvider, (), FitError> for OwnedProblem {
    fn log_density(&self, x: &Vector, _: &()) -> Result<f64, FitError> {
        let external = Self::external(x);
        if self
            .objective
            .parameter_layout()
            .validate_free_values(&external)
            .is_err()
        {
            return Ok(f64::NEG_INFINITY);
        }
        self.evaluate_counted(|| Ok(-0.5 * self.objective.value(&external)?))
    }

    fn exhausted_log_density_limit(&self, error: &FitError) -> Option<usize> {
        self.exhausted_evaluation_limit(error)
    }
}

impl DifferentiableLogDensity<f64, NalgebraProvider, (), FitError> for OwnedProblem {
    fn log_density_with_gradient(&self, x: &Vector, args: &()) -> Result<(f64, Vector), FitError> {
        self.evaluate_counted(|| self.metadata().log_density_with_gradient(x, args))
    }

    fn exhausted_log_density_limit(&self, error: &FitError) -> Option<usize> {
        self.exhausted_evaluation_limit(error)
    }
}

struct OwnedStochasticProblem {
    problem: OwnedProblem,
    fraction: f64,
    next_seed: AtomicU64,
    cache: parking_lot::Mutex<Option<(Vec<f64>, LikelihoodEvaluation)>>,
}

impl OwnedStochasticProblem {
    fn evaluation(&self, x: &Vector, consume: bool) -> Result<LikelihoodEvaluation, FitError> {
        let values = OwnedProblem::external(x);
        let mut cache = self.cache.lock();
        if let Some((point, evaluation)) = cache.as_ref()
            && point == &values
        {
            let evaluation = evaluation.clone();
            if consume {
                *cache = None;
            }
            return Ok(evaluation);
        }
        let evaluation = self.problem.evaluate_counted(|| {
            let seed = self.next_seed.fetch_add(1, Ordering::Relaxed);
            Ok(self
                .problem
                .objective
                .stochastic_value_gradient(&values, self.fraction, seed)?)
        })?;
        *cache = if consume {
            None
        } else {
            Some((values, evaluation.clone()))
        };
        Ok(evaluation)
    }
}

impl CostFunction<f64, NalgebraProvider, (), FitError> for OwnedStochasticProblem {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, FitError> {
        Ok(self.evaluation(x, false)?.value())
    }

    fn exhausted_evaluation_limit(&self, error: &FitError) -> Option<usize> {
        self.problem.exhausted_evaluation_limit(error)
    }
}

impl Gradient<f64, NalgebraProvider, (), FitError> for OwnedStochasticProblem {
    fn gradient(&self, x: &Vector, _: &()) -> Result<Vector, FitError> {
        Ok(Vector::from_vec(
            self.evaluation(x, true)?.gradient().to_vec(),
        ))
    }

    fn evaluate_with_gradient(&self, x: &Vector, _: &()) -> Result<(f64, Vector), FitError> {
        let evaluation = self.evaluation(x, true)?;
        Ok((
            evaluation.value(),
            Vector::from_vec(evaluation.gradient().to_vec()),
        ))
    }
}

fn initial_vector(likelihood: &Likelihood, initial: Option<&Bound<'_, PyAny>>) -> PyResult<Vector> {
    let values = match initial {
        None => likelihood.default_params(),
        Some(value) if value.extract::<PyRef<'_, PyVectorInit>>().is_ok() => value
            .extract::<PyRef<'_, PyVectorInit>>()?
            .to_rust()
            .to_vec(),
        Some(value) => free_values(likelihood, value)?,
    };
    likelihood
        .params()
        .validate_free_values_classified(&values)
        .map_err(to_py_err)?;
    Ok(Vector::from_vec(values))
}

// Convert callbacks against the selected algorithm so incompatible terminators
// fail before optimization, while Python callbacks retain exception propagation.
macro_rules! algorithm_callbacks {
    (@typed $algorithm:ident, $status:ident, $py:expr, $defaults:expr,
        $terminators:expr, $observers:expr; $($python:ident => $rust:ident),* $(,)?) => {{
        let callbacks = if $defaults {
            $algorithm::default_callbacks()
        } else {
            Callbacks::empty()
        };
        let mut bundle = callback_bundle::<$algorithm, _, $status, _, _>(
            $py, callbacks, Vec::new(), $observers
        )?;
        for terminator in $terminators {
            $(
                if let Ok(value) = terminator.bind($py).extract::<PyRef<'_, $python>>() {
                    bundle = bundle.with_terminator(
                        $rust::try_from(value.clone()).map_err(to_py_err)?
                    );
                    continue;
                }
            )*
            bundle = common_terminator($py, bundle, terminator)?;
        }
        Ok::<_, PyErr>(bundle)
    }};
    (Adam, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed Adam, GradientStatus, $py, $defaults, $terminators, $observers;
            PyAdamEMATerminator => AdamEMATerminator)
    };
    (ConjugateGradient, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed ConjugateGradient, GradientStatus, $py, $defaults, $terminators, $observers;
            PyConjugateGradientGTerminator => ConjugateGradientGTerminator)
    };
    (LBFGSB, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed LBFGSB, GradientStatus, $py, $defaults, $terminators, $observers;
            PyLBFGSBFTerminator => LBFGSBFTerminator, PyLBFGSBGTerminator => LBFGSBGTerminator, PyLBFGSBInfNormGTerminator => LBFGSBInfNormGTerminator)
    };
    (TrustRegion, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed TrustRegion, GradientStatus, $py, $defaults, $terminators, $observers;
            PyTrustRegionGTerminator => TrustRegionGTerminator)
    };
    (NelderMead, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed NelderMead, GradientFreeStatus, $py, $defaults, $terminators, $observers;
            PyNelderMeadFTerminator => NelderMeadFTerminator, PyNelderMeadXTerminator => NelderMeadXTerminator)
    };
    (CMAES, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed CMAES, GradientFreeStatus, $py, $defaults, $terminators, $observers;
            PyCMAESSigmaTerminator => CMAESSigmaTerminator, PyCMAESNoEffectAxisTerminator => CMAESNoEffectAxisTerminator, PyCMAESNoEffectCoordTerminator => CMAESNoEffectCoordTerminator, PyCMAESConditionCovTerminator => CMAESConditionCovTerminator, PyCMAESEqualFunValuesTerminator => CMAESEqualFunValuesTerminator, PyCMAESStagnationTerminator => CMAESStagnationTerminator, PyCMAESTolXUpTerminator => CMAESTolXUpTerminator, PyCMAESTolFunTerminator => CMAESTolFunTerminator, PyCMAESTolXTerminator => CMAESTolXTerminator)
    };
    (DifferentialEvolution, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed DifferentialEvolution, GradientFreeStatus, $py, $defaults, $terminators, $observers;
            )
    };
    (SimulatedAnnealing, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed SimulatedAnnealing, GradientFreeStatus, $py, $defaults, $terminators, $observers;
            PySimulatedAnnealingTerminator => SimulatedAnnealingTerminator)
    };
    (PSO, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed PSO, GradientFreeStatus, $py, $defaults, $terminators, $observers;
            )
    };
    (AIES, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed AIES, EnsembleStatus, $py, $defaults, $terminators, $observers;
            PyAutocorrelationTerminator => AutocorrelationTerminator)
    };
    (ESS, $py:expr, $defaults:expr, $terminators:expr, $observers:expr) => {
        algorithm_callbacks!(@typed ESS, EnsembleStatus, $py, $defaults, $terminators, $observers;
            PyAutocorrelationTerminator => AutocorrelationTerminator)
    };
}

mod solvers;

fn common_terminator<A, P, S, E, C>(
    py: Python<'_>,
    mut bundle: PythonCallbackBundle<A, P, S, (), E, C>,
    terminator: Py<PyAny>,
) -> PyResult<PythonCallbackBundle<A, P, S, (), E, C>>
where
    A: Algorithm<P, S, (), E, Config = C> + 'static,
    P: 'static,
    S: laddu_fit::ganesh::traits::Status + 'static,
    C: 'static,
    E: 'static,
{
    if let Ok(value) = terminator.bind(py).extract::<PyRef<'_, PyMaxSteps>>() {
        bundle = bundle.with_terminator(MaxSteps::from(*value));
    } else if terminator.bind(py).is_callable() {
        bundle = bundle.with_python_terminator(terminator);
    } else {
        return Err(PyTypeError::new_err(
            "terminators must match the selected ganesh algorithm, be ganesh.MaxSteps, or be Python callables",
        ));
    }
    Ok(bundle)
}

fn callback_bundle<A, P, S, E, C>(
    py: Python<'_>,
    callbacks: Callbacks<A, P, S, (), E, C>,
    terminators: Vec<Py<PyAny>>,
    observers: Vec<Py<PyAny>>,
) -> PyResult<PythonCallbackBundle<A, P, S, (), E, C>>
where
    A: Algorithm<P, S, (), E, Config = C> + 'static,
    P: 'static,
    S: laddu_fit::ganesh::traits::Status
        + laddu_fit::ganesh::traits::ProgressStatus
        + std::fmt::Debug
        + 'static,
    C: 'static,
    E: 'static,
{
    let mut bundle = PythonCallbackBundle::new(callbacks);
    for terminator in terminators {
        bundle = common_terminator(py, bundle, terminator)?;
    }
    for observer in observers {
        if let Ok(value) = observer.bind(py).extract::<PyRef<'_, PyProgressObserver>>() {
            bundle = bundle.with_run_observer(ProgressObserver::from(*value));
        } else if let Ok(value) = observer.bind(py).extract::<PyRef<'_, PyDebugObserver>>() {
            bundle = bundle.with_run_observer(DebugObserver::from(*value));
        } else if observer.bind(py).is_callable() {
            bundle = bundle.with_python_observer(observer);
        } else {
            return Err(PyTypeError::new_err(
                "observers must be ganesh observer objects or Python callables",
            ));
        }
    }
    Ok(bundle)
}

#[pymethods]
impl PyLikelihood {
    #[pyo3(signature = (
        center: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float]",
        n_walkers,
        *,
        scale=1.0e-3,
        seed=0
    ) -> "Sequence[Sequence[float]]")]
    /// Generate walker positions in a small cloud around a fitted point.
    ///
    /// The returned NumPy array has shape ``(n_walkers, n_parameters)``.
    /// Per-parameter scales declared on model parameters are used when
    /// available; otherwise the characteristic scale is
    /// ``max(abs(center), 1)``. Periodic coordinates are wrapped and bounded
    /// proposals are resampled.
    ///
    /// Parameters
    /// ----------
    /// center : sequence, numpy.ndarray, or dict[str, float]
    ///     Center in free-parameter coordinates.
    /// n_walkers : int
    ///     Number of walkers. AIES requires at least two.
    /// scale : float, default=1e-3
    ///     Fractional half-width of the uniform cloud.
    /// seed : int, default=0
    ///     Random seed.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Initial walker matrix suitable for ``ganesh.AIESInit``.
    fn walker_positions<'py>(
        &self,
        py: Python<'py>,
        center: &Bound<'_, PyAny>,
        n_walkers: usize,
        scale: f64,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if n_walkers < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "n_walkers must be at least 2",
            ));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "scale must be finite and positive",
            ));
        }
        let center = free_values(&self.inner, center)?;
        self.inner
            .params()
            .validate_free_values(&center)
            .map_err(to_py_err)?;
        let mut rng = fastrand::Rng::with_seed(seed);
        let mut rows = Vec::with_capacity(n_walkers);
        for _ in 0..n_walkers {
            let mut row = center.clone();
            for (index, id) in self.inner.params().free_params().iter().enumerate() {
                let parameter = self.inner.params().spec(*id).map_err(to_py_err)?;
                let width = scale
                    * parameter
                        .scale()
                        .unwrap_or_else(|| center[index].abs().max(1.0));
                let mut accepted = None;
                for _ in 0..128 {
                    let candidate = center[index] + width * (2.0 * rng.f64() - 1.0);
                    if parameter.bounds_spec().contains(candidate) {
                        accepted = Some(candidate);
                        break;
                    }
                }
                row[index] = accepted.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "could not generate a bounded walker coordinate for `{}`; reduce scale or move the center away from the boundary",
                        parameter.name()
                    ))
                })?;
            }
            row = self
                .inner
                .params()
                .wrap_periodic_free_values(&row)
                .map_err(to_py_err)?;
            rows.push(row);
        }
        Ok(PyArray2::from_vec2(py, &rows)?)
    }

    #[pyo3(signature = (
        initial: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        *,
        config: "object | None" = None,
        bounds: "Mapping[str, tuple[float, float]] | None" = None,
        terminators: "Sequence[object]" = Vec::new(),
        observers: "Sequence[object]" = Vec::new(),
        seed=0,
        default_callbacks=true,
        use_parameter_metadata=true,
        max_evaluations=None,
        parallel=false,
        batch_fraction=None
    ) -> "FitResult | BoundedFitResult | LeastSquaresResult")]
    /// Fit this likelihood using the supplied optimizer configuration.
    ///
    /// The default is L-BFGS-B. Pass BoundedFitConfig for certified global
    /// fitting, ganesh.ProjectedGradientConfig for projected gradient, or
    /// ganesh.LevenbergMarquardtConfig when every term supplies residuals. An
    /// Adam fit with batch_fraction draws a fresh event batch per update.
    /// parallel=True uses batched CMA-ES or differential evolution.
    /// Set bounds by free parameter name to override the fit box for this call.
    /// Omitted names keep their declared support. A certified fit searches its
    /// full box and can verify an initial candidate point. Use
    /// BoundedFitConfig(resume=...) to continue with an additional budget.
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        initial: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, PyAny>>,
        bounds: Option<&Bound<'_, PyAny>>,
        terminators: Vec<Py<PyAny>>,
        observers: Vec<Py<PyAny>>,
        seed: u64,
        default_callbacks: bool,
        use_parameter_metadata: bool,
        max_evaluations: Option<usize>,
        parallel: bool,
        batch_fraction: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(config) =
            config.and_then(|config| config.extract::<PyRef<'_, PyBoundedFitConfig>>().ok())
        {
            if parallel || batch_fraction.is_some() {
                return Err(PyTypeError::new_err(
                    "certified fitting does not accept parallel or batch_fraction",
                ));
            }
            if !terminators.is_empty() || !observers.is_empty() {
                return Err(PyTypeError::new_err(
                    "certified fitting uses max_evaluations instead of terminators and observers",
                ));
            }
            if !use_parameter_metadata {
                return Err(PyTypeError::new_err(
                    "certified fitting uses declared parameter support",
                ));
            }
            if let Some(bounds) = bounds {
                bounds.cast::<PyMapping>()?;
            }
            let initial = initial
                .map(|point| initial_vector(&self.inner, Some(point)))
                .transpose()?
                .map(|point| point.to_vec());
            return self
                .run_bounded_fit(
                    py,
                    &config,
                    initial.as_deref(),
                    bounds,
                    max_evaluations.unwrap_or(10_000),
                )?
                .into_py_any(py);
        }
        let bounds = fit_box(&self.inner, bounds, use_parameter_metadata)?;
        let explicit = initial.is_some();
        let initial = initial_vector(&self.inner, initial)?;
        let initial = match &bounds {
            Some(bounds) => bounds.initialize(initial, explicit)?,
            None => initial,
        };
        let options = RunOptions {
            bounds,
            terminators,
            observers,
            seed,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
        };
        if let Some(config) = config.and_then(|config| {
            config
                .extract::<PyRef<'_, PyLevenbergMarquardtConfig>>()
                .ok()
        }) {
            if parallel || batch_fraction.is_some() {
                return Err(PyTypeError::new_err(
                    "Levenberg–Marquardt does not support parallel fitting or batch_fraction",
                ));
            }
            return self
                .run_least_squares_fit(py, initial, &config, options)?
                .into_py_any(py);
        }
        self.fit_local(py, initial, config, options, parallel, batch_fraction)?
            .into_py_any(py)
    }

    #[pyo3(signature = (
        restarts,
        initial: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        *,
        config: "object | None" = None,
        bounds: "Mapping[str, tuple[float, float]] | None" = None,
        seed=0,
        terminators: "Sequence[object]" = Vec::new(),
        observers: "Sequence[object]" = Vec::new(),
        default_callbacks=true,
        use_parameter_metadata=true,
        parallel=false
    ))]
    /// Run independent fits with reproducible starts and return them in restart order.
    ///
    /// The first restart uses initial when supplied. Parallel restarts use
    /// L-BFGS-B and accept ganesh.MaxSteps terminators.
    #[allow(clippy::too_many_arguments)]
    fn fit_restarts(
        &self,
        py: Python<'_>,
        restarts: usize,
        initial: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, PyAny>>,
        bounds: Option<&Bound<'_, PyAny>>,
        seed: u64,
        terminators: Vec<Py<PyAny>>,
        observers: Vec<Py<PyAny>>,
        default_callbacks: bool,
        use_parameter_metadata: bool,
        parallel: bool,
    ) -> PyResult<Vec<PyFitResult>> {
        if restarts == 0 {
            return Err(PyValueError::new_err("restarts must be positive"));
        }
        let bounds = fit_box(&self.inner, bounds, use_parameter_metadata)?;
        let initial = initial
            .map(|initial| {
                let initial = initial_vector(&self.inner, Some(initial))?;
                match &bounds {
                    Some(bounds) => bounds.initialize(initial, true),
                    None => Ok(initial),
                }
            })
            .transpose()?;
        if parallel {
            return self.run_parallel_restarts(
                py,
                restarts,
                initial,
                config,
                RunOptions {
                    bounds: bounds.clone(),
                    terminators,
                    observers,
                    seed,
                    default_callbacks,
                    use_parameter_metadata,
                    max_evaluations: None,
                },
            );
        }
        (0..restarts)
            .map(|index| {
                self.fit_local(
                    py,
                    self.restart_initial(index, initial.as_ref(), seed, bounds.as_ref()),
                    config,
                    RunOptions {
                        bounds: bounds.clone(),
                        terminators: terminators
                            .iter()
                            .map(|callback| callback.clone_ref(py))
                            .collect(),
                        observers: observers
                            .iter()
                            .map(|callback| callback.clone_ref(py))
                            .collect(),
                        seed,
                        default_callbacks,
                        use_parameter_metadata,
                        max_evaluations: None,
                    },
                    false,
                    None,
                )
            })
            .collect()
    }

    #[pyo3(signature = (
        samples,
        initial: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        *,
        config: "object | None" = None,
        bounds: "Mapping[str, tuple[float, float]] | None" = None,
        seed=0,
        terminators: "Sequence[object]" = Vec::new(),
        observers: "Sequence[object]" = Vec::new(),
        default_callbacks=true,
        use_parameter_metadata=true,
        return_fits=false,
        partial=false
    ))]
    /// Poisson-bootstrap observed datasets, refit each replica, and retain the
    /// paired likelihood and parameter draws for cross-section propagation.
    /// Configurations, observers, and the default_callbacks and
    /// use_parameter_metadata controls are forwarded to each ``fit``.
    /// With ``return_fits=True``, return ``(ensemble, fit_results)`` in replica order.
    /// With ``partial=True``, return a BootstrapFitResult with successful and failed
    /// records. Domain errors and nonconvergence are retained per replica.
    #[allow(clippy::too_many_arguments)]
    fn bootstrap_fit(
        &self,
        py: Python<'_>,
        samples: usize,
        initial: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, PyAny>>,
        bounds: Option<&Bound<'_, PyAny>>,
        seed: u64,
        terminators: Vec<Py<PyAny>>,
        observers: Vec<Py<PyAny>>,
        default_callbacks: bool,
        use_parameter_metadata: bool,
        return_fits: bool,
        partial: bool,
    ) -> PyResult<Py<PyAny>> {
        let bounds = fit_box(&self.inner, bounds, use_parameter_metadata)?;
        let initial_vector = initial_vector(&self.inner, initial)?;
        let initial = match &bounds {
            Some(bounds) => bounds.initialize(initial_vector, initial.is_some())?,
            None => initial_vector,
        };
        let mut fits = Vec::new();
        let fit = |replica: &Arc<Likelihood>, index: usize| {
            let replica_python = PyLikelihood {
                inner: Arc::clone(replica),
            };
            let callbacks = terminators
                .iter()
                .map(|callback| callback.clone_ref(py))
                .collect();
            let summary = replica_python.fit_local(
                py,
                initial.clone(),
                config,
                RunOptions {
                    bounds: bounds.clone(),
                    terminators: callbacks,
                    observers: observers.iter().map(|o| o.clone_ref(py)).collect(),
                    seed,
                    default_callbacks,
                    use_parameter_metadata,
                    max_evaluations: None,
                },
                false,
                None,
            )?;
            if partial && summary.inner.outcome() != FitOutcome::Converged {
                return Err(ReplicaDidNotConverge::new_err(
                    summary.inner.terminal_message().to_owned(),
                ));
            }
            let values = summary.inner.values().to_vec();
            if partial || return_fits {
                fits.push((index, seed.wrapping_add(index as u64), summary));
            }
            Ok(values)
        };
        if partial {
            let outcome = Ensemble::bootstrap_fit_partial(
                &self.inner,
                samples,
                seed,
                fit,
                |error: &PyErr| {
                    error.is_instance_of::<FitDomainError>(py)
                        || error.is_instance_of::<ReplicaDidNotConverge>(py)
                },
            )
            .map_err(|error| bootstrap_error(py, error))?;
            let result = PyBootstrapFitResult {
                ensemble: outcome.ensemble.map(|inner| PyEnsemble { inner }),
                successes: fits,
                failures: outcome
                    .failures
                    .into_iter()
                    .map(|failure| (failure.index, failure.seed, failure.source))
                    .collect(),
            };
            return Ok(result.into_pyobject(py)?.into_any().unbind());
        }
        let inner = Ensemble::bootstrap_fit(&self.inner, samples, seed, fit)
            .map_err(|error| bootstrap_error(py, error))?;
        let ensemble = PyEnsemble { inner };
        if return_fits {
            let fits: Vec<_> = fits.into_iter().map(|(_, _, fit)| fit).collect();
            Ok((ensemble, fits).into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(ensemble.into_pyobject(py)?.into_any().unbind())
        }
    }

    #[pyo3(signature = (
        init=None,
        *,
        config: "object | None" = None,
        seed=0,
        terminators: "Sequence[object]" = Vec::new(),
        observers: "Sequence[object]" = Vec::new(),
        default_callbacks=true,
        use_parameter_metadata=true,
        max_evaluations=None,
        parallel=false
    ))]
    /// Sample this likelihood using the initialization and configuration types.
    ///
    /// AIESInit and ESSInit select their respective ensemble methods, with
    /// optional matching configs. A single initial point selects fixed-time
    /// HMC. With neither an initial point nor ensemble config, HMC uses the
    /// likelihood's default parameters. Parallel walker updates are available
    /// for AIES and ESS and accept ganesh.MaxSteps terminators.
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        py: Python<'_>,
        init: Option<&Bound<'_, PyAny>>,
        config: Option<&Bound<'_, PyAny>>,
        seed: u64,
        terminators: Vec<Py<PyAny>>,
        observers: Vec<Py<PyAny>>,
        default_callbacks: bool,
        use_parameter_metadata: bool,
        max_evaluations: Option<usize>,
        parallel: bool,
    ) -> PyResult<PyMCMCSummary> {
        let problem = OwnedProblem::new(Arc::clone(&self.inner), max_evaluations);
        let metadata = problem.metadata();
        let options = RunOptions {
            bounds: None,
            terminators,
            observers,
            seed,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
        };
        macro_rules! run_sampler {
            ($algorithm:ident, $init:ident, $pyconfig:ident, $config:ident) => {{
                let init = $init.to_rust().map_err(to_py_err)?;
                let config = match config {
                    Some(config) => config
                        .extract::<PyRef<'_, $pyconfig>>()
                        .map_err(|_| {
                            PyTypeError::new_err(concat!(
                                stringify!($config),
                                " is required for this ensemble initialization"
                            ))
                        })?
                        .to_rust()
                        .map_err(to_py_err)?,
                    None => $config::default(),
                };
                let config = if use_parameter_metadata {
                    config
                        .with_parameter_names(metadata.parameter_names())
                        .with_transform(metadata.sampler_transform().map_err(to_py_err)?)
                } else {
                    config
                };
                if parallel {
                    let limits = solvers::parallel_step_limits(py, &options)?;
                    let pool = self.parallel_pool()?;
                    let summary = py
                        .detach(|| {
                            let mut sampler =
                                ParallelEnsemble::new($algorithm::new(Some(seed)), &pool);
                            let mut callbacks = if default_callbacks {
                                ParallelEnsemble::<$algorithm>::default_callbacks()
                            } else {
                                Callbacks::empty()
                            };
                            for limit in limits {
                                callbacks = callbacks.with_terminator(limit);
                            }
                            sampler.process(&problem, &(), init, config, callbacks)
                        })
                        .map_err(to_py_err)?;
                    return Ok(summary.into());
                }
                let callbacks = algorithm_callbacks!(
                    $algorithm,
                    py,
                    default_callbacks,
                    options.terminators,
                    options.observers
                )?;
                let summary = process_with_python_callbacks(
                    &mut $algorithm::new(Some(seed)),
                    &problem,
                    &(),
                    init,
                    config,
                    callbacks,
                    to_py_err,
                )?;
                return Ok(summary.into());
            }};
        }
        if let Some(init) = init {
            if let Ok(ensemble) = init.extract::<PyRef<'_, PyESSInit>>() {
                run_sampler!(ESS, ensemble, PyESSConfig, ESSConfig);
            }
            if let Ok(ensemble) = init.extract::<PyRef<'_, PyAIESInit>>() {
                run_sampler!(AIES, ensemble, PyAIESConfig, AIESConfig);
            }
        }
        if parallel {
            return Err(PyTypeError::new_err(
                "parallel sampling requires AIESInit or ESSInit",
            ));
        }
        let config = match config {
            Some(config) => config.extract::<PyRef<'_, PyHMCConfig>>().map_err(|_| {
                PyTypeError::new_err("a single initial point requires HMCConfig or config=None; ensemble configs require AIESInit or ESSInit")
            })?.to_rust(),
            None => PyHMCConfig::default().to_rust(),
        }.map_err(to_py_err)?;
        let config = if use_parameter_metadata {
            config.with_parameter_names(metadata.parameter_names())
        } else {
            config
        };
        let initial = initial_vector(&self.inner, init)?;
        let callbacks = algorithm_callbacks!(@typed HMC, EnsembleStatus, py, default_callbacks,
            options.terminators, options.observers;)?;
        let summary = process_with_python_callbacks(
            &mut HMC::new(Some(seed)),
            &problem,
            &(),
            initial,
            config,
            callbacks,
            to_py_fit_err,
        )?;
        Ok(summary.into())
    }
}

// The fit box is in the likelihood's external free-parameter order.
#[derive(Clone)]
struct FitBox(Vec<(f64, f64)>);

impl FitBox {
    fn from_python(likelihood: &Likelihood, bounds: &Bound<'_, PyAny>) -> PyResult<Self> {
        bounds.cast::<PyMapping>()?;
        use laddu_fit::ganesh::algorithms::global::IntervalOps;
        let layout = likelihood.params();
        let bounds = parameter_box(layout, Some(bounds))?;
        bounds
            .into_iter()
            .zip(layout.free_parameters())
            .map(|(axis, parameter)| {
                let (lo, mut hi) = (axis.inf(), axis.sup());
                let support = parameter.bounds_spec();
                if support.min.is_some_and(|min| lo < min)
                    || support.max.is_some_and(|max| hi > max)
                {
                    return Err(to_py_err(format!(
                        "bounds for parameter `{}` must lie within its declared support",
                        parameter.name()
                    )));
                }
                if parameter.is_periodic() && support.max == Some(hi) {
                    hi = hi.next_down();
                }
                if lo > hi {
                    return Err(to_py_err(format!(
                        "bounds for parameter `{}` have no point in its canonical range",
                        parameter.name()
                    )));
                }
                Ok((lo, hi))
            })
            .collect::<PyResult<Vec<_>>>()
            .map(Self)
    }

    fn transform(&self) -> PyResult<Box<dyn Transform<f64, NalgebraProvider>>> {
        Ok(Box::new(
            Bounds::for_minimization(self.0.iter().copied()).map_err(to_py_err)?,
        ))
    }

    fn initialize(&self, point: Vector, explicit: bool) -> PyResult<Vector> {
        if explicit
            && point
                .to_vec()
                .iter()
                .zip(&self.0)
                .any(|(&x, &(lo, hi))| x < lo || x > hi)
        {
            return Err(PyValueError::new_err(
                "initial point must lie inside the effective fit bounds",
            ));
        }
        Ok(self.adjust_initial(point, None))
    }

    fn adjust_initial(&self, point: Vector, seed: Option<u64>) -> Vector {
        let mut rng = seed.map(fastrand::Rng::with_seed);
        Vector::from_vec(
            point
                .to_vec()
                .into_iter()
                .zip(&self.0)
                .map(|(x, &(lo, hi))| {
                    if lo == hi {
                        lo
                    } else if lo.is_finite() && hi.is_finite() {
                        if let Some(rng) = rng.as_mut() {
                            let u = rng.f64();
                            ((1.0 - u) * lo + u * hi).clamp(lo, hi)
                        } else if x < lo || x > hi {
                            lo.midpoint(hi)
                        } else {
                            x
                        }
                    } else if lo.is_finite() && x <= lo {
                        let interior = lo + lo.abs().max(1.0) * 0.01;
                        if interior.is_finite() { interior } else { lo }
                    } else if hi.is_finite() && x >= hi {
                        let interior = hi - hi.abs().max(1.0) * 0.01;
                        if interior.is_finite() { interior } else { hi }
                    } else {
                        x
                    }
                })
                .collect(),
        )
    }
}

fn fit_box(
    likelihood: &Likelihood,
    bounds: Option<&Bound<'_, PyAny>>,
    use_parameter_metadata: bool,
) -> PyResult<Option<FitBox>> {
    if bounds.is_some() && !use_parameter_metadata {
        return Err(PyTypeError::new_err(
            "bounds requires use_parameter_metadata=True",
        ));
    }
    bounds
        .map(|bounds| FitBox::from_python(likelihood, bounds))
        .transpose()
}

struct RunOptions {
    bounds: Option<FitBox>,
    terminators: Vec<Py<PyAny>>,
    observers: Vec<Py<PyAny>>,
    seed: u64,
    default_callbacks: bool,
    use_parameter_metadata: bool,
    max_evaluations: Option<usize>,
}

impl PyLikelihood {
    fn restart_initial(
        &self,
        index: usize,
        initial: Option<&Vector>,
        seed: u64,
        bounds: Option<&FitBox>,
    ) -> Vector {
        if index == 0
            && let Some(initial) = initial
        {
            return initial.clone();
        }
        let seed = seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let point = Vector::from_vec(self.inner.sample_initial(seed));
        match bounds {
            Some(bounds) => bounds.adjust_initial(point, Some(seed)),
            None => point,
        }
    }

    fn fit_local(
        &self,
        py: Python<'_>,
        initial: Vector,
        config: Option<&Bound<'_, PyAny>>,
        options: RunOptions,
        parallel: bool,
        batch_fraction: Option<f64>,
    ) -> PyResult<PyFitResult> {
        self.inner
            .params()
            .validate_free_values_classified(&initial.to_vec())
            .map_err(to_py_err)?;
        if let Some(fraction) = batch_fraction {
            if parallel {
                return Err(PyTypeError::new_err(
                    "parallel and batch_fraction select different fit algorithms",
                ));
            }
            let config = config
                .map(|config| {
                    config.extract::<PyRef<'_, PyAdamConfig>>().map_err(|_| {
                        PyTypeError::new_err("batch_fraction requires AdamConfig or config=None")
                    })
                })
                .transpose()?;
            return self.run_stochastic_fit(py, initial, config.as_deref(), fraction, options);
        }
        if parallel {
            return self.run_population_fit(py, initial, config, options);
        }
        if let Some(config) = config.and_then(|config| {
            config
                .extract::<PyRef<'_, PyProjectedGradientConfig>>()
                .ok()
        }) {
            return self.run_projected_fit(py, initial, &config, options);
        }
        let RunOptions {
            bounds,
            terminators,
            observers,
            seed,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
        } = options;
        let problem = OwnedProblem::new(Arc::clone(&self.inner), max_evaluations);
        let metadata = problem.metadata();
        macro_rules! run {
            ($algorithm:ident, $config:expr, $optimizer:expr, $native:ident) => {{
                let config = $config;
                let config = if use_parameter_metadata {
                    run!(@metadata config, $native)
                } else {
                    config
                };
                let callbacks = algorithm_callbacks!(
                    $algorithm, py, default_callbacks, terminators, observers
                )?;
                let summary = process_with_python_callbacks(
                    &mut $optimizer, &problem, &(), initial, config, callbacks, to_py_fit_err,
                )?;
                return PyFitResult::from_summary(summary, &metadata.parameter_names(), &self.inner, bounds)
                    .map_err(to_py_fit_err);
            }};
            (@metadata $config:ident, native) => {
                match &bounds {
                    Some(bounds) => $config.with_parameter_names(metadata.parameter_names())
                        .with_transform(laddu_fit::ganesh::traits::IdentityTransform).map_err(to_py_err)?
                        .with_bounds(bounds.0.iter().copied()).map_err(to_py_err)?,
                    None => $config.with_parameter_names(metadata.parameter_names())
                        .with_transform(metadata.native_transform().map_err(to_py_err)?)
                        .map_err(to_py_err)?
                        .with_bounds(metadata.native_bounds()).map_err(to_py_err)?,
                }
            };
            (@metadata $config:ident, smooth) => {
                $config.with_parameter_names(metadata.parameter_names())
                    .with_transform(match &bounds { Some(bounds) => bounds.transform()?, None => metadata.minimizer_transform().map_err(to_py_err)? })
            };
        }
        if let Some(config) = config {
            if let Ok(config) = config.extract::<PyRef<'_, PyAdamConfig>>() {
                run!(
                    Adam,
                    config.to_rust().map_err(to_py_err)?,
                    Adam::default(),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyConjugateGradientConfig>>() {
                run!(
                    ConjugateGradient,
                    config.to_rust().map_err(to_py_err)?,
                    ConjugateGradient::default(),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyLBFGSBConfig>>() {
                run!(
                    LBFGSB,
                    config.to_rust().map_err(to_py_err)?,
                    LBFGSB::default(),
                    native
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyTrustRegionConfig>>() {
                run!(
                    TrustRegion,
                    config.to_rust().map_err(to_py_err)?,
                    TrustRegion::default(),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyNelderMeadConfig>>() {
                run!(
                    NelderMead,
                    config.to_rust().map_err(to_py_err)?,
                    NelderMead::default(),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyCMAESConfig>>() {
                run!(
                    CMAES,
                    config.to_rust().map_err(to_py_err)?,
                    CMAES::new(Some(seed)),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyDifferentialEvolutionConfig>>() {
                run!(
                    DifferentialEvolution,
                    config.to_rust().map_err(to_py_err)?,
                    DifferentialEvolution::new(Some(seed)),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PySimulatedAnnealingConfig>>() {
                run!(
                    SimulatedAnnealing,
                    config.to_rust().map_err(to_py_err)?,
                    SimulatedAnnealing::new(Some(seed)),
                    smooth
                );
            }
            if let Ok(config) = config.extract::<PyRef<'_, PyPSOConfig>>() {
                run!(
                    PSO,
                    config.to_rust().map_err(to_py_err)?,
                    PSO::new(Some(seed)),
                    smooth
                );
            }
            return Err(PyTypeError::new_err(
                "fit config must be a ganesh minimizer configuration or None",
            ));
        }
        run!(LBFGSB, LBFGSBConfig::default(), LBFGSB::default(), native);
    }

    fn run_stochastic_fit(
        &self,
        py: Python<'_>,
        initial: Vector,
        config: Option<&PyAdamConfig>,
        fraction: f64,
        options: RunOptions,
    ) -> PyResult<PyFitResult> {
        if !(fraction > 0.0 && fraction <= 1.0) {
            return Err(PyValueError::new_err("batch_fraction must be in (0, 1]"));
        }
        let RunOptions {
            bounds,
            terminators,
            observers,
            seed,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
        } = options;
        let problem = OwnedStochasticProblem {
            problem: OwnedProblem::new(Arc::clone(&self.inner), max_evaluations),
            fraction,
            next_seed: AtomicU64::new(seed),
            cache: parking_lot::Mutex::new(None),
        };
        let metadata = problem.problem.metadata();
        let config = config
            .map_or_else(|| Ok(AdamConfig::default()), PyAdamConfig::to_rust)
            .map_err(to_py_err)?;
        let config = if use_parameter_metadata {
            config
                .with_parameter_names(metadata.parameter_names())
                .with_transform(match &bounds {
                    Some(bounds) => bounds.transform()?,
                    None => metadata.minimizer_transform().map_err(to_py_err)?,
                })
        } else {
            config
        };
        let callbacks = algorithm_callbacks!(Adam, py, default_callbacks, terminators, observers)?;
        let summary = process_with_python_callbacks(
            &mut Adam::default(),
            &problem,
            &(),
            initial,
            config,
            callbacks,
            to_py_fit_err,
        )?;
        PyFitResult::from_summary(summary, &metadata.parameter_names(), &self.inner, bounds)
            .map_err(to_py_fit_err)
    }
}
