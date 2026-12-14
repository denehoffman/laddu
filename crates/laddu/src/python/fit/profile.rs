//! One-dimensional conditional fits in external likelihood coordinates.

use std::{collections::BTreeMap, sync::Arc};

use laddu_fit::{
    MinimizationResult,
    ganesh::{
        algorithms::gradient::{
            LBFGSB, LBFGSBConfig, LBFGSBErrorMode, LBFGSBFTerminator, LBFGSBGTerminator,
            LBFGSBInfNormGTerminator,
        },
        core::{
            MaxSteps,
            profile::{ProfileLikelihood, ProfileOutcome},
        },
        error::GaneshError,
        python::{
            PyLBFGSBFTerminator, PyLBFGSBGTerminator, PyLBFGSBInfNormGTerminator, PyMaxSteps,
        },
        traits::{Algorithm, ScalarBound, SupportsParameterNames},
    },
};
use numpy::PyArray1;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

use super::{
    FitBox, OwnedProblem, PyFitResult, PyLikelihood, RunOptions, initial_vector, to_py_err,
};
use crate::python::float_vec;

#[pyclass(name = "ProfileResult", module = "laddu", frozen)]
/// A one-dimensional likelihood scan in the order of the requested grid.
pub struct PyProfileResult {
    /// Name of the coordinate held fixed.
    #[pyo3(get)]
    parameter: String,
    /// Unconditional fit used for the objective differences.
    #[pyo3(get)]
    reference: PyFitResult,
    grid: Vec<f64>,
    delta: Vec<f64>,
    /// Conditional fits in nuisance coordinates. Inspect ``fit.raw.x0`` for the
    /// warm start. An infeasible target or a missing summary gives None.
    #[pyo3(get)]
    fits: Vec<Option<PyFitResult>>,
    /// Reasons for failed or nonconverged points, keyed by grid index.
    #[pyo3(get)]
    failures: BTreeMap<usize, String>,
}

#[pymethods]
impl PyProfileResult {
    /// Requested parameter values, preserving order and repetitions.
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.grid.clone())
    }

    /// Conditional minus reference objective. Negative differences are retained.
    /// Failed and nonconverged points are NaN.
    #[getter]
    fn delta_objective<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.delta.clone())
    }

    /// Boolean mask of successful conditional fits.
    #[getter]
    fn converged<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_iter(
            py,
            (0..self.grid.len()).map(|i| !self.failures.contains_key(&i)),
        )
    }

    /// Arrays by parameter name. The fixed coordinate follows the grid,
    /// and failed conditional estimates of nuisance parameters are NaN.
    #[getter]
    fn parameter_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let result = PyDict::new(py);
        let mut nuisance = 0;
        for name in self.reference.inner.parameter_names() {
            if name == &self.parameter {
                result.set_item(name, self.grid(py))?;
            } else {
                let values = self.fits.iter().enumerate().map(|(i, fit)| match fit {
                    Some(f) if !self.failures.contains_key(&i) => f.inner.values()[nuisance],
                    _ => f64::NAN,
                });
                result.set_item(name, PyArray1::from_iter(py, values))?;
                nuisance += 1;
            }
        }
        Ok(result)
    }
}

// Extract the native controls before releasing the GIL for the whole scan.
#[derive(FromPyObject)]
enum ProfileTerminator {
    Steps(PyMaxSteps),
    Cost(PyLBFGSBFTerminator),
    Gradient(PyLBFGSBGTerminator),
    Projected(PyLBFGSBInfNormGTerminator),
}

#[pymethods]
impl PyLikelihood {
    /// Profile one free coordinate using ganesh's bounded L-BFGS-B refits.
    ///
    /// Supply a converged FitResult from this likelihood or omit it to run
    /// the reference fit. Explicit fit bounds carry over to every refit.
    /// Each side starts at the reference and moves outward, reusing the
    /// last successful nuisance optimum on that side. The result is returned
    /// in input order. Inspect ``failures`` before interpreting the scan.
    /// Objective changes include any penalties and do not guarantee coverage.
    /// Optional L-BFGS-B terminators or MaxSteps apply to each conditional
    /// minimization in addition to the default stopping criteria.
    #[pyo3(signature = (parameter, grid: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64]", *, fit=None, terminators: "Sequence[object]" = Vec::new()))]
    fn profile(
        &self,
        py: Python<'_>,
        parameter: String,
        grid: &Bound<'_, PyAny>,
        fit: Option<&PyFitResult>,
        terminators: Vec<ProfileTerminator>,
    ) -> PyResult<PyProfileResult> {
        let grid = float_vec(grid)?;
        if grid.is_empty() || grid.iter().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err(
                "profile grid must be nonempty and finite",
            ));
        }
        let problem = OwnedProblem::new(Arc::clone(&self.inner), None);
        let names = problem.metadata().parameter_names();
        if !names.contains(&parameter) {
            return Err(PyValueError::new_err(format!(
                "expected a free parameter named '{parameter}'"
            )));
        }
        let reference = match fit {
            Some(fit) => {
                // A structural fingerprint alone need not distinguish datasets.
                if fit.inner.parameter_names() != names
                    || fit
                        .inner
                        .artifact()
                        .map_err(to_py_err)?
                        .likelihood_fingerprint()
                        != self.inner.artifact_fingerprint_v1()
                {
                    return Err(PyValueError::new_err(
                        "reference fit does not match this likelihood",
                    ));
                }
                let value = py
                    .detach(|| self.inner.nll(fit.inner.values()))
                    .map_err(to_py_err)?;
                if !value.is_finite()
                    || (value - fit.objective()).abs() > 1e-10 * value.abs().max(1.0)
                {
                    return Err(PyValueError::new_err(
                        "reference objective does not match this likelihood",
                    ));
                }
                fit.clone()
            }
            None => self.fit_local(
                py,
                initial_vector(&self.inner, None)?,
                None,
                RunOptions {
                    bounds: None,
                    terminators: vec![],
                    observers: vec![],
                    seed: 0,
                    default_callbacks: true,
                    use_parameter_metadata: true,
                    max_evaluations: None,
                },
                false,
                None,
            )?,
        };
        if !reference.converged() {
            return Err(PyValueError::new_err(
                "the profile reference fit must have converged",
            ));
        }
        let bounds = match &reference.bounds {
            Some(bounds) => bounds.clone(),
            None => FitBox::from_python(&self.inner, PyDict::new(py).as_any())?,
        };
        let mut summary = reference.inner.raw_ganesh_summary().clone();
        summary.parameter_names = Some(names.clone());
        summary.bounds = Some(
            bounds
                .0
                .into_iter()
                .map(|(lo, hi)| {
                    if lo == hi {
                        Ok(ScalarBound::Both(lo, hi))
                    } else {
                        ScalarBound::new(lo, hi).map_err(to_py_err)
                    }
                })
                .collect::<PyResult<_>>()?,
        );

        let scan = ProfileLikelihood::named_parameter(&summary, &parameter).map_err(to_py_err)?;
        let nuisance = names
            .into_iter()
            .filter(|n| *n != parameter)
            .collect::<Vec<_>>();
        let result = py
            .detach(|| {
                scan.scan_with(
                    &problem,
                    &(),
                    &summary,
                    grid.iter().copied(),
                    |objective, _, bounds, initial| {
                        let config = LBFGSBConfig::<f64>::default()
                            .with_parameter_names(nuisance.clone())
                            .with_error_mode(LBFGSBErrorMode::Skip)
                            .with_bounds(bounds.iter().copied())
                            .map_err(GaneshError::with_evaluation_error)?;
                        // At a repeated target or for independent nuisance parameters,
                        // the warm start may already be stationary to working precision.
                        let mut callbacks = LBFGSB::<f64>::default_callbacks()
                            .with_initial_terminator(LBFGSBInfNormGTerminator::default());
                        for term in &terminators {
                            callbacks = match term {
                                ProfileTerminator::Steps(t) => {
                                    callbacks.with_terminator(MaxSteps::from(*t))
                                }
                                ProfileTerminator::Cost(t) => callbacks.with_terminator(
                                    LBFGSBFTerminator::try_from(*t)
                                        .map_err(GaneshError::with_evaluation_error)?,
                                ),
                                ProfileTerminator::Gradient(t) => {
                                    let check = LBFGSBGTerminator::try_from(*t)
                                        .map_err(GaneshError::with_evaluation_error)?;
                                    callbacks
                                        .with_initial_terminator(check.clone())
                                        .with_terminator(check)
                                }
                                ProfileTerminator::Projected(t) => {
                                    let check = LBFGSBInfNormGTerminator::try_from(*t)
                                        .map_err(GaneshError::with_evaluation_error)?;
                                    callbacks
                                        .with_initial_terminator(check.clone())
                                        .with_terminator(check)
                                }
                            };
                        }
                        LBFGSB::<f64>::default().process(
                            objective,
                            &(),
                            initial.clone(),
                            config,
                            callbacks,
                        )
                    },
                )
            })
            .map_err(to_py_err)?;

        let mut fits = Vec::with_capacity(grid.len());
        let mut failures = BTreeMap::new();
        let mut delta = vec![f64::NAN; grid.len()];
        for (i, point) in result.points.into_iter().enumerate() {
            let (fit, failure) = match point.outcome {
                ProfileOutcome::Fit(point) => {
                    let failure = if point.fit.message.success() {
                        delta[i] = point.cost_increment;
                        None
                    } else {
                        Some(point.fit.message.to_string())
                    };
                    (Some(point.fit), failure)
                }
                ProfileOutcome::InvalidFit(fit) => {
                    (Some(*fit), Some("invalid conditional endpoint".to_owned()))
                }
                ProfileOutcome::Infeasible => (None, Some("outside the fit bounds".to_owned())),
                ProfileOutcome::Error(err) => (None, Some(err.to_string())),
                _ => (None, Some("unknown conditional fit outcome".to_owned())),
            };
            if let Some(reason) = failure {
                failures.insert(i, reason);
            }
            fits.push(fit.map(|fit| PyFitResult {
                inner: MinimizationResult::from_ganesh(fit, &nuisance),
                bounds: None,
            }));
        }
        Ok(PyProfileResult {
            parameter,
            reference,
            grid,
            delta,
            fits,
            failures,
        })
    }
}
