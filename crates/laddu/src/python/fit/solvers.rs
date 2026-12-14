use std::{collections::HashMap, sync::Arc};

use laddu_fit::{
    FitError, LeastSquaresFitProblem,
    ganesh::{
        NalgebraProvider, Vector,
        algorithms::{
            gradient::{GradientStatus, LBFGSB, LBFGSBConfig, ProjectedGradient},
            gradient_free::{
                BatchedCMAES, BatchedDifferentialEvolution, CMAESConditionCovTerminator,
                CMAESEqualFunValuesTerminator, CMAESNoEffectAxisTerminator,
                CMAESNoEffectCoordTerminator, CMAESSigmaTerminator, CMAESStagnationTerminator,
                CMAESTolFunTerminator, CMAESTolXTerminator, CMAESTolXUpTerminator,
                GradientFreeStatus,
            },
            least_squares::{LeastSquaresSummary, LevenbergMarquardt},
        },
        core::{
            Callbacks, EvaluationBudget, MaxSteps, ParallelRestarts, minimize_multistart_parallel,
        },
        error::GaneshError,
        python::{
            PyCMAESConditionCovTerminator, PyCMAESConfig, PyCMAESEqualFunValuesTerminator,
            PyCMAESNoEffectAxisTerminator, PyCMAESNoEffectCoordTerminator, PyCMAESSigmaTerminator,
            PyCMAESStagnationTerminator, PyCMAESTolFunTerminator, PyCMAESTolXTerminator,
            PyCMAESTolXUpTerminator, PyDifferentialEvolutionConfig, PyLBFGSBConfig,
            PyLevenbergMarquardtConfig, PyMaxSteps, PyProjectedGradientConfig,
            process_with_python_callbacks,
        },
        traits::{
            Algorithm, BatchCandidate, BatchCostFunction, BatchScore, CostFunction,
            SupportsParameterNames,
        },
    },
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyAny,
};
use rayon::{ThreadPool, prelude::*};

use super::{
    OwnedProblem, PyFitResult, PyLikelihood, RunOptions, callback_bundle, common_terminator,
    to_py_err, to_py_fit_err,
};

#[pyclass(name = "LeastSquaresResult", module = "laddu", frozen)]
/// A dense least-squares fit, including the final residuals and Jacobian rank.
pub struct PyLeastSquaresResult {
    summary: LeastSquaresSummary,
    names: Vec<String>,
}

#[pymethods]
impl PyLeastSquaresResult {
    #[getter]
    fn parameters(&self) -> HashMap<&str, f64> {
        self.names
            .iter()
            .map(String::as_str)
            .zip(self.summary.fit.x.to_vec())
            .collect()
    }

    #[getter]
    /// Sum of the configured losses. Ordinary squared loss is half the sum of squared residuals.
    fn cost(&self) -> f64 {
        self.summary.fit.fx
    }

    #[getter]
    fn residuals(&self) -> Vec<f64> {
        self.summary.residuals.to_vec()
    }

    #[getter]
    fn jacobian_rank(&self) -> usize {
        self.summary.jacobian_rank
    }

    #[getter]
    fn converged(&self) -> bool {
        self.summary.fit.message.success()
    }

    #[getter]
    fn stop_reason(&self) -> Option<&'static str> {
        self.summary
            .fit
            .message
            .stop_reason()
            .map(|reason| reason.as_str())
    }
}

pub(super) fn optimizer_error(error: GaneshError<FitError>) -> PyErr {
    match error {
        GaneshError::Evaluation(error) => to_py_fit_err(error),
        other => to_py_err(other),
    }
}

pub(super) fn parallel_step_limits(
    py: Python<'_>,
    options: &RunOptions,
) -> PyResult<Vec<MaxSteps>> {
    step_limits(py, options, "parallel restarts and ensemble sampling")
}

fn step_limits(py: Python<'_>, options: &RunOptions, algorithm: &str) -> PyResult<Vec<MaxSteps>> {
    if !options.observers.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "{algorithm} does not support observers"
        )));
    }
    options
        .terminators
        .iter()
        .map(|terminator| {
            let steps = terminator
                .bind(py)
                .extract::<PyRef<'_, PyMaxSteps>>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "{algorithm} accepts only ganesh.MaxSteps as a terminator"
                    ))
                })?;
            Ok(MaxSteps::from(*steps))
        })
        .collect()
}

impl BatchCostFunction<f64, NalgebraProvider, (), FitError> for OwnedProblem {
    fn evaluate_batch(
        &self,
        candidates: &[BatchCandidate<'_>],
        args: &(),
    ) -> Result<Vec<BatchScore>, FitError> {
        let scores = Python::attach(|py| {
            py.detach(|| {
                candidates
                    .par_iter()
                    .map(|candidate| {
                        let fx = match self.evaluate(candidate.x, args) {
                            Ok(value) => value,
                            Err(error) if error.is_objective_domain() => f64::INFINITY,
                            Err(error) => return Err(error),
                        };
                        Ok(BatchScore {
                            id: candidate.id,
                            fx,
                        })
                    })
                    .collect::<Vec<_>>()
            })
        });
        scores.into_iter().collect()
    }
}

impl PyLikelihood {
    pub(super) fn run_least_squares_fit(
        &self,
        py: Python<'_>,
        initial: Vector,
        config: &PyLevenbergMarquardtConfig,
        options: RunOptions,
    ) -> PyResult<PyLeastSquaresResult> {
        let limits = step_limits(py, &options, "Levenberg–Marquardt")?;
        let names: Vec<_> = self
            .inner
            .params()
            .free_parameters()
            .map(|parameter| parameter.name().to_owned())
            .collect();
        let mut config = config.to_rust();
        if options.use_parameter_metadata {
            config = config.with_parameter_names(names.clone());
        }
        if let Some(limit) = options.max_evaluations {
            config = config.with_evaluation_budget(Arc::new(EvaluationBudget::new(limit)));
        }
        let transform = options
            .bounds
            .as_ref()
            .map(super::FitBox::transform)
            .transpose()?;
        let initial = match &transform {
            Some(transform) => transform.to_internal(&initial).map_err(to_py_err)?,
            None => initial,
        };
        let mut summary = py
            .detach(|| {
                let mut problem = LeastSquaresFitProblem::prepare(&self.inner)
                    .map_err(GaneshError::Evaluation)?;
                if let Some(transform) = &transform {
                    problem = problem.with_transform(transform.as_ref());
                }
                let mut callbacks = if options.default_callbacks {
                    LevenbergMarquardt::default_callbacks()
                } else {
                    Callbacks::empty()
                };
                for limit in limits {
                    callbacks = callbacks.with_terminator(limit);
                }
                LevenbergMarquardt::default().process(&problem, &(), initial, config, callbacks)
            })
            .map_err(optimizer_error)?;
        if let Some(transform) = &transform {
            summary.fit.x = transform.to_external(&summary.fit.x);
            summary.fit.x0 = transform.to_external(&summary.fit.x0);
        }
        Ok(PyLeastSquaresResult { summary, names })
    }

    pub(super) fn require_local_parallel(&self) -> PyResult<()> {
        if self.inner.execution().is_distributed() {
            return Err(PyValueError::new_err(
                "parallel solver dispatch requires a local likelihood",
            ));
        }
        Ok(())
    }

    pub(super) fn parallel_pool(&self) -> PyResult<ThreadPool> {
        self.require_local_parallel()?;
        rayon::ThreadPoolBuilder::new().build().map_err(to_py_err)
    }

    pub(super) fn run_population_fit(
        &self,
        py: Python<'_>,
        initial: Vector,
        config: Option<&Bound<'_, PyAny>>,
        options: RunOptions,
    ) -> PyResult<PyFitResult> {
        self.require_local_parallel()?;
        let config = config.ok_or_else(|| {
            PyTypeError::new_err("parallel fit requires CMAESConfig or DifferentialEvolutionConfig")
        })?;
        let problem = OwnedProblem::new(Arc::clone(&self.inner), None);
        let metadata = problem.metadata();
        let RunOptions {
            bounds,
            terminators,
            observers,
            seed,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
        } = options;
        macro_rules! run {
            ($config:expr, $algorithm:ident; $($python:ident => $rust:ident),* $(,)?) => {{
                let mut config = $config.to_rust().map_err(to_py_err)?;
                if use_parameter_metadata {
                    config = config.with_parameter_names(metadata.parameter_names())
                        .with_transform(match &bounds { Some(bounds) => bounds.transform()?, None => metadata.minimizer_transform().map_err(to_py_err)? });
                }
                let mut optimizer = $algorithm::new(Some(seed));
                if let Some(limit) = max_evaluations {
                    optimizer = optimizer.with_evaluation_budget(Arc::new(EvaluationBudget::new(limit)));
                }
                let callbacks = algorithm_callbacks!(@typed $algorithm, GradientFreeStatus, py,
                    default_callbacks, terminators, observers; $($python => $rust),*)?;
                process_with_python_callbacks(&mut optimizer, &problem, &(), initial, config, callbacks, optimizer_error)?
            }};
        }
        let summary = if let Ok(config) = config.extract::<PyRef<'_, PyCMAESConfig>>() {
            run!(config, BatchedCMAES;
                PyCMAESSigmaTerminator => CMAESSigmaTerminator,
                PyCMAESNoEffectAxisTerminator => CMAESNoEffectAxisTerminator,
                PyCMAESNoEffectCoordTerminator => CMAESNoEffectCoordTerminator,
                PyCMAESConditionCovTerminator => CMAESConditionCovTerminator,
                PyCMAESEqualFunValuesTerminator => CMAESEqualFunValuesTerminator,
                PyCMAESStagnationTerminator => CMAESStagnationTerminator,
                PyCMAESTolXUpTerminator => CMAESTolXUpTerminator,
                PyCMAESTolFunTerminator => CMAESTolFunTerminator,
                PyCMAESTolXTerminator => CMAESTolXTerminator)
        } else if let Ok(config) = config.extract::<PyRef<'_, PyDifferentialEvolutionConfig>>() {
            run!(config, BatchedDifferentialEvolution;)
        } else {
            return Err(PyTypeError::new_err(
                "parallel fit requires CMAESConfig or DifferentialEvolutionConfig",
            ));
        };
        PyFitResult::from_summary(summary, &metadata.parameter_names(), &self.inner, bounds)
            .map_err(to_py_fit_err)
    }

    pub(super) fn run_projected_fit(
        &self,
        py: Python<'_>,
        initial: Vector,
        config: &PyProjectedGradientConfig,
        options: RunOptions,
    ) -> PyResult<PyFitResult> {
        let RunOptions {
            bounds,
            terminators,
            observers,
            default_callbacks,
            use_parameter_metadata,
            max_evaluations,
            ..
        } = options;
        if !use_parameter_metadata {
            return Err(PyTypeError::new_err(
                "ProjectedGradientConfig uses the declared parameter bounds",
            ));
        }
        let problem = OwnedProblem::new(Arc::clone(&self.inner), max_evaluations);
        let names = problem.metadata().parameter_names();
        let limits = bounds.clone().map_or_else(
            || {
                self.inner
                    .params()
                    .free_parameters()
                    .map(|parameter| {
                        let support = parameter.bounds_spec();
                        let upper = support.max.unwrap_or(f64::INFINITY);
                        (
                            support.min.unwrap_or(f64::NEG_INFINITY),
                            if parameter.is_periodic() {
                                upper.next_down()
                            } else {
                                upper
                            },
                        )
                    })
                    .collect::<Vec<_>>()
            },
            |bounds| bounds.0,
        );
        let projection = move |point: &Vector| {
            Ok(Vector::from_vec(
                point
                    .to_vec()
                    .into_iter()
                    .zip(&limits)
                    .map(|(value, &(lo, hi))| value.clamp(lo, hi))
                    .collect(),
            ))
        };
        let config = config
            .to_rust(projection)
            .map_err(to_py_err)?
            .with_parameter_names(names.clone());
        let callbacks = algorithm_callbacks!(@typed ProjectedGradient, GradientStatus, py,
            default_callbacks, terminators, observers;)?;
        let summary = process_with_python_callbacks(
            &mut ProjectedGradient::default(),
            &problem,
            &(),
            initial,
            config,
            callbacks,
            optimizer_error,
        )?;
        PyFitResult::from_summary(summary.fit, &names, &self.inner, bounds).map_err(to_py_fit_err)
    }

    pub(super) fn run_parallel_restarts(
        &self,
        py: Python<'_>,
        restarts: usize,
        initial: Option<Vector>,
        config: Option<&Bound<'_, PyAny>>,
        options: RunOptions,
    ) -> PyResult<Vec<PyFitResult>> {
        let config = config
            .map(|config| {
                config.extract::<PyRef<'_, PyLBFGSBConfig>>().map_err(|_| {
                    PyTypeError::new_err("parallel restarts require LBFGSBConfig or config=None")
                })
            })
            .transpose()?;
        let limits = parallel_step_limits(py, &options)?;
        let pool = self.parallel_pool()?;
        let problem = OwnedProblem::new(Arc::clone(&self.inner), None);
        let metadata = problem.metadata();
        let names = metadata.parameter_names();
        let configs = (0..restarts)
            .map(|_| {
                let mut config = config
                    .as_ref()
                    .map_or_else(
                        || Ok(LBFGSBConfig::<f64>::default()),
                        |config| config.to_rust(),
                    )
                    .map_err(to_py_err)?;
                if options.use_parameter_metadata {
                    config = match &options.bounds {
                        Some(bounds) => config
                            .with_parameter_names(names.clone())
                            .with_transform(laddu_fit::ganesh::traits::IdentityTransform)
                            .and_then(|config| config.with_bounds(bounds.0.iter().copied())),
                        None => config
                            .with_parameter_names(names.clone())
                            .with_transform(metadata.native_transform().map_err(to_py_err)?)
                            .and_then(|config| config.with_bounds(metadata.native_bounds())),
                    }
                    .map_err(to_py_err)?;
                }
                Ok(parking_lot::Mutex::new(Some(config)))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let result = py
            .detach(|| {
                minimize_multistart_parallel(
                    &problem,
                    &(),
                    &pool,
                    ParallelRestarts::new(restarts, options.seed),
                    |index, _| {
                        let mut callbacks = if options.default_callbacks {
                            LBFGSB::default_callbacks()
                        } else {
                            Callbacks::empty()
                        };
                        for limit in &limits {
                            callbacks = callbacks.with_terminator(*limit);
                        }
                        (
                            LBFGSB::default(),
                            self.restart_initial(
                                index,
                                initial.as_ref(),
                                options.seed,
                                options.bounds.as_ref(),
                            ),
                            configs[index]
                                .lock()
                                .take()
                                .expect("ganesh initializes each restart once"),
                            callbacks,
                        )
                    },
                )
            })
            .map_err(to_py_fit_err)?;
        result
            .runs
            .into_iter()
            .map(|summary| {
                PyFitResult::from_summary(summary, &names, &self.inner, options.bounds.clone())
                    .map_err(to_py_fit_err)
            })
            .collect()
    }
}
