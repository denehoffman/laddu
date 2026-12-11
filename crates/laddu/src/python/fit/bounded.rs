use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

use laddu_fit::{
    BoundedSearchOptions,
    ganesh::algorithms::global::{
        CertifiedCheckpoint, CertifiedStatus, EnclosureOps, Interval, IntervalOps,
    },
    minimize_bounded_with_checkpoint,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyAny};

use crate::python::{error::to_py_err, interval::parameter_box, likelihood::PyLikelihood};

#[pyclass(name = "BoundedFitResult", module = "laddu", frozen)]
/// Bounds on the global minimum and, when available, a certified sampled point.
pub struct PyBoundedFitResult {
    status: CertifiedStatus,
    checkpoint: CertifiedCheckpoint,
    likelihood: Weak<laddu_likelihood::Likelihood>,
    absolute_tolerance: f64,
    taylor_bounds: bool,
    names: Vec<String>,
}

fn endpoints(interval: Interval) -> (f64, f64) {
    (interval.inf(), interval.sup())
}

#[pymethods]
impl PyBoundedFitResult {
    #[getter]
    /// Enclosure of the global minimum over the search box.
    fn minimum(&self) -> Option<(f64, f64)> {
        self.status.progress.minimum.map(endpoints)
    }

    #[getter]
    /// Outward-rounded width of the global minimum enclosure.
    fn gap(&self) -> Option<f64> {
        self.status.progress.minimum.map(|minimum| minimum.wid())
    }

    #[getter]
    /// Best sampled coordinates by free-parameter name.
    fn parameters(&self) -> Option<HashMap<&str, f64>> {
        self.status.progress.best_sample.as_ref().map(|sample| {
            self.names
                .iter()
                .map(String::as_str)
                .zip(sample.coordinates())
                .collect()
        })
    }

    #[getter]
    /// Certified objective interval at the best sampled point.
    fn sample_objective(&self) -> Option<(f64, f64)> {
        self.status
            .progress
            .best_sample
            .as_ref()
            .map(|sample| endpoints(sample.value))
    }

    #[getter]
    /// Upper bound on how far the sampled point's objective can exceed the global minimum.
    fn sample_gap(&self) -> Option<f64> {
        let minimum = self.status.progress.minimum?;
        let sample = self.status.progress.best_sample.as_ref()?;
        Some(Interval::new(minimum.inf(), sample.value.sup()).wid())
    }

    #[getter]
    /// Whether the search certified the requested gap.
    fn converged(&self) -> bool {
        self.status.message.success()
    }

    #[getter]
    /// Typed solver stop reason, including evaluation-budget exhaustion.
    fn stop_reason(&self) -> Option<&'static str> {
        self.status
            .message
            .stop_reason()
            .map(|reason| reason.as_str())
    }

    #[getter]
    /// Boxes whose lower bounds can still match the certified upper bound, best first.
    fn viable_boxes(&self) -> Vec<HashMap<&str, (f64, f64)>> {
        self.status
            .viable_boxes
            .iter()
            .map(|entry| {
                self.names
                    .iter()
                    .map(String::as_str)
                    .zip(entry.bounds.iter().copied().map(endpoints))
                    .collect()
            })
            .collect()
    }

    #[getter]
    fn box_evaluations(&self) -> usize {
        self.status.progress.box_evaluations
    }

    #[getter]
    fn singleton_evaluations(&self) -> usize {
        self.status.progress.singleton_evaluations
    }

    #[getter]
    fn pending_boxes(&self) -> usize {
        self.status.progress.pending_boxes
    }

    #[getter]
    fn unresolved_boxes(&self) -> usize {
        self.status.progress.unresolved_boxes
    }
}

#[pymethods]
impl PyBoundedFitConfig {
    #[new]
    #[pyo3(signature = (
        *,
        bounds: "Sequence[tuple[float, float]] | Mapping[str, tuple[float, float]] | None" = None,
        absolute_tolerance=None,
        taylor_bounds=None,
        resume: "BoundedFitResult | None" = None
    ))]
    fn new(
        bounds: Option<Py<PyAny>>,
        absolute_tolerance: Option<f64>,
        taylor_bounds: Option<bool>,
        resume: Option<Py<PyBoundedFitResult>>,
    ) -> PyResult<Self> {
        let previous = resume.as_ref().map(Py::get);
        let absolute_tolerance = absolute_tolerance
            .unwrap_or_else(|| previous.map_or(1e-6, |result| result.absolute_tolerance));
        if !absolute_tolerance.is_finite() || absolute_tolerance <= 0.0 {
            return Err(PyValueError::new_err(
                "absolute_tolerance must be finite and positive",
            ));
        }
        let taylor_bounds =
            taylor_bounds.unwrap_or_else(|| previous.is_some_and(|result| result.taylor_bounds));
        Ok(Self {
            bounds,
            absolute_tolerance,
            taylor_bounds,
            resume,
        })
    }
}

#[pyclass(name = "BoundedFitConfig", module = "laddu", frozen)]
/// Configuration for certified minimization over a finite parameter box.
/// A fresh search defaults to declared bounds, an absolute tolerance of 1e-6,
/// and Taylor bounds disabled. Set `resume` to a previous result to inherit that
/// search's settings wherever the corresponding arguments are omitted.
pub struct PyBoundedFitConfig {
    bounds: Option<Py<PyAny>>,
    absolute_tolerance: f64,
    taylor_bounds: bool,
    resume: Option<Py<PyBoundedFitResult>>,
}

impl PyLikelihood {
    pub(super) fn run_bounded_fit(
        &self,
        py: Python<'_>,
        config: &PyBoundedFitConfig,
        initial: Option<&[f64]>,
        bounds: Option<&Bound<'_, PyAny>>,
        max_evaluations: usize,
    ) -> PyResult<PyBoundedFitResult> {
        let resume = config.resume.as_ref().map(Py::get);
        if resume.is_some_and(|previous| previous.likelihood.as_ptr() != Arc::as_ptr(&self.inner)) {
            return Err(PyValueError::new_err(
                "resume requires the original likelihood instance",
            ));
        }
        let layout = self.inner.params();
        let checkpoint = resume.map(|previous| &previous.checkpoint);
        let explicit_bounds =
            bounds.or_else(|| config.bounds.as_ref().map(|bounds| bounds.bind(py)));
        let bounds = match (
            explicit_bounds,
            checkpoint.and_then(CertifiedCheckpoint::domain),
        ) {
            (None, Some(domain)) => domain.iter().copied().map(endpoints).collect(),
            (provided, _) => parameter_box(layout, provided)?
                .into_iter()
                .map(endpoints)
                .collect::<Vec<_>>(),
        };
        let absolute_tolerance = config.absolute_tolerance;
        let taylor_bounds = config.taylor_bounds;
        let (status, checkpoint) = py
            .detach(|| {
                minimize_bounded_with_checkpoint(
                    &self.inner,
                    Some(&bounds),
                    absolute_tolerance,
                    max_evaluations,
                    BoundedSearchOptions {
                        initial,
                        taylor_bounds,
                    },
                    checkpoint,
                )
            })
            .map_err(to_py_err)?;
        Ok(PyBoundedFitResult {
            status,
            checkpoint,
            likelihood: Arc::downgrade(&self.inner),
            absolute_tolerance,
            taylor_bounds,
            names: layout
                .free_parameters()
                .map(|parameter| parameter.name().to_owned())
                .collect(),
        })
    }
}
