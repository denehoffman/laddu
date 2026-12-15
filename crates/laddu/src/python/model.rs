mod prediction;

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use laddu_compile::{CompileOptions, CompiledModel, OptimizationBudget};
use laddu_expr::{ExprGraph, ExprNode, parameters::ParamState};
use laddu_runtime::{Device, IntervalModel, PreparedModel};
use numpy::{PyArray1, PyArray2};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyDict, PyMapping},
};

use super::{
    cross_section::PyEnsemble,
    data::PyDataset,
    error::to_py_err,
    expr::PyExpr,
    float_vec, interval,
    parameters::{PyParameterSpec, PyParameterUpdate},
    runtime::PyExecution,
    visualization::{
        PyNodeStyleRule, expression_dot, expression_equation, expression_latex, expression_svg,
        expression_tree,
    },
};

/// Resolve Python parameter values into the model's free-parameter order.
///
/// A sequence is accepted verbatim. A mapping starts from the model's default
/// values and replaces entries whose parameter names are present.
///
/// Raises
/// ------
/// TypeError
///     If `values` is neither a numeric sequence nor a mapping, or a mapped
///     value is not numeric.
/// LadduError
///     If the compiled parameter layout is inconsistent.
pub fn model_free_values(model: &CompiledModel, values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(values) = float_vec(values) {
        return Ok(values);
    }
    if let Ok(mapping) = values.cast::<PyDict>() {
        let mut out = model.params().initial_free_values();
        for (index, id) in model.params().free_params().iter().enumerate() {
            let name = model.params().name(*id).map_err(to_py_err)?;
            if let Some(value) = mapping.get_item(name)? {
                out[index] = value.extract()?;
            }
        }
        return Ok(out);
    }
    Err(PyTypeError::new_err(
        "parameters must be a numeric sequence or dict keyed by parameter name",
    ))
}

#[pyclass(name = "Model", module = "laddu", frozen)]
#[derive(Clone)]
/// A compiled symbolic model ready for repeated dataset evaluation.
///
/// Parameters
/// ----------
/// expr : Expr
///     Root expression to compile. Compilation validates shapes and parameters,
///     optimizes the graph, and prepares it for the selected runtime backend.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> slope = ld.parameter("slope", initial=2.0)
/// >>> model = ld.Model(slope * ld.scalar("x"))
/// >>> model.parameter_names
/// ['slope']
pub struct PyModel {
    pub(crate) inner: CompiledModel,
    interval: Arc<OnceLock<Result<IntervalModel, String>>>,
}

fn compile_options(exact_solver_seconds: f64) -> PyResult<CompileOptions> {
    if !exact_solver_seconds.is_finite() || exact_solver_seconds < 0.0 {
        return Err(PyValueError::new_err(
            "exact_solver_seconds must be finite and nonnegative",
        ));
    }
    Ok(
        CompileOptions::default().with_optimization_budget(OptimizationBudget {
            solver_seconds: exact_solver_seconds,
            ..OptimizationBudget::default()
        }),
    )
}

impl PyModel {
    fn from_compiled(inner: CompiledModel) -> Self {
        Self {
            inner,
            interval: Arc::new(OnceLock::new()),
        }
    }

    fn interval_model(&self) -> PyResult<&IntervalModel> {
        self.interval
            .get_or_init(|| IntervalModel::prepare(&self.inner).map_err(|err| err.to_string()))
            .as_ref()
            .map_err(to_py_err)
    }

    fn gradient_evaluations(
        &self,
        py: Python<'_>,
        dataset: Option<&PyDataset>,
        free: &[f64],
        execution: &PyExecution,
    ) -> PyResult<Vec<laddu_runtime::ValueGradient>> {
        let params = self.inner.params().values(free).map_err(to_py_err)?;
        if dataset.is_none() {
            self.validate_without_dataset(execution.inner.requested_device())?;
        }
        let plan = PreparedModel::prepare(&self.inner, &execution.inner).map_err(to_py_err)?;
        let Some(dataset) = dataset else {
            let evaluation = py
                .detach(move || match plan {
                    PreparedModel::Cpu(plan) => plan.evaluate_with_gradient(&params),
                    #[cfg(feature = "wgpu")]
                    PreparedModel::Wgpu(_) => Err(laddu_runtime::RuntimeError::Wgpu(
                        "model evaluation without a dataset is not supported by the GPU backend"
                            .into(),
                    )),
                })
                .map_err(to_py_err)?;
            return Ok(vec![evaluation]);
        };
        let dataset = dataset.inner.clone();
        let evaluations = py
            .detach(move || {
                let mut evaluations = Vec::new();
                for batch in dataset
                    .batches()
                    .map_err(|error| laddu_runtime::RuntimeError::Data(error.to_string()))?
                {
                    evaluations.extend(plan.evaluate_batch_with_gradient(
                        &params,
                        &batch.map_err(|error| {
                            laddu_runtime::RuntimeError::Data(error.to_string())
                        })?,
                    )?);
                }
                Ok::<_, laddu_runtime::RuntimeError>(evaluations)
            })
            .map_err(to_py_err)?;
        Ok(evaluations)
    }

    fn validate_without_dataset(&self, device: &Device) -> PyResult<()> {
        if matches!(device, Device::Gpu(_)) {
            return Err(to_py_err(
                "model evaluation without a dataset is not supported by the GPU backend",
            ));
        }
        // The parameter-only JIT entry point cannot read event inputs.
        for node in self.inner.graph().nodes() {
            let input = match node {
                ExprNode::EventScalar(name) => format!("scalar '{name}'"),
                ExprNode::EventP4Component { name, component } => {
                    format!("four-momentum '{name}.{}'", component.label())
                }
                _ => continue,
            };
            return Err(to_py_err(laddu_runtime::RuntimeError::Data(format!(
                "model requires event input {input}; provide a dataset to evaluate it"
            ))));
        }
        Ok(())
    }
}

#[pymethods]
impl PyModel {
    /// Compile a symbolic expression into a model.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If expression shapes, metadata, or parameter definitions are invalid.
    #[new]
    #[pyo3(signature = (expr, *, exact_solver_seconds=0.0))]
    fn new(expr: &PyExpr, exact_solver_seconds: f64) -> PyResult<Self> {
        Ok(Self::from_compiled(
            CompiledModel::from_expr_with_options(
                &expr.inner,
                &compile_options(exact_solver_seconds)?,
            )
            .map_err(to_py_err)?,
        ))
    }

    /// Enclose the model with outward-rounded interval arithmetic.
    ///
    /// The model builds and retains its interval evaluator on the first call.
    ///
    /// Parameters
    /// ----------
    /// dataset : Dataset or None
    ///     Local dataset whose input columns supply one fixed event per row.
    /// parameters : sequence, mapping, or None
    ///     Overrides for this call, in :attr:`parameter_names` order or keyed by
    ///     free-parameter name. Supply a number for a singleton or a pair of
    ///     endpoints. ``None`` leaves that endpoint unbounded. Omitted
    ///     parameters use their declared bounds, with missing limits unbounded.
    /// event_bounds : mapping or None
    ///     One event box with finite endpoints, for example
    ///     ``{'scalars': {'x': (0., 1.)}, 'p4': {'beam': {'e': (4., 5.)}}}``.
    ///     Four-momentum components are ``e``, ``px``, ``py``, and ``pz``.
    ///     Supply either an event box or a dataset when the model needs event inputs.
    /// real : bool
    ///     Return the enclosure of the real component only.
    ///
    /// Returns
    /// -------
    /// tuple or numpy.ndarray
    ///     A pair ``(lo, hi)`` with ``real=True``. A complex result is
    ///     ``((re_lo, re_hi), (im_lo, im_hi))``. Dataset results are float64
    ///     arrays of shape ``(n, 2)`` or ``(n, 2, 2)``, respectively.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     Input bounds or event data are incompatible with the model.
    /// IntervalDomainError
    ///     An operation or solve could not be verified over the entire box.
    #[pyo3(signature = (dataset=None, *, parameters=None, event_bounds=None, real=false))]
    fn evaluate_bounded<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&PyDataset>,
        parameters: Option<&Bound<'_, PyAny>>,
        event_bounds: Option<&Bound<'_, PyMapping>>,
        real: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        interval::evaluate(
            self.interval_model()?,
            py,
            dataset,
            parameters,
            event_bounds,
            real,
        )
    }

    /// Serialize the source expression graph to JSON.
    fn to_json(&self) -> PyResult<String> {
        super::to_json(&self.inner)
    }

    /// Compile a serialized model source graph.
    #[staticmethod]
    #[pyo3(signature = (json, *, exact_solver_seconds=0.0))]
    fn from_json(json: &str, exact_solver_seconds: f64) -> PyResult<Self> {
        let graph: ExprGraph = super::from_json(json)?;
        Ok(Self::from_compiled(
            CompiledModel::from_graph_with_options(graph, &compile_options(exact_solver_seconds)?)
                .map_err(to_py_err)?,
        ))
    }

    #[getter]
    /// dict[str, object]: Equality-search and extraction outcomes.
    fn optimization_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let diagnostics = self.inner.optimization_diagnostics().ok_or_else(|| {
            PyRuntimeError::new_err("optimization diagnostics are unavailable for this model")
        })?;
        let output = PyDict::new(py);
        output.set_item("rounds", diagnostics.rounds())?;
        output.set_item("explored_nodes", diagnostics.explored_nodes())?;
        output.set_item("stop_reason", diagnostics.stop_reason())?;
        output.set_item("execution_exact", diagnostics.execution_exact())?;
        output.set_item("execution_fallback", diagnostics.execution_fallback())?;
        output.set_item("normalization_exact", diagnostics.normalization_exact())?;
        output.set_item(
            "normalization_fallback",
            diagnostics.normalization_fallback(),
        )?;
        Ok(output)
    }

    fn __repr__(&self) -> String {
        format!("Model(parameters={:?})", self.parameter_names())
    }

    fn __str__(&self) -> String {
        self.inner.graph().to_string()
    }

    /// Return the optimized model as a compact mathematical equation.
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
        expression_equation(self.inner.graph(), colors, style_rules)
    }

    /// Return the optimized model as a LaTeX math-mode fragment.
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
        expression_latex(self.inner.graph(), colors, style_rules)
    }

    /// Return an indented tree representation of the optimized model graph.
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
        expression_tree(self.inner.graph(), colors, expand_repeated, style_rules)
    }

    /// Return the optimized model graph as Graphviz DOT source.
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
        expression_dot(self.inner.graph(), colors, expand_repeated, style_rules)
    }

    /// Render the optimized model graph to an SVG file.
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
            self.inner.graph(),
            &path,
            colors,
            expand_repeated,
            style_rules,
        )
    }

    #[getter]
    /// list of str: Free parameter names in evaluation order.
    fn parameter_names(&self) -> Vec<String> {
        self.inner
            .params()
            .free_params()
            .iter()
            .map(|id| {
                self.inner
                    .params()
                    .name(*id)
                    .unwrap_or("<invalid>")
                    .to_owned()
            })
            .collect()
    }

    #[getter]
    /// list of float: Default values for all free parameters.
    fn default_parameters(&self) -> Vec<f64> {
        self.inner.params().initial_free_values()
    }

    #[getter]
    /// dict[str, ParameterSpec]: Definitions of all named parameters, sorted by name.
    ///
    /// Includes fixed parameters and parameters whose contributions were optimized
    /// away. The dictionary is a detached snapshot and its records are immutable.
    /// Evaluation and gradient ordering still follow :attr:`parameter_names`.
    fn parameter_specs(&self) -> BTreeMap<String, PyParameterSpec> {
        self.inner
            .params()
            .specs()
            .iter()
            .map(|parameter| {
                (
                    parameter.name().to_owned(),
                    PyParameterSpec::from(parameter),
                )
            })
            .collect()
    }

    #[getter]
    /// dict[str, float]: Fixed parameter names and values, sorted by name.
    ///
    /// Changing the returned dictionary does not change this model.
    fn fixed_parameters(&self) -> BTreeMap<String, f64> {
        self.inner
            .params()
            .specs()
            .iter()
            .filter_map(|parameter| match parameter.state() {
                ParamState::Fixed(value) => Some((parameter.name().to_owned(), *value)),
                ParamState::Free => None,
            })
            .collect()
    }

    #[pyo3(signature = (*, seed=0))]
    /// Sample reproducible initial values from parameter initialization ranges.
    ///
    /// Parameters
    /// ----------
    /// seed : int, default=0
    ///     Random seed.
    fn sample_parameters(&self, seed: u64) -> Vec<f64> {
        self.inner.params().sample_initial(seed)
    }

    /// Compile a model from the terms selected by :meth:`Expr.project`.
    ///
    /// The projected model may have fewer parameters. Check its
    /// ``parameter_names`` before passing an ordered parameter vector.
    /// Projecting again narrows the selection and retains the original
    /// set of known tag names.
    ///
    /// Parameters
    /// ----------
    /// tags : Tag, TagSelection, or sequence of str
    ///     Use ``wave & resonance`` for a resonance within a wave, ``wave | resonance``
    ///     for their union and ``wave & ~resonance`` for the rest of the wave.
    ///     A list of names selects their union. An empty list selects nothing.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If a tag is unknown, the selection splits a nonlinear operation,
    ///     or the projected expression cannot be compiled.
    #[pyo3(signature = (tags: "Tag | TagSelection | Sequence[str]", *, exact_solver_seconds=0.0))]
    fn projection(
        &self,
        tags: super::tags::Selection,
        exact_solver_seconds: f64,
    ) -> PyResult<Self> {
        Ok(Self::from_compiled(
            self.inner
                .project_with_options(
                    &tags.into_selection(),
                    &compile_options(exact_solver_seconds)?,
                )
                .map_err(to_py_err)?,
        ))
    }

    /// Apply a batch of parameter edits and return a recompiled model.
    ///
    /// Edits apply to the retained source definitions, including fixed parameters
    /// optimized into constants. All occurrences of a shared name are updated.
    /// The complete batch is validated and compiled once; this model is unchanged.
    ///
    /// Parameters
    /// ----------
    /// updates : dict[str, ParameterUpdate]
    ///     Updates keyed by parameter name. Unlisted parameters and omitted fields
    ///     retain their current definitions. Inspect :attr:`parameter_specs` to
    ///     discover names and settings.
    ///
    /// Returns
    /// -------
    /// Model
    ///     New model with updated definitions and its own free-parameter ordering.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If names are not strings or values are not ParameterUpdate objects.
    /// LadduError
    ///     If a name is unknown, a resulting definition is invalid, or compilation fails.
    #[pyo3(signature = (updates: "dict[str, ParameterUpdate]", *, exact_solver_seconds=0.0))]
    fn with_parameters(
        &self,
        updates: &Bound<'_, PyDict>,
        exact_solver_seconds: f64,
    ) -> PyResult<Self> {
        let updates = updates
            .iter()
            .map(|(name, update)| {
                Ok((
                    name.extract::<String>()?,
                    update
                        .extract::<PyRef<'_, PyParameterUpdate>>()?
                        .inner
                        .clone(),
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self::from_compiled(
            self.inner
                .with_parameters_with_options(updates, &compile_options(exact_solver_seconds)?)
                .map_err(to_py_err)?,
        ))
    }

    #[pyo3(signature = (
        dataset=None,
        *,
        parameters: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | Ensemble | None" = None,
        execution=None,
        real=false
    ) -> "complex | float | numpy.typing.NDArray[numpy.complex128 | numpy.float64]")]
    /// Evaluate a scalar model at parameter values, optionally for each event.
    ///
    /// Parameters
    /// ----------
    /// dataset : Dataset or None, optional
    ///     Events containing any required scalar and four-vector columns.
    ///     Omit or pass ``None`` for expressions that need no event inputs.
    /// parameters : sequence of float, dict or Ensemble, optional
    ///     Free values in :attr:`parameter_names` order, or a partial mapping by
    ///     name. Omitted mapping entries use their defaults; omitting
    ///     ``parameters`` uses :attr:`default_parameters`. Fixed parameters
    ///     retain their fixed values and are not part of the ordered sequence.
    ///     An Ensemble must supply every free model parameter by name. Extra
    ///     coordinates from a joint fit are ignored. Results retain draw order.
    /// execution : Execution, optional
    ///     Runtime backend configuration. Without a dataset, defaults to
    ///     automatic CPU/JIT selection; explicit CPU/JIT precision and
    ///     differentiation settings are honored. GPU execution requires a
    ///     dataset and is rejected otherwise, without falling back to CPU.
    /// real : bool, default=False
    ///     Return only real components: a Python ``float`` without a dataset,
    ///     or a ``float64`` array with one.
    ///
    /// Returns
    /// -------
    /// complex or float or numpy.ndarray
    ///     Without a dataset, one Python ``complex`` (``float`` if ``real=True``).
    ///     With a dataset, an array of shape ``(n_events,)`` and dtype
    ///     ``complex128`` (``float64`` if ``real=True``). A supplied one-event
    ///     dataset retains its event dimension, returning shape ``(1,)``.
    ///     An ensemble adds a leading draw axis, even for a single draw.
    ///     The returned array holds all draw-event pairs in memory.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If the parameter representation is invalid.
    /// LadduError
    ///     If the result is not scalar, required event inputs are missing,
    ///     GPU execution is requested without a dataset, or preparation,
    ///     parameter validation, dataset reading, or evaluation fails.
    ///
    /// Notes
    /// -----
    /// Vector and matrix operations may appear inside a scalar expression.
    /// Select an individual vector component (``vector[i]``) or matrix element
    /// (``matrix.at(i, j)``) before building the model; whole-array results
    /// are not supported.
    ///
    /// Examples
    /// --------
    /// >>> import laddu as ld
    /// >>> z = ld.complex(ld.parameter('x'), ld.parameter('y'))
    /// >>> model = ld.Model(z * z + 1.0)
    /// >>> model.evaluate(parameters={'x': 2.0, 'y': 3.0})
    /// (-4+12j)
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&PyDataset>,
        parameters: Option<&Bound<'_, PyAny>>,
        execution: Option<&PyExecution>,
        real: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        if let Some(values) = parameters
            && let Ok(ensemble) = values.cast::<PyEnsemble>()
        {
            return self.evaluate_ensemble(py, dataset, &ensemble.borrow(), &execution, real);
        }
        let free = match parameters {
            Some(values) => model_free_values(&self.inner, values)?,
            None => self.inner.params().initial_free_values(),
        };
        let params = self.inner.params().values(&free).map_err(to_py_err)?;
        if dataset.is_none() {
            self.validate_without_dataset(execution.inner.requested_device())?;
        }
        let plan = PreparedModel::prepare(&self.inner, &execution.inner).map_err(to_py_err)?;
        let Some(dataset) = dataset else {
            let value = py
                .detach(move || match plan {
                    PreparedModel::Cpu(plan) => plan.evaluate(&params),
                    #[cfg(feature = "wgpu")]
                    PreparedModel::Wgpu(_) => Err(laddu_runtime::RuntimeError::Wgpu(
                        "model evaluation without a dataset is not supported by the GPU backend"
                            .into(),
                    )),
                })
                .map_err(to_py_err)?;
            return if real {
                value.re.into_bound_py_any(py)
            } else {
                value.into_bound_py_any(py)
            };
        };
        let dataset = dataset.inner.clone();
        let values = py
            .detach(move || {
                let mut values = Vec::new();
                for batch in dataset
                    .batches()
                    .map_err(|error| laddu_runtime::RuntimeError::Data(error.to_string()))?
                {
                    values.extend(plan.evaluate_batch(
                        &params,
                        &batch.map_err(|error| {
                            laddu_runtime::RuntimeError::Data(error.to_string())
                        })?,
                    )?);
                }
                Ok::<_, laddu_runtime::RuntimeError>(values)
            })
            .map_err(to_py_err)?;
        if real {
            Ok(
                PyArray1::from_vec(py, values.into_iter().map(|value| value.re).collect())
                    .into_any(),
            )
        } else {
            Ok(PyArray1::from_vec(py, values).into_any())
        }
    }

    #[pyo3(signature = (
        dataset=None,
        *,
        parameters: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        execution=None,
        real=false
    ) -> "tuple[complex | float | numpy.typing.NDArray[numpy.complex128 | numpy.float64], numpy.typing.NDArray[numpy.complex128 | numpy.float64]]")]
    /// Evaluate a scalar model and its derivatives with respect to free parameters.
    ///
    /// Parameters
    /// ----------
    /// dataset : Dataset or None, optional
    ///     Events containing any required scalar and four-vector columns.
    ///     Omit or pass ``None`` for expressions that need no event inputs.
    /// parameters : sequence of float or dict, optional
    ///     Free values in :attr:`parameter_names` order, or a partial mapping by
    ///     name. Omitted mapping entries use their defaults; omitting
    ///     ``parameters`` uses :attr:`default_parameters`. Fixed parameters
    ///     retain their fixed values and do not contribute gradient entries.
    /// execution : Execution, optional
    ///     Runtime backend configuration. Without a dataset, defaults to
    ///     automatic CPU/JIT selection; explicit CPU/JIT precision and
    ///     differentiation settings are honored. GPU execution requires a
    ///     dataset and is rejected otherwise, without falling back to CPU.
    /// real : bool, default=False
    ///     Return real components of both values and derivatives, not their
    ///     magnitudes. Arrays have dtype ``float64`` instead of ``complex128``.
    ///
    /// Returns
    /// -------
    /// values : complex or float or numpy.ndarray
    ///     Without a dataset, one Python ``complex`` (``float`` if ``real=True``).
    ///     With a dataset, an array of shape ``(n_events,)``. A supplied one-event
    ///     dataset retains shape ``(1,)``.
    /// gradients : numpy.ndarray
    ///     Shape ``(n_free_parameters,)`` without a dataset, or
    ///     ``(n_events, n_free_parameters)`` with one, including when there is
    ///     only one event. Entries follow :attr:`parameter_names` order and
    ///     differentiate with respect to the real free parameter values.
    ///     With no free parameters, these shapes are ``(0,)`` and
    ///     ``(n_events, 0)`` respectively. Value and gradient arrays have dtype
    ///     ``complex128`` (``float64`` if ``real=True``).
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If the parameter representation is invalid.
    /// LadduError
    ///     If the result is not scalar, required event inputs are missing,
    ///     GPU execution is requested without a dataset, or automatic
    ///     differentiation, preparation, parameter validation, reading, or
    ///     evaluation fails.
    ///
    /// Notes
    /// -----
    /// Vector and matrix operations may appear inside a scalar expression.
    /// Select an individual component or element before building the model;
    /// whole-array results and their Jacobians are not supported.
    ///
    /// Examples
    /// --------
    /// >>> import laddu as ld
    /// >>> z = ld.complex(ld.parameter('x'), ld.parameter('y'))
    /// >>> model = ld.Model(z * z + 1.0)
    /// >>> value, gradient = model.value_and_gradient(parameters={'x': 2.0, 'y': 3.0})
    /// >>> value
    /// (-4+12j)
    /// >>> model.parameter_names
    /// ['x', 'y']
    /// >>> gradient.tolist()
    /// [(4+6j), (-6+4j)]
    fn value_and_gradient<'py>(
        &self,
        py: Python<'py>,
        dataset: Option<&PyDataset>,
        parameters: Option<&Bound<'_, PyAny>>,
        execution: Option<&PyExecution>,
        real: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let free = match parameters {
            Some(values) => model_free_values(&self.inner, values)?,
            None => self.inner.params().initial_free_values(),
        };
        let evaluations = self.gradient_evaluations(py, dataset, &free, &execution)?;
        if dataset.is_none() {
            let evaluation = &evaluations[0];
            return if real {
                Ok((
                    evaluation.value().re.into_bound_py_any(py)?,
                    PyArray1::from_vec(
                        py,
                        evaluation.gradient().iter().map(|value| value.re).collect(),
                    )
                    .into_any(),
                ))
            } else {
                Ok((
                    evaluation.value().into_bound_py_any(py)?,
                    PyArray1::from_vec(py, evaluation.gradient().to_vec()).into_any(),
                ))
            };
        };
        if real {
            let values = evaluations.iter().map(|value| value.value().re).collect();
            let gradients = evaluations
                .iter()
                .map(|value| value.gradient().iter().map(|entry| entry.re).collect())
                .collect::<Vec<Vec<f64>>>();
            Ok((
                PyArray1::from_vec(py, values).into_any(),
                PyArray2::from_vec2(py, &gradients)?.into_any(),
            ))
        } else {
            let values = evaluations.iter().map(|value| value.value()).collect();
            let gradients = evaluations
                .iter()
                .map(|value| value.gradient().to_vec())
                .collect::<Vec<_>>();
            Ok((
                PyArray1::from_vec(py, values).into_any(),
                PyArray2::from_vec2(py, &gradients)?.into_any(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use laddu_expr::event_scalar;
    use laddu_runtime::GpuOptions;

    use super::*;

    #[test]
    fn visualization_methods_render_the_optimized_model_graph() {
        let expression = PyExpr::from(event_scalar("mass") + 1.0);
        let model = PyModel::new(&expression, 0.0).unwrap();

        assert!(model.equation(None, None).unwrap().contains("mass"));
        assert!(model.latex(None, None).unwrap().contains("mass"));
        assert!(
            model
                .tree(None, true, None)
                .unwrap()
                .contains("ExprGraph(root=#")
        );
        assert!(
            model
                .dot(None, false, None)
                .unwrap()
                .contains("digraph ExprGraph")
        );
        let path = std::env::temp_dir().join(format!(
            "laddu-model-visualization-{}.svg",
            std::process::id()
        ));
        model.svg(path.clone(), None, false, None).unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("<svg"));
        std::fs::remove_file(path).unwrap();
        assert_eq!(model.__str__(), model.equation(None, None).unwrap());
    }

    #[test]
    fn dataset_free_validation_rejects_gpu_without_initializing_hardware() {
        Python::initialize();
        let expression: laddu_expr::Expr = laddu_expr::parameter!("x").into();
        let model = PyModel::new(&PyExpr::from(expression), 0.0).unwrap();
        let error = model
            .validate_without_dataset(&Device::Gpu(GpuOptions::default()))
            .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("model evaluation without a dataset is not supported by the GPU backend")
        );
    }
}
