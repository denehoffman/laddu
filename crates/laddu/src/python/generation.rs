use laddu_generation::{
    ChannelGenerator, DEFAULT_PROOF_BOX_EVALUATIONS, EnvelopeMode, EnvelopeOverflow,
    GeneratedIndex, GenerationError, GenerationReport, ModelEvaluator, ProvenEnvelopeReport,
    UnweightedConfig, WeightedConfig,
};
use laddu_physics::{
    generation::{
        InitialMomentum, MassProposal, ScalarSource, TComponent, TDistribution, VertexProposal,
    },
    vectors::{RealVec3, RealVec4},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyAny, PyDict},
};

use super::{
    data::PyDataset,
    error::to_py_err,
    histogram::PyHistogram,
    model::{PyModel, model_free_values},
    runtime::{PyExecution, parse_memory_budget},
    topology::PyChannel,
};

fn generation_error(error: GenerationError) -> PyErr {
    match error {
        GenerationError::MatrixVerification(error) => {
            super::interval::matrix_verification_error(error)
        }
        _ => to_py_err(error),
    }
}

#[pyclass(name = "MassProposal", module = "laddu", frozen)]
#[derive(Clone)]
/// A fixed or uniformly sampled particle mass.
///
/// Parameters
/// ----------
/// value : float
///     Fixed mass, or the lower limit when ``high`` is provided.
/// high : float, optional
///     Exclusive upper limit of a uniform mass proposal.
///
/// Examples
/// --------
/// >>> import laddu as ld
/// >>> fixed = ld.generation.MassProposal(0.13957)
/// >>> broad = ld.generation.MassProposal(0.5, high=1.5)
pub struct PyMassProposal {
    pub(crate) inner: MassProposal,
}

#[pymethods]
impl PyMassProposal {
    /// Construct a mass proposal.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If a limit is non-finite, a fixed mass is negative, or ``high`` is
    ///     not greater than ``value``.
    #[new]
    #[pyo3(signature = (value, *, high=None))]
    fn new(value: f64, high: Option<f64>) -> PyResult<Self> {
        if !value.is_finite() || high.is_some_and(|high| !high.is_finite()) {
            return Err(PyValueError::new_err("mass limits must be finite"));
        }
        let inner = match high {
            Some(high) if high > value => MassProposal::uniform(value, high),
            Some(_) => return Err(PyValueError::new_err("uniform mass requires low < high")),
            None if value >= 0.0 => MassProposal::fixed(value),
            None => return Err(PyValueError::new_err("fixed mass must be non-negative")),
        };
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("MassProposal({:?})", self.inner)
    }
}

#[pyclass(name = "ScalarSource", module = "laddu", frozen)]
#[derive(Clone)]
/// A fixed, uniform, or histogram-backed generated scalar source.
pub struct PyScalarSource {
    pub(crate) inner: ScalarSource,
}

#[pymethods]
impl PyScalarSource {
    #[staticmethod]
    /// Use one fixed scalar value.
    fn fixed(value: f64) -> PyResult<Self> {
        let inner = ScalarSource::constant(value);
        inner.support().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    /// Sample uniformly from ``[low, high)``.
    fn uniform(low: f64, high: f64) -> PyResult<Self> {
        let inner = ScalarSource::uniform(low, high);
        inner.support().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    /// Sample from a piecewise-constant histogram.
    fn histogram(histogram: &PyHistogram) -> PyResult<Self> {
        let inner = ScalarSource::histogram(histogram.inner.clone());
        inner.support().map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("ScalarSource({:?})", self.inner)
    }
}

#[pyclass(name = "InitialMomentum", module = "laddu", frozen)]
#[derive(Clone)]
/// A fixed or sampled initial-state momentum prescription.
///
/// Use the static constructors to specify a complete four-vector, a
/// three-momentum with energy inferred from mass, or an energy distribution
/// along a fixed direction.
pub struct PyInitialMomentum {
    pub(crate) inner: InitialMomentum,
}

fn real_vec3(values: [f64; 3]) -> RealVec3 {
    RealVec3::new(values[0], values[1], values[2])
}

#[pymethods]
impl PyInitialMomentum {
    #[staticmethod]
    /// Use a fixed four-vector in ``(E, px, py, pz)`` order.
    ///
    /// Parameters
    /// ----------
    /// values : sequence of 4 float
    ///     Four-momentum components.
    fn p4(values: [f64; 4]) -> Self {
        Self {
            inner: InitialMomentum::p4(RealVec4::new(values[0], values[1], values[2], values[3])),
        }
    }

    #[staticmethod]
    /// Use a fixed three-momentum and infer energy from the particle mass.
    ///
    /// Parameters
    /// ----------
    /// values : sequence of 3 float
    ///     Cartesian momentum components.
    fn momentum(values: [f64; 3]) -> Self {
        Self {
            inner: InitialMomentum::momentum(real_vec3(values)),
        }
    }

    #[staticmethod]
    /// Use a fixed energy along a direction.
    ///
    /// Parameters
    /// ----------
    /// energy : float
    ///     Initial-state energy.
    /// direction : sequence of 3 float
    ///     Direction vector, normalized internally.
    #[pyo3(signature = (energy, *, direction))]
    fn energy(energy: f64, direction: [f64; 3]) -> Self {
        Self {
            inner: InitialMomentum::energy_direction(energy, real_vec3(direction)),
        }
    }

    #[staticmethod]
    /// Sample energy uniformly along a fixed direction.
    ///
    /// Parameters
    /// ----------
    /// low, high : float
    ///     Uniform energy limits with ``low < high``.
    /// direction : sequence of 3 float
    ///     Direction vector.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the energy interval is non-finite or empty.
    #[pyo3(signature = (*, low, high, direction))]
    fn uniform_energy(low: f64, high: f64, direction: [f64; 3]) -> PyResult<Self> {
        if !low.is_finite() || !high.is_finite() || high <= low {
            return Err(PyValueError::new_err(
                "uniform energy requires finite low < high",
            ));
        }
        Ok(Self {
            inner: InitialMomentum::energy_source_direction(
                ScalarSource::uniform(low, high),
                real_vec3(direction),
            ),
        })
    }

    #[staticmethod]
    /// Sample energy from a histogram along a fixed direction.
    ///
    /// Parameters
    /// ----------
    /// histogram : Histogram
    ///     Non-negative energy distribution.
    /// direction : sequence of 3 float
    ///     Direction vector.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If the histogram has no valid sampling support.
    #[pyo3(signature = (histogram, *, direction))]
    fn histogram_energy(histogram: &PyHistogram, direction: [f64; 3]) -> PyResult<Self> {
        let source = ScalarSource::histogram(histogram.inner.clone());
        source.support().map_err(to_py_err)?;
        Ok(Self {
            inner: InitialMomentum::energy_source_direction(source, real_vec3(direction)),
        })
    }
}

#[pyclass(name = "VertexProposal", module = "laddu", frozen)]
#[derive(Clone)]
/// A phase-space proposal distribution for one channel vertex.
pub struct PyVertexProposal {
    pub(crate) inner: VertexProposal,
}

#[pymethods]
impl PyVertexProposal {
    #[staticmethod]
    /// Create an isotropic decay proposal.
    fn isotropic() -> Self {
        Self {
            inner: VertexProposal::isotropic_decay(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (*, incoming, outgoing, slope=None, uniform_fraction=0.0, t_min=None, t_max=None))]
    /// Create a uniform, exponential, or mixed t-exchange proposal.
    ///
    /// Parameters
    /// ----------
    /// incoming, outgoing : str
    ///     Edge names defining the momentum transfer.
    /// slope : float, optional
    ///     Exponential slope. Omission selects a uniform distribution.
    /// uniform_fraction : float, default=0.0
    ///     Fraction mixed from a uniform component.
    /// t_min, t_max : float, optional
    ///     Optional momentum-transfer limits.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the mixture fraction or slope is invalid.
    /// LadduError
    ///     If the transfer limits do not form a valid interval.
    fn t_exchange(
        incoming: String,
        outgoing: String,
        slope: Option<f64>,
        uniform_fraction: f64,
        t_min: Option<f64>,
        t_max: Option<f64>,
    ) -> PyResult<Self> {
        if !uniform_fraction.is_finite() || !(0.0..=1.0).contains(&uniform_fraction) {
            return Err(PyValueError::new_err(
                "uniform_fraction must be between 0 and 1",
            ));
        }
        if slope.is_some_and(|slope| !slope.is_finite()) {
            return Err(PyValueError::new_err("t slope must be finite"));
        }
        let distribution = match slope {
            Some(_) if uniform_fraction == 1.0 => TDistribution::uniform(),
            Some(slope) if uniform_fraction > 0.0 => TDistribution::mixture([
                (uniform_fraction, TComponent::Uniform),
                (1.0 - uniform_fraction, TComponent::Exponential { slope }),
            ]),
            Some(slope) => TDistribution::exponential(slope),
            None => TDistribution::uniform(),
        }
        .with_limits(t_min, t_max)
        .map_err(to_py_err)?;
        Ok(Self {
            inner: VertexProposal::t_exchange((incoming, outgoing), distribution),
        })
    }

    #[staticmethod]
    /// Create a pole-shaped t-exchange proposal.
    ///
    /// Parameters
    /// ----------
    /// incoming, outgoing : str
    ///     Edge names defining the momentum transfer.
    /// exchange_mass : float
    ///     Non-negative pole mass.
    /// power : float
    ///     Positive pole power.
    #[pyo3(signature = (*, incoming, outgoing, exchange_mass, power))]
    fn t_exchange_pole(
        incoming: String,
        outgoing: String,
        exchange_mass: f64,
        power: f64,
    ) -> PyResult<Self> {
        if !exchange_mass.is_finite() || exchange_mass < 0.0 || !power.is_finite() || power <= 0.0 {
            return Err(PyValueError::new_err(
                "pole exchange_mass must be finite and non-negative and power must be finite and positive",
            ));
        }
        Ok(Self {
            inner: VertexProposal::t_exchange(
                (incoming, outgoing),
                TDistribution::pole(exchange_mass, power),
            ),
        })
    }

    #[staticmethod]
    /// Create a histogram-sampled t-exchange proposal.
    ///
    /// Parameters
    /// ----------
    /// incoming, outgoing : str
    ///     Edge names defining the momentum transfer.
    /// histogram : Histogram
    ///     Non-negative transfer distribution with positive total weight.
    #[pyo3(signature = (*, incoming, outgoing, histogram))]
    fn t_exchange_histogram(
        incoming: String,
        outgoing: String,
        histogram: &PyHistogram,
    ) -> PyResult<Self> {
        if histogram.inner.total_weight() <= 0.0
            || histogram.inner.counts().iter().any(|count| *count < 0.0)
        {
            return Err(PyValueError::new_err(
                "t-exchange histogram counts must be non-negative with positive total weight",
            ));
        }
        Ok(Self {
            inner: VertexProposal::t_exchange(
                (incoming, outgoing),
                TDistribution::histogram(histogram.inner.clone()),
            ),
        })
    }
}

#[pyclass(name = "GenerationReport", module = "laddu", frozen)]
#[derive(Clone)]
/// Diagnostics from a weighted or unweighted generation run.
///
/// Attributes
/// ----------
/// requested, produced, proposals, rejected : int
///     Event and proposal counts.
/// acceptance_rate : float
///     Produced events divided by proposals.
/// envelope : float or None
///     Unweighting envelope, when applicable.
/// maximum_weight, minimum_weight, sum_weights : float
///     Observed weight statistics.
/// seed : int
///     Random seed used for generation.
pub struct PyGenerationReport {
    inner: GenerationReport,
}

#[pymethods]
impl PyGenerationReport {
    #[getter]
    /// int: Number of requested output events.
    fn requested(&self) -> usize {
        self.inner.requested
    }
    #[getter]
    /// int: Number of events successfully produced.
    fn produced(&self) -> usize {
        self.inner.produced
    }
    #[getter]
    /// int: Number of phase-space proposals attempted.
    fn proposals(&self) -> usize {
        self.inner.proposals
    }
    #[getter]
    /// int: Number of rejected proposals.
    fn rejected(&self) -> usize {
        self.inner.rejected
    }
    #[getter]
    /// float: Fraction of proposals accepted.
    fn acceptance_rate(&self) -> f64 {
        self.inner.acceptance_rate()
    }
    #[getter]
    /// float or None: Unweighting envelope used by the run.
    fn envelope(&self) -> Option<f64> {
        self.inner.envelope
    }
    #[getter]
    /// float: Largest generated target weight. Proven-model diagnostics use interval midpoints.
    fn maximum_weight(&self) -> f64 {
        self.inner.maximum_weight
    }
    #[getter]
    /// float: Smallest generated target weight. Proven-model diagnostics use interval midpoints.
    fn minimum_weight(&self) -> f64 {
        self.inner.minimum_weight
    }
    #[getter]
    /// float: Sum of generated target weights. Proven-model diagnostics use interval midpoints.
    fn sum_weights(&self) -> f64 {
        self.inner.sum_weights
    }
    #[getter]
    /// int: Random seed used by the run.
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[getter]
    /// int: Event count selected for each generation chunk.
    fn chunk_events(&self) -> usize {
        self.inner.chunk_events
    }
    #[getter]
    /// int: Planned peak memory use in bytes.
    fn estimated_peak_bytes(&self) -> u64 {
        self.inner.estimated_peak_bytes
    }
    #[getter]
    /// int or None: Observed allocator high-water mark when available.
    fn actual_high_water_bytes(&self) -> Option<u64> {
        self.inner.actual_high_water_bytes
    }
    #[getter]
    /// tuple[float, float] or None: Proven phase-space weight enclosure.
    fn proven_weight_interval(&self) -> Option<(f64, f64)> {
        self.inner.proven_weight_interval
    }
    #[getter]
    /// int or None: Continuous proposal-coordinate count in the proven domain.
    fn proven_continuous_dimensions(&self) -> Option<usize> {
        self.inner.proven_continuous_dimensions
    }
    #[getter]
    /// int or None: Analytical piecewise-region count in the proven domain.
    fn proven_piecewise_regions(&self) -> Option<usize> {
        self.inner.proven_piecewise_regions
    }
    #[getter]
    /// int or None: Total enclosure evaluations in this proof.
    fn proven_box_evaluations(&self) -> Option<usize> {
        self.inner.proven_box_evaluations
    }
    #[getter]
    /// int or None: Adaptive interval subdivision count.
    fn proven_subdivisions(&self) -> Option<usize> {
        self.inner.proven_subdivisions
    }
    fn __repr__(&self) -> String {
        format!(
            "GenerationReport(produced={}, proposals={}, acceptance_rate={:.3})",
            self.inner.produced,
            self.inner.proposals,
            self.inner.acceptance_rate()
        )
    }
}

#[pyclass(name = "ProvenEnvelopeReport", module = "laddu", frozen)]
/// A certified enclosure of the generator's phase-space or model weights.
pub struct PyProvenEnvelopeReport {
    inner: ProvenEnvelopeReport,
}

#[pymethods]
impl PyProvenEnvelopeReport {
    #[getter]
    /// tuple[float, float]: Outward-rounded weight-interval endpoints.
    fn weight_interval(&self) -> (f64, f64) {
        self.inner.weight_bounds()
    }
    #[getter]
    /// float: Proven finite upper endpoint usable for rejection sampling.
    fn maximum_weight(&self) -> f64 {
        self.inner.maximum_weight
    }
    #[getter]
    /// int: Number of continuous proposal coordinates represented.
    fn continuous_dimensions(&self) -> usize {
        self.inner.continuous_dimensions
    }
    #[getter]
    /// int: Number of analytical piecewise regions represented.
    fn piecewise_regions(&self) -> usize {
        self.inner.piecewise_regions
    }
    #[getter]
    /// int: Total enclosure evaluations in this proof.
    fn box_evaluations(&self) -> usize {
        self.inner.box_evaluations
    }
    #[getter]
    /// int: Number of adaptive interval subdivisions.
    fn subdivisions(&self) -> usize {
        self.inner.subdivisions
    }
    fn __repr__(&self) -> String {
        format!(
            "ProvenEnvelopeReport(weight_interval={}, maximum_weight={})",
            self.inner.weight_interval, self.inner.maximum_weight
        )
    }
}

#[pyclass(name = "Generator", module = "laddu", frozen)]
/// A phase-space event generator compiled from a reaction channel.
///
/// Parameters
/// ----------
/// channel : Channel
///     Fully specified reaction topology and proposal configuration.
/// scalars : dict[str, ScalarSource], optional
///     Additional named scalar columns generated with every event.
pub struct PyGenerator {
    inner: ChannelGenerator,
}

fn model_values(
    model: &PyModel,
    parameters: Option<&Bound<'_, PyAny>>,
) -> PyResult<laddu_expr::parameters::ParamValues> {
    let values = match parameters {
        None => model.inner.params().initial_free_values(),
        Some(values) => model_free_values(&model.inner, values)?,
    };
    model.inner.params().values(&values).map_err(to_py_err)
}

fn default_index_dtype() -> Py<PyAny> {
    Python::attach(|py| pyo3::types::PyString::new(py, "uint64").into_any().unbind())
}

fn generation_index(
    name: Option<String>,
    dtype: &Bound<'_, PyAny>,
    start: u64,
) -> PyResult<Option<GeneratedIndex>> {
    match name {
        Some(name) => Ok(Some(GeneratedIndex {
            name,
            dtype: super::data::parse_column_dtype(dtype)?,
            start,
        })),
        None if start != 0 => Err(PyValueError::new_err("index_start requires index_column")),
        None => Ok(None),
    }
}

#[pymethods]
impl PyGenerator {
    /// Compile a channel into an event generator.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If masses, momenta, vertices, or proposals are incomplete.
    #[new]
    #[pyo3(signature = (channel, *, scalars: "dict[str, ScalarSource] | None" = None))]
    fn new(channel: &PyChannel, scalars: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut inner = ChannelGenerator::new(channel.inner.clone()).map_err(to_py_err)?;
        if let Some(scalars) = scalars {
            for (name, source) in scalars {
                let name = name.extract::<String>()?;
                let source = source.extract::<PyRef<'_, PyScalarSource>>()?;
                inner
                    .add_scalar(name, source.inner.clone())
                    .map_err(to_py_err)?;
            }
        }
        Ok(Self { inner })
    }

    /// Prove a fixed upper envelope for unit-model phase-space generation.
    #[pyo3(signature = (*, max_box_evaluations=DEFAULT_PROOF_BOX_EVALUATIONS))]
    fn phase_space_envelope(&self, max_box_evaluations: usize) -> PyResult<PyProvenEnvelopeReport> {
        self.inner
            .phase_space_envelope_with_budget(max_box_evaluations)
            .map(|inner| PyProvenEnvelopeReport { inner })
            .map_err(to_py_err)
    }

    /// Prove an enclosure of proposal weight times the model's real intensity.
    ///
    /// The model parameters are fixed for the proof. The maximum is a certified
    /// upper bound. An error indicates the proposal or model could not be certified.
    #[pyo3(signature = (model, *, parameters: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None, max_box_evaluations=DEFAULT_PROOF_BOX_EVALUATIONS))]
    fn model_envelope(
        &self,
        py: Python<'_>,
        model: &PyModel,
        parameters: Option<&Bound<'_, PyAny>>,
        max_box_evaluations: usize,
    ) -> PyResult<PyProvenEnvelopeReport> {
        let parameters = model_values(model, parameters)?;
        py.detach(|| {
            self.inner
                .model_envelope_with_budget(&model.inner, &parameters, max_box_evaluations)
        })
        .map(|inner| PyProvenEnvelopeReport { inner })
        .map_err(generation_error)
    }

    #[pyo3(signature = (
        events,
        *,
        model=None,
        parameters: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        execution=None,
        memory: "MemoryBudget | int | str | None" = None,
        seed=0,
        diagnostics=false,
        index_column=None,
        index_dtype: "object" = default_index_dtype(),
        index_start=0
    ))]
    #[allow(clippy::too_many_arguments)]
    /// Generate weighted phase-space events.
    ///
    /// Parameters
    /// ----------
    /// events : int
    ///     Number of events to produce.
    /// model : Model, optional
    ///     Model used as the event weight. Unit weights are used when omitted.
    /// parameters : sequence of float or dict, optional
    ///     Model parameter values.
    /// execution : Execution, optional
    ///     Runtime used to evaluate ``model``.
    /// memory : MemoryBudget, int, or str, optional
    ///     Host-memory budget used to choose the proposal chunk size.
    /// seed : int, default=0
    ///     Random seed.
    /// diagnostics : bool, default=False
    ///     Collect additional generation diagnostics.
    /// index_column : str, optional
    ///     Exact integer column containing final output row ordinals.
    /// index_dtype : str or numpy dtype, default='uint64'
    ///     Unsigned storage dtype; canonical and Rust names are accepted.
    /// index_start : int, default=0
    ///     First output index. The full range is checked before generation.
    ///     Indices are contiguous after rejection and final thinning.
    ///
    /// Returns
    /// -------
    /// dataset : Dataset
    ///     Generated events with model weights.
    /// report : GenerationReport
    ///     Counts and weight statistics.
    fn weighted(
        &self,
        py: Python<'_>,
        events: usize,
        model: Option<&PyModel>,
        parameters: Option<&Bound<'_, PyAny>>,
        execution: Option<&PyExecution>,
        memory: Option<&Bound<'_, PyAny>>,
        seed: u64,
        diagnostics: bool,
        index_column: Option<String>,
        index_dtype: Py<PyAny>,
        index_start: u64,
    ) -> PyResult<(PyDataset, PyGenerationReport)> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let evaluator = model
            .map(|model| {
                ModelEvaluator::prepare(
                    &model.inner,
                    model_values(model, parameters)?,
                    &execution.inner,
                )
                .map_err(to_py_err)
            })
            .transpose()?;
        let config = WeightedConfig {
            events,
            memory: memory
                .map(parse_memory_budget)
                .transpose()?
                .unwrap_or(laddu_runtime::MemoryBudget::Auto),
            seed,
            diagnostics,
            index: generation_index(index_column, index_dtype.bind(py), index_start)?,
        };
        let (dataset, report) = py
            .detach(|| {
                self.inner
                    .generate_weighted_dataset(config, evaluator.as_ref())
            })
            .map_err(to_py_err)?;
        Ok((
            PyDataset { inner: dataset },
            PyGenerationReport { inner: report },
        ))
    }

    #[pyo3(signature = (
        events,
        model=None,
        *,
        parameters: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | dict[str, float] | None" = None,
        execution=None,
        memory: "MemoryBudget | int | str | None" = None,
        seed=0,
        max_proposals=None,
        max_weight=None,
        proven_envelope=false,
        max_box_evaluations=None,
        pilot_proposals=10_000,
        safety_factor=2.0,
        grow_envelope=false,
        diagnostics=false,
        index_column=None,
        index_dtype: "object" = default_index_dtype(),
        index_start=0
    ))]
    #[allow(clippy::too_many_arguments)]
    /// Generate accept-reject unweighted events.
    ///
    /// Parameters
    /// ----------
    /// events : int
    ///     Number of accepted events to produce.
    /// model : Model, optional
    ///     Non-negative event intensity used for accept-reject sampling. When
    ///     omitted, the phase-space proposal weight is used directly.
    /// parameters : sequence of float or dict, optional
    ///     Model parameter values.
    /// execution : Execution, optional
    ///     Runtime used to evaluate ``model``.
    /// memory : MemoryBudget, int, or str, optional
    ///     Host-memory budget used to choose the proposal chunk size.
    /// seed : int, default=0
    ///     Random seed.
    /// max_proposals : int, optional
    ///     Stop with an error after this many proposals.
    /// max_weight : float, optional
    ///     Strict known envelope. If omitted, estimate one with a pilot run.
    /// proven_envelope : bool, default=False
    ///     Prove a fixed envelope with maryada. With a model, certify each
    ///     accept/reject decision against the mathematical source expression.
    /// max_box_evaluations : int, optional
    ///     Enclosure evaluation budget, including trial boxes. Defaults to 2049.
    /// pilot_proposals : int, default=10000
    ///     Number of proposals used for envelope estimation.
    /// safety_factor : float, default=2.0
    ///     Multiplier applied to pilot or grown envelopes.
    /// grow_envelope : bool, default=False
    ///     Grow an underestimated envelope instead of raising an error.
    /// diagnostics : bool, default=False
    ///     Collect additional generation diagnostics.
    /// index_column : str, optional
    ///     Exact integer column containing final output row ordinals.
    /// index_dtype : str or numpy dtype, default='uint64'
    ///     Unsigned storage dtype; canonical and Rust names are accepted.
    /// index_start : int, default=0
    ///     First output index. The full range is checked before generation.
    ///     Indices are contiguous after rejection and final thinning.
    ///
    /// Returns
    /// -------
    /// dataset : Dataset
    ///     Accepted unit-weight events.
    /// report : GenerationReport
    ///     Acceptance and envelope statistics.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If model evaluation fails, the envelope is exceeded in strict mode,
    ///     or the proposal limit is reached.
    fn unweighted(
        &self,
        py: Python<'_>,
        events: usize,
        model: Option<&PyModel>,
        parameters: Option<&Bound<'_, PyAny>>,
        execution: Option<&PyExecution>,
        memory: Option<&Bound<'_, PyAny>>,
        seed: u64,
        max_proposals: Option<usize>,
        max_weight: Option<f64>,
        proven_envelope: bool,
        max_box_evaluations: Option<usize>,
        pilot_proposals: usize,
        safety_factor: f64,
        grow_envelope: bool,
        diagnostics: bool,
        index_column: Option<String>,
        index_dtype: Py<PyAny>,
        index_start: u64,
    ) -> PyResult<(PyDataset, PyGenerationReport)> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        if model.is_none() && parameters.is_some() {
            return Err(PyValueError::new_err("parameters require a model"));
        }
        if max_box_evaluations.is_some() && !proven_envelope {
            return Err(PyValueError::new_err(
                "max_box_evaluations requires a proven envelope",
            ));
        }
        if proven_envelope && max_weight.is_some() {
            return Err(PyValueError::new_err(
                "proven_envelope and max_weight are mutually exclusive",
            ));
        }
        if proven_envelope && grow_envelope {
            return Err(PyValueError::new_err(
                "proven_envelope cannot be combined with grow_envelope",
            ));
        }
        let evaluator = model
            .map(|model| {
                let parameters = model_values(model, parameters)?;
                if proven_envelope {
                    Ok(ModelEvaluator::for_proven_model(
                        &model.inner,
                        parameters,
                        &execution.inner,
                    ))
                } else {
                    ModelEvaluator::prepare(&model.inner, parameters, &execution.inner)
                        .map_err(to_py_err)
                }
            })
            .transpose()?;
        let envelope = match (proven_envelope, max_weight) {
            (true, None) if model.is_some() => EnvelopeMode::ProvenModel,
            (true, None) => EnvelopeMode::ProvenPhaseSpace,
            (false, Some(max_weight)) => EnvelopeMode::Strict { max_weight },
            (false, None) => EnvelopeMode::Pilot {
                proposals: pilot_proposals,
                safety_factor,
            },
            (true, Some(_)) => unreachable!("mutually exclusive options were checked above"),
        };
        let envelope_overflow = if grow_envelope {
            EnvelopeOverflow::Grow { safety_factor }
        } else {
            EnvelopeOverflow::Error
        };
        let config = UnweightedConfig {
            events,
            max_proposals,
            max_box_evaluations,
            memory: memory
                .map(parse_memory_budget)
                .transpose()?
                .unwrap_or(laddu_runtime::MemoryBudget::Auto),
            seed,
            diagnostics,
            index: generation_index(index_column, index_dtype.bind(py), index_start)?,
            envelope,
            envelope_overflow,
        };
        let (dataset, report) = py
            .detach(|| {
                self.inner
                    .generate_unweighted_dataset(config, evaluator.as_ref())
            })
            .map_err(generation_error)?;
        Ok((
            PyDataset { inner: dataset },
            PyGenerationReport { inner: report },
        ))
    }
}

#[pymodule(submodule)]
/// Phase-space proposals, event generators, and generation diagnostics.
pub mod generation {
    #[pymodule_export]
    use super::{
        PyGenerationReport as GenerationReport, PyGenerator as Generator,
        PyInitialMomentum as InitialMomentum, PyMassProposal as MassProposal,
        PyProvenEnvelopeReport as ProvenEnvelopeReport, PyScalarSource as ScalarSource,
        PyVertexProposal as VertexProposal,
    };
}

impl_json_methods!(PyMassProposal);
impl_json_methods!(PyScalarSource);
impl_json_methods!(PyInitialMomentum);
impl_json_methods!(PyVertexProposal);
impl_json_methods!(PyGenerationReport);
