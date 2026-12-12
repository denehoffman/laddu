use laddu_compile::{BoundedKernel, CompiledModel, ExecutablePlan};
use laddu_data::{
    LadduDataError, RealVec4,
    data::{Dataset, EventBatch},
};
use laddu_expr::{
    BinaryOp, ExprGraph, ExprNode, P4Component, UnaryOp,
    parameters::{ParamLayout, ParamState},
};
use laddu_kernel::ir::{KernelInstruction, KernelValueClass, KernelValueId, ScalarKernelIr};
use maryada::{DComplexIntervalMatrix, DComplexIntervalVector};
use thiserror::Error;

mod common_factors;
mod matrix_checks;
mod prepared;
use matrix_checks::MatrixVerification;
pub use matrix_checks::{MatrixVerificationError, MatrixVerificationOutcome};
mod solve_rows;
mod trig_bounds;
use common_factors::CommonFactors;
pub use prepared::{IntervalRowBounds, PreparedIntervalDataset};
use solve_rows::SolveRows;
use trig_bounds::{PhaseCells, TrigBounds};

pub use laddu_compile::CacheInput as EventInput;
pub use maryada::{ComplexBox, EnclosureOps, Interval, IntervalOps};

/// A rectangular enclosure of a scalar model value.
pub type ComplexBounds = ComplexBox<Interval>;

/// Errors from preparing or evaluating an interval model.
#[derive(Debug, Error)]
pub enum IntervalError {
    /// The source expression could not be lowered to a scalar kernel.
    #[error(transparent)]
    Compile(#[from] laddu_compile::CompileError),
    /// A parameter box, event box, or dataset schema is incompatible with the model.
    #[error("invalid interval input: {0}")]
    Input(String),
    /// The dataset could not be read.
    #[error(transparent)]
    Data(#[from] LadduDataError),
    /// Verification of a requested matrix property failed.
    #[error(transparent)]
    MatrixVerification(#[from] MatrixVerificationError),
    /// The requested enclosure could not be verified on the supplied box.
    #[error("could not enclose {operation} at instruction {instruction}{}: {reason}",
        row.map(|row| format!(" (row {row})")).unwrap_or_default())]
    Unresolved {
        /// Kernel operation that could not be enclosed.
        operation: &'static str,
        /// Index in the lowered kernel.
        instruction: usize,
        /// Zero-based row in the supplied batch or dataset, when applicable.
        row: Option<usize>,
        /// Reason certification failed.
        reason: String,
    },
}

/// A reusable CPU evaluator for the mathematical source expression of a model.
///
/// Bounds are outward-rounded. The bounded CAS theory preserves the domain of
/// the source expression, including possible poles. Dependency between
/// repeated inputs can widen the result.
#[derive(Clone, Debug)]
pub struct IntervalModel {
    kernel: ScalarKernelIr,
    params: ParamLayout,
    event_inputs: Vec<EventInput>,
    solve_rows: SolveRows,
    trig_bounds: Option<TrigBounds>,
    common_factors: Option<CommonFactors>,
    matrix_checks: Option<MatrixVerification>,
}

impl IntervalModel {
    /// Lowers the source expression of a compiled scalar model.
    ///
    /// # Errors
    /// Returns an error for an invalid kernel, a non-scalar root, or nonfinite constants.
    pub fn prepare(model: &CompiledModel) -> Result<Self, IntervalError> {
        Self::prepare_for_source(model, model.source_graph())
    }

    /// Prepare a proof-specific source graph whose synthetic event inputs must
    /// enclose the values of the expressions they replace.
    #[doc(hidden)]
    pub fn prepare_for_source(
        model: &CompiledModel,
        source: &ExprGraph,
    ) -> Result<Self, IntervalError> {
        for id in source.reachable_post_order([source.root()]) {
            let finite = match &source.nodes()[id.index()] {
                ExprNode::RealConst(value) => value.is_finite(),
                ExprNode::ComplexConst(value) => value.re.is_finite() && value.im.is_finite(),
                _ => true,
            };
            if !finite {
                return Err(IntervalError::Input(format!(
                    "nonfinite constant at source node {}",
                    id.index()
                )));
            }
        }
        for spec in model.params().specs() {
            if let ParamState::Fixed(value) = *spec.state()
                && !value.is_finite()
            {
                return Err(IntervalError::Input(format!(
                    "nonfinite fixed parameter `{}`",
                    spec.name()
                )));
            }
        }
        let BoundedKernel {
            kernel,
            inputs: event_inputs,
            matrices,
            contractions,
        } = ExecutablePlan::bounded_kernel_with_checks(model, source)?;
        let matrix_checks = MatrixVerification::new(matrices, contractions, kernel.values().len());
        let solve_rows = SolveRows::new(&kernel, model.params());
        let trig_bounds = model
            .optimization_diagnostics()
            .is_some()
            .then(|| TrigBounds::new(&kernel));
        let common_factors = trig_bounds.as_ref().map(|_| CommonFactors::new(&kernel));
        Ok(Self {
            common_factors,
            matrix_checks,
            kernel,
            params: model.params().clone(),
            event_inputs,
            solve_rows,
            trig_bounds,
        })
    }

    /// Returns the parameter layout that defines the order of the free intervals.
    pub fn params(&self) -> &ParamLayout {
        &self.params
    }

    /// Returns the typed event inputs in the order expected by [`Self::bounds`].
    pub fn required_event_inputs(&self) -> &[EventInput] {
        &self.event_inputs
    }

    /// Returns the default intervals in free-parameter order.
    ///
    /// Missing endpoints are unbounded. Periodic parameters default to the
    /// closed hull of their canonical range.
    ///
    /// # Errors
    /// Returns an error if the declared support contains no real values.
    pub fn parameter_domain(&self) -> Result<Vec<Interval>, IntervalError> {
        self.params
            .free_parameters()
            .map(|spec| {
                let bounds = spec.bounds_spec();
                Interval::try_new(
                    bounds.min.unwrap_or(f64::NEG_INFINITY),
                    bounds.max.unwrap_or(f64::INFINITY),
                )
                .map_err(|err| IntervalError::Input(format!("parameter `{}`: {err}", spec.name())))
            })
            .collect()
    }

    /// Encloses the model over a box of free parameters and one box of event inputs.
    ///
    /// Pass an empty event slice for a parameter-only model. Singleton intervals
    /// select exact binary64 inputs. Supplied free-parameter intervals replace
    /// declared defaults and may be unbounded. Event intervals must be finite.
    ///
    /// # Errors
    /// Returns an error for incompatible inputs or when the enclosure cannot be verified.
    pub fn bounds(
        &self,
        parameter_box: &[Interval],
        event_box: &[Interval],
    ) -> Result<ComplexBounds, IntervalError> {
        let parameters = self.parameter_values(parameter_box)?;
        if event_box.len() != self.event_inputs.len() {
            return Err(IntervalError::Input(format!(
                "expected {} event bounds, got {}",
                self.event_inputs.len(),
                event_box.len()
            )));
        }
        for (input, &interval) in self.event_inputs.iter().zip(event_box) {
            if !finite_interval(interval) {
                return Err(IntervalError::Input(format!(
                    "event input {input:?} needs finite, ordered bounds"
                )));
            }
        }
        self.evaluate(
            &parameters,
            event_box,
            &mut self.workspace(),
            None,
            Some(&self.solve_rows),
        )
    }

    /// Encloses the model for each row of a fixed event batch, in row order.
    ///
    /// # Errors
    /// Returns an error for incompatible inputs or when a row cannot be enclosed.
    pub fn bounds_batch(
        &self,
        parameter_box: &[Interval],
        batch: &EventBatch,
    ) -> Result<Vec<ComplexBounds>, IntervalError> {
        let parameters = self.parameter_values(parameter_box)?;
        let mut output = Vec::with_capacity(batch.len());
        self.extend_batch(&parameters, batch, &mut output)?;
        Ok(output)
    }

    /// Encloses each row of a local dataset, in dataset order.
    ///
    /// # Errors
    /// Returns an error for distributed datasets, incompatible inputs, read failures,
    /// or when a row cannot be enclosed.
    pub fn bounds_dataset(
        &self,
        parameter_box: &[Interval],
        dataset: &Dataset,
    ) -> Result<Vec<ComplexBounds>, IntervalError> {
        if dataset.read_plan().is_distributed() {
            return Err(IntervalError::Input(
                "interval evaluation requires a local dataset".into(),
            ));
        }
        let parameters = self.parameter_values(parameter_box)?;
        self.validate_event_schema(dataset)?;
        let mut output = Vec::new();
        for batch in dataset.batches()? {
            self.extend_batch(&parameters, &batch?, &mut output)?;
        }
        Ok(output)
    }

    fn validate_event_schema(&self, dataset: &Dataset) -> Result<(), IntervalError> {
        let schema = dataset.schema()?;
        for input in &self.event_inputs {
            let exists = match input {
                EventInput::Scalar(name) => schema.scalar_index(name).is_some(),
                EventInput::P4(name, _) => schema.p4_index(name).is_some(),
            };
            if !exists {
                return Err(missing_input(input));
            }
        }
        Ok(())
    }

    fn parameter_values(&self, free: &[Interval]) -> Result<Vec<Interval>, IntervalError> {
        if free.len() != self.params.n_free() {
            return Err(IntervalError::Input(format!(
                "expected {} free parameter bounds, got {}",
                self.params.n_free(),
                free.len()
            )));
        }
        let mut values = self
            .params
            .specs()
            .iter()
            .map(|spec| match *spec.state() {
                ParamState::Fixed(point) => Interval::from(point),
                ParamState::Free => Interval::EMPTY,
            })
            .collect::<Vec<_>>();
        for ((&id, spec), &interval) in self
            .params
            .free_params()
            .iter()
            .zip(self.params.free_parameters())
            .zip(free)
        {
            if interval.is_empty() {
                return Err(IntervalError::Input(format!(
                    "parameter `{}` needs a nonempty interval",
                    spec.name()
                )));
            }
            values[id.index()] = interval;
        }
        Ok(values)
    }

    fn workspace(&self) -> Workspace {
        Workspace {
            values: vec![None; self.kernel.values().len()],
            spectra: self
                .matrix_checks
                .as_ref()
                .map_or_else(Vec::new, MatrixVerification::workspace),
            phases: self
                .trig_bounds
                .as_ref()
                .map_or_else(Vec::new, TrigBounds::workspace),
        }
    }

    fn extend_batch(
        &self,
        parameters: &[Interval],
        batch: &EventBatch,
        output: &mut Vec<ComplexBounds>,
    ) -> Result<(), IntervalError> {
        let columns = self.event_columns(batch)?;
        let mut workspace = self.workspace();
        let mut events = vec![Interval::ZERO; columns.len()];
        let offset = output.len();
        for row in 0..batch.len() {
            self.read_event(&columns, row, offset + row, &mut events)?;
            output.push(self.evaluate(
                parameters,
                &events,
                &mut workspace,
                Some(offset + row),
                Some(&self.solve_rows),
            )?);
        }
        Ok(())
    }

    fn event_columns<'a>(
        &self,
        batch: &'a EventBatch,
    ) -> Result<Vec<EventColumn<'a>>, IntervalError> {
        self.event_inputs
            .iter()
            .map(|input| {
                match input {
                    EventInput::Scalar(name) => {
                        batch.scalar_column_named(name).map(EventColumn::Scalar)
                    }
                    EventInput::P4(name, component) => batch
                        .vec4_column_named(name)
                        .map(|column| EventColumn::P4(column, *component)),
                }
                .ok_or_else(|| missing_input(input))
            })
            .collect()
    }

    fn read_event(
        &self,
        columns: &[EventColumn<'_>],
        row: usize,
        index: usize,
        events: &mut [Interval],
    ) -> Result<(), IntervalError> {
        for ((column, slot), input) in columns.iter().zip(events).zip(&self.event_inputs) {
            let point = column.get(row);
            if !point.is_finite() {
                return Err(IntervalError::Input(format!(
                    "nonfinite event input {input:?} at row {index}"
                )));
            }
            *slot = Interval::from(point);
        }
        Ok(())
    }

    fn refine_factors(&self, index: usize, value: Value, values: &[Option<Value>]) -> Value {
        match &self.common_factors {
            Some(factors) => factors.refine(index, value, values),
            None => value,
        }
    }

    fn evaluate(
        &self,
        parameters: &[Interval],
        events: &[Interval],
        workspace: &mut Workspace,
        row: Option<usize>,
        solve_rows: Option<&SolveRows>,
    ) -> Result<ComplexBounds, IntervalError> {
        workspace.spectra.fill(None);
        let values = &mut workspace.values;
        for (index, node) in self.kernel.values().iter().enumerate() {
            if node.class == KernelValueClass::Invariant && values[index].is_some() {
                if let Some(checks) = &self.matrix_checks {
                    checks.advance(index, values, &mut workspace.spectra, row)?;
                }
                continue;
            }
            let value = Value::evaluate(
                &node.instruction,
                parameters,
                events,
                values,
                solve_rows,
                index,
            )
            .map_err(|(operation, reason)| IntervalError::Unresolved {
                operation,
                instruction: index,
                row,
                reason,
            })?;
            let value = match &self.trig_bounds {
                Some(bounds) => bounds.refine(
                    index,
                    &node.instruction,
                    value,
                    values,
                    &mut workspace.phases,
                ),
                None => value,
            };
            values[index] = Some(self.refine_factors(index, value, values));
            if let Some(checks) = &self.matrix_checks {
                checks.advance(index, values, &mut workspace.spectra, row)?;
            }
        }
        Ok(Value::at(values, self.kernel.root()).scalar())
    }
}

struct Workspace {
    values: Vec<Option<Value>>,
    phases: Vec<PhaseCells>,
    spectra: Vec<Option<Interval>>,
}

fn missing_input(input: &EventInput) -> IntervalError {
    IntervalError::Input(format!("missing event input {input:?}"))
}

fn finite_interval(interval: Interval) -> bool {
    !interval.is_empty() && interval.inf().is_finite() && interval.sup().is_finite()
}

enum EventColumn<'a> {
    Scalar(&'a [f64]),
    P4(&'a [RealVec4], P4Component),
}

impl EventColumn<'_> {
    fn get(&self, row: usize) -> f64 {
        match self {
            Self::Scalar(column) => column[row],
            Self::P4(column, component) => {
                let p4 = column[row];
                match component {
                    P4Component::E => p4.e,
                    P4Component::Px => p4.px,
                    P4Component::Py => p4.py,
                    P4Component::Pz => p4.pz,
                }
            }
        }
    }
}

#[derive(Clone)]
enum Value {
    Scalar(ComplexBounds),
    ScalarWithMagnitude(ComplexBounds, Interval),
    Vector(DComplexIntervalVector<Interval>),
    Matrix(DComplexIntervalMatrix<Interval>),
}

impl Value {
    fn at(values: &[Option<Self>], id: KernelValueId) -> &Self {
        values[id.index()]
            .as_ref()
            .expect("operands precede their use in the kernel")
    }

    fn scalar(&self) -> ComplexBounds {
        match self {
            Self::Scalar(value) | Self::ScalarWithMagnitude(value, _) => *value,
            _ => unreachable!("validated scalar operand"),
        }
    }

    fn magnitude(&self) -> Option<Interval> {
        match self {
            Self::ScalarWithMagnitude(_, magnitude) => Some(*magnitude),
            _ => None,
        }
    }

    fn vector(&self) -> &DComplexIntervalVector<Interval> {
        match self {
            Self::Vector(value) => value,
            _ => unreachable!("validated vector operand"),
        }
    }

    fn matrix(&self) -> &DComplexIntervalMatrix<Interval> {
        match self {
            Self::Matrix(value) => value,
            _ => unreachable!("validated matrix operand"),
        }
    }

    fn evaluate(
        instruction: &KernelInstruction,
        parameters: &[Interval],
        events: &[Interval],
        values: &[Option<Self>],
        solve_rows: Option<&SolveRows>,
        index: usize,
    ) -> Result<Self, (&'static str, String)> {
        let value = |id| Self::at(values, id);
        let scalar = |id| value(id).scalar();
        let result = match instruction {
            KernelInstruction::Cached(slot) => Self::Scalar(real(events[*slot])),
            KernelInstruction::RealConstant(point) => Self::Scalar(real(Interval::from(*point))),
            KernelInstruction::ComplexConstant(point) => Self::Scalar(ComplexBounds::new(
                Interval::from(point.re),
                Interval::from(point.im),
            )),
            KernelInstruction::Parameter(id) => Self::Scalar(real(parameters[id.index()])),
            KernelInstruction::Unary { op, input } => Self::Scalar(unary(*op, scalar(*input))?),
            KernelInstruction::Binary { op, lhs, rhs } => {
                Self::Scalar(binary(*op, scalar(*lhs), scalar(*rhs))?)
            }
            KernelInstruction::Add(inputs) => Self::Scalar(
                inputs
                    .iter()
                    .map(|&id| scalar(id))
                    .fold(ComplexBounds::ZERO, |sum, x| sum + x),
            ),
            KernelInstruction::Mul(inputs) => Self::Scalar(
                inputs
                    .iter()
                    .map(|&id| scalar(id))
                    .fold(ComplexBounds::ONE, multiply),
            ),
            KernelInstruction::Complex { re, im } => {
                Self::Scalar(ComplexBounds::new(scalar(*re).re, scalar(*im).re))
            }
            KernelInstruction::Vector(inputs) => {
                Self::Vector(DComplexIntervalVector::from_iterator(
                    inputs.len(),
                    inputs.iter().map(|&id| scalar(id)),
                ))
            }
            KernelInstruction::Matrix {
                rows,
                cols,
                elements,
            } => Self::Matrix(DComplexIntervalMatrix::from_row_iterator(
                *rows,
                *cols,
                elements.iter().map(|&id| scalar(id)),
            )),
            KernelInstruction::Component { input, index } => {
                Self::Scalar(value(*input).vector()[*index])
            }
            KernelInstruction::MatrixElement { input, row, col } => {
                Self::Scalar(value(*input).matrix()[(*row, *col)])
            }
            KernelInstruction::MatMul { lhs, rhs } => {
                Self::Matrix(value(*lhs).matrix() * value(*rhs).matrix())
            }
            KernelInstruction::MatVec { matrix, vector } => {
                Self::Vector(value(*matrix).matrix() * value(*vector).vector())
            }
            KernelInstruction::Dot { lhs, rhs } => Self::Scalar(
                value(*lhs)
                    .vector()
                    .iter()
                    .zip(value(*rhs).vector().iter())
                    .fold(ComplexBounds::ZERO, |sum, (&lhs, &rhs)| {
                        sum + multiply(lhs, rhs)
                    }),
            ),
            KernelInstruction::Solve { matrix, rhs } => {
                let matrix = value(*matrix).matrix();
                let rhs = value(*rhs).vector();
                let vector = match solve_rows.and_then(|rows| rows.evaluate(index, matrix, rhs)) {
                    Some(vector) => vector,
                    None => matrix
                        .try_solve(rhs)
                        .map_err(|error| ("Solve", error.to_string()))?,
                };
                Self::Vector(vector)
            }
            KernelInstruction::SolveRow { .. }
            | KernelInstruction::SolveRowAdjointElement { .. } => {
                unreachable!("source lowering only emits general solves")
            }
        };
        let empty = match &result {
            Self::Scalar(value) | Self::ScalarWithMagnitude(value, _) => value.is_empty(),
            Self::Vector(values) => values.iter().any(|value| value.is_empty()),
            Self::Matrix(values) => values.iter().any(|value| value.is_empty()),
        };
        if empty {
            return Err((
                instruction.diagnostic_name(),
                "interval arithmetic returned an empty enclosure".into(),
            ));
        }
        Ok(result)
    }
}

fn real(value: Interval) -> ComplexBounds {
    ComplexBounds::new(value, Interval::ZERO)
}

fn intersection(a: ComplexBounds, b: ComplexBounds) -> ComplexBounds {
    ComplexBounds::new(a.re.intersection(b.re), a.im.intersection(b.im))
}

fn limit_by_magnitude(value: ComplexBounds, radius: Interval) -> ComplexBounds {
    let coordinate = Interval::new(-radius.sup(), radius.sup());
    intersection(value, ComplexBounds::new(coordinate, coordinate))
}

fn includes_zero(value: ComplexBounds) -> bool {
    value.re.contains(0.0) && value.im.contains(0.0)
}

fn multiply(lhs: ComplexBounds, rhs: ComplexBounds) -> ComplexBounds {
    if lhs.im.equal(Interval::ZERO) && rhs.im.equal(Interval::ZERO) {
        real(lhs.re * rhs.re)
    } else {
        lhs * rhs
    }
}

fn unary(op: UnaryOp, value: ComplexBounds) -> Result<ComplexBounds, (&'static str, String)> {
    let on_real_axis = value.im.equal(Interval::ZERO);
    Ok(match op {
        UnaryOp::Neg => -value,
        UnaryOp::Real => real(value.re),
        UnaryOp::Imag => real(value.im),
        UnaryOp::Conj => value.conj(),
        UnaryOp::NormSqr => real(value.norm_sqr()),
        UnaryOp::Sqrt if value.re.inf() < 0.0 => {
            return Err(("Sqrt", "the argument may be negative".into()));
        }
        UnaryOp::Sqrt => real(value.re.sqrt()),
        UnaryOp::ComplexSqrt if on_real_axis => {
            let (lo, hi) = value.re.bounds();
            ComplexBounds::new(
                Interval::new(lo.max(0.0), hi.max(0.0)).sqrt(),
                Interval::new((-hi).max(0.0), (-lo).max(0.0)).sqrt(),
            )
        }
        UnaryOp::ComplexSqrt => {
            // The argument encloses the angles of the nonzero members. At
            // zero the radius vanishes, so the same box also includes sqrt(0).
            let half_arg = value.arg() * 0.5;
            ComplexBounds::from_polar(value.abs().sqrt(), half_arg)
        }
        UnaryOp::Log if value.re.inf() <= 0.0 => {
            return Err(("Log", "the argument may be nonpositive".into()));
        }
        UnaryOp::Log => real(value.re.log()),
        UnaryOp::ComplexLog if includes_zero(value) => {
            return Err(("Clog", "the argument may be zero".into()));
        }
        UnaryOp::ComplexLog if on_real_axis && value.re.inf() > 0.0 => real(value.re.log()),
        UnaryOp::ComplexLog => value.log(),
        UnaryOp::Exp if on_real_axis => real(value.re.exp()),
        UnaryOp::Exp => value.exp(),
        UnaryOp::Sin if on_real_axis => real(value.re.sin()),
        UnaryOp::Sin => value.sin(),
        UnaryOp::Cos if on_real_axis => real(value.re.cos()),
        UnaryOp::Cos => value.cos(),
        UnaryOp::PowI(power) if power < 0 && includes_zero(value) => {
            return Err(("PowI", "the base of a negative power may be zero".into()));
        }
        UnaryOp::PowI(power) if on_real_axis => real(value.re.pown(power)),
        UnaryOp::PowI(power) => value.pown(power),
    })
}

fn binary(
    op: BinaryOp,
    lhs: ComplexBounds,
    rhs: ComplexBounds,
) -> Result<ComplexBounds, (&'static str, String)> {
    Ok(match op {
        BinaryOp::Add => lhs + rhs,
        BinaryOp::Sub => lhs - rhs,
        BinaryOp::Mul => multiply(lhs, rhs),
        BinaryOp::Div if includes_zero(rhs) => {
            return Err(("Div", "the denominator may be zero".into()));
        }
        BinaryOp::Div if rhs.im.equal(Interval::ZERO) => {
            ComplexBounds::new(lhs.re / rhs.re, lhs.im / rhs.re)
        }
        BinaryOp::Div => lhs / rhs,
        BinaryOp::Atan2 if lhs.re.contains(0.0) && rhs.re.inf() <= 0.0 => {
            // Real intervals lose the sign of zero. With y = ±0 and a
            // negative x (including -0), the point evaluator can return ±π.
            let pi = std::f64::consts::PI.next_up();
            real(Interval::new(-pi, pi))
        }
        BinaryOp::Atan2 => real(lhs.re.atan2(rhs.re)),
    })
}
