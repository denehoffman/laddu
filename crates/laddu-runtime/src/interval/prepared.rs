use std::sync::Arc;

use laddu_autodiff::{interval_gradient_ir, interval_hessian_ir};
use laddu_kernel::ir::{GradientKernelIr, KernelValue, OutputComponent};
use rayon::prelude::*;

use super::*;

/// Interval model output and optional real gradient for one fixed event.
pub struct IntervalRowBounds {
    /// The model value enclosure.
    pub value: ComplexBounds,
    /// Free-parameter partial derivatives, when verified over the supplied box.
    pub real_gradient: Option<Vec<Interval>>,
    /// Upper triangle of the real Hessian in row-major free-parameter order.
    pub real_hessian: Option<Vec<Interval>>,
    /// The fixed input row weight.
    pub weight: f64,
}

struct PreparedRow {
    events: Vec<Interval>,
    weight: f64,
    cached: Vec<Option<Value>>,
}

/// A local dataset's fixed inputs and optional interval event cache.
///
/// Preparation materializes inputs in row order. Repeated parameter boxes
/// reuse those inputs and any verified event-only intermediates.
pub struct PreparedIntervalDataset {
    model: Arc<IntervalModel>,
    gradient: Option<GradientKernelIr>,
    hessian: Option<GradientKernelIr>,
    primal_steps: Vec<usize>,
    gradient_steps: Vec<usize>,
    hessian_steps: Vec<usize>,
    branch_checks: Vec<BranchCheck>,
    rows: Vec<PreparedRow>,
}

impl PreparedIntervalDataset {
    /// Resolve a local dataset for repeated model bounds.
    ///
    /// # Errors
    /// Returns an error for incompatible inputs or dataset read failures.
    pub fn prepare(model: Arc<IntervalModel>, dataset: &Dataset) -> Result<Self, IntervalError> {
        if dataset.read_plan().is_distributed() {
            return Err(IntervalError::Input(
                "interval evaluation requires a local dataset".into(),
            ));
        }
        model.validate_event_schema(dataset)?;
        let gradient = interval_gradient_ir(
            &model.kernel,
            model.params.free_params(),
            OutputComponent::Real,
        )
        .ok();
        let hessian = gradient
            .as_ref()
            .and_then(|kernel| interval_hessian_ir(kernel, model.params.free_params()).ok());
        let primal_steps = (0..model.kernel.values().len()).collect();
        let gradient_steps = gradient.as_ref().map_or_else(Vec::new, |kernel| {
            derivative_steps(kernel, model.kernel.values().len())
        });
        let hessian_steps = hessian.as_ref().map_or_else(Vec::new, |kernel| {
            // A shared Hessian instruction may use an earlier result that the
            // gradient outputs did not need. Run missing prefix steps here.
            let mut steps = derivative_steps(kernel, model.kernel.values().len());
            steps.retain(|step| gradient_steps.binary_search(step).is_err());
            steps
        });
        let branch_checks = if gradient.is_some() {
            BranchCheck::prepare(&model)
        } else {
            Vec::new()
        };
        let program = hessian
            .as_ref()
            .or(gradient.as_ref())
            .map_or(model.kernel.values(), GradientKernelIr::values);
        let dependence = parameter_dependence(&model, program);
        let parameters = model.parameter_values(&vec![Interval::ZERO; model.params.n_free()])?;
        let mut rows = Vec::new();
        for batch in dataset.batches()? {
            let batch = batch?;
            let columns = model.event_columns(&batch)?;
            for i in 0..batch.len() {
                let mut events = vec![Interval::ZERO; columns.len()];
                model.read_event(&columns, i, rows.len(), &mut events)?;
                let mut cached: Vec<Option<Value>> = Vec::with_capacity(dependence.len());
                for (index, &dependent) in dependence.iter().enumerate() {
                    let node = &program[index];
                    // A failed static derivative instruction can only disable the derivative.
                    // Defer its evaluation and error handling to the selected program below.
                    let mut ready = !dependent;
                    node.instruction
                        .for_each_operand(|id| ready &= cached[id.index()].is_some());
                    let value = if ready {
                        Value::evaluate(
                            &node.instruction,
                            &parameters,
                            &events,
                            &cached,
                            None,
                            index,
                        )
                        .ok()
                        .map(|value| model.refine_factors(index, value, &cached))
                    } else {
                        None
                    };
                    cached.push(value);
                }
                for (node, value) in program.iter().zip(&mut cached) {
                    if node.class == KernelValueClass::Invariant {
                        *value = None;
                    }
                }
                rows.push(PreparedRow {
                    events,
                    weight: batch.weights_at(i),
                    cached,
                });
            }
        }
        Ok(Self {
            model,
            gradient,
            hessian,
            primal_steps,
            gradient_steps,
            hessian_steps,
            branch_checks,
            rows,
        })
    }

    /// Evaluate the prepared rows in their original order.
    ///
    /// # Errors
    /// Returns an error for an invalid parameter box or an unresolved primal value.
    pub fn bounds(
        &self,
        domain: &[Interval],
        gradient: bool,
    ) -> Result<Vec<IntervalRowBounds>, IntervalError> {
        self.evaluate(domain, gradient, false)
    }

    /// Evaluate the prepared rows and request certified second derivatives.
    ///
    /// # Errors
    /// Returns an error for an invalid parameter box or an unresolved primal value.
    pub fn bounds_with_hessian(
        &self,
        domain: &[Interval],
    ) -> Result<Vec<IntervalRowBounds>, IntervalError> {
        self.evaluate(domain, true, true)
    }

    fn evaluate(
        &self,
        domain: &[Interval],
        gradient: bool,
        hessian: bool,
    ) -> Result<Vec<IntervalRowBounds>, IntervalError> {
        const CHUNK_SIZE: usize = 64;
        let parameters = self.model.parameter_values(domain)?;
        if self.rows.len() > CHUNK_SIZE {
            let chunks = self
                .rows
                .par_chunks(CHUNK_SIZE)
                .enumerate()
                .map(|(chunk, rows)| {
                    self.evaluate_rows(&parameters, gradient, hessian, chunk * CHUNK_SIZE, rows)
                })
                .collect::<Vec<_>>();
            Ok(chunks
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect())
        } else {
            self.evaluate_rows(&parameters, gradient, hessian, 0, &self.rows)
        }
    }

    fn evaluate_rows(
        &self,
        parameters: &[Interval],
        want_gradient: bool,
        want_hessian: bool,
        offset: usize,
        rows: &[PreparedRow],
    ) -> Result<Vec<IntervalRowBounds>, IntervalError> {
        let primal = self.model.kernel.values();
        let gradient = self.gradient.as_ref().filter(|_| want_gradient);
        let hessian = self.hessian.as_ref().filter(|_| want_hessian);
        // The adjoint can consume more of a primal solve than the scalar root.
        let solve_rows = gradient.is_none().then_some(&self.model.solve_rows);
        let n = hessian
            .or(gradient)
            .map_or(primal.len(), |kernel| kernel.values().len());
        let mut values = vec![None; n];
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                let evaluate = |steps: &[usize],
                                program: &[KernelValue],
                                values: &mut [Option<Value>]| {
                    for &index in steps {
                        let node = &program[index];
                        if node.class == KernelValueClass::Invariant && values[index].is_some() {
                            continue;
                        }
                        values[index] = Some(if let Some(Some(value)) = row.cached.get(index) {
                            value.clone()
                        } else {
                            let value = Value::evaluate(
                                &node.instruction,
                                parameters,
                                &row.events,
                                values,
                                solve_rows,
                                index,
                            )
                            .map_err(|(operation, reason)| IntervalError::Unresolved {
                                operation,
                                instruction: index,
                                row: Some(offset + i),
                                reason,
                            })?;
                            self.model.refine_factors(index, value, values)
                        });
                    }
                    Ok::<_, IntervalError>(())
                };
                if self.model.matrix_checks.is_some() {
                    let mut workspace = self.model.workspace();
                    self.model.evaluate(
                        parameters,
                        &row.events,
                        &mut workspace,
                        Some(offset + i),
                        solve_rows,
                    )?;
                    values[..primal.len()].clone_from_slice(&workspace.values);
                } else {
                    evaluate(&self.primal_steps, primal, &mut values)?;
                }
                let value = Value::at(&values, self.model.kernel.root()).scalar();
                let real_gradient = gradient.and_then(|kernel| {
                    if self
                        .branch_checks
                        .iter()
                        .any(|check| !check.is_smooth(&values))
                    {
                        return None;
                    }
                    evaluate(&self.gradient_steps, kernel.values(), &mut values).ok()?;
                    Some(
                        kernel
                            .outputs()
                            .iter()
                            .map(|&id| Value::at(&values, id).scalar().re)
                            .collect::<Vec<_>>(),
                    )
                });
                let real_hessian =
                    hessian
                        .zip(real_gradient.as_ref())
                        .and_then(|(kernel, gradient)| {
                            evaluate(&self.hessian_steps, kernel.values(), &mut values).ok()?;
                            Some(
                                kernel.outputs()[gradient.len()..]
                                    .iter()
                                    .map(|&id| Value::at(&values, id).scalar().re)
                                    .collect(),
                            )
                        });
                Ok(IntervalRowBounds {
                    value,
                    real_gradient,
                    real_hessian,
                    weight: row.weight,
                })
            })
            .collect()
    }
}

fn derivative_steps(kernel: &GradientKernelIr, first: usize) -> Vec<usize> {
    kernel
        .required_values()
        .into_iter()
        .enumerate()
        .skip(first)
        .filter_map(|(i, live)| live.then_some(i))
        .collect()
}

fn parameter_dependence(model: &IntervalModel, program: &[KernelValue]) -> Vec<bool> {
    let mut depends = Vec::with_capacity(program.len());
    for node in program {
        let mut dynamic = matches!(node.instruction, KernelInstruction::Parameter(id) if model.params.free_params().contains(&id));
        node.instruction
            .for_each_operand(|operand| dynamic |= depends[operand.index()]);
        depends.push(dynamic);
    }
    depends
}

enum BranchCheck {
    NegativeRealAxis(KernelValueId),
    Atan2 { y: KernelValueId, x: KernelValueId },
}

impl BranchCheck {
    fn prepare(model: &IntervalModel) -> Vec<Self> {
        let program = model.kernel.values();
        program
            .iter()
            .zip(parameter_dependence(model, program))
            .filter(|(_, dynamic)| *dynamic)
            .filter_map(|(node, _)| match node.instruction {
                KernelInstruction::Unary {
                    op: UnaryOp::ComplexSqrt | UnaryOp::Sqrt | UnaryOp::ComplexLog | UnaryOp::Log,
                    input,
                } => Some(Self::NegativeRealAxis(input)),
                KernelInstruction::Binary {
                    op: BinaryOp::Atan2,
                    lhs,
                    rhs,
                } => Some(Self::Atan2 { y: lhs, x: rhs }),
                _ => None,
            })
            .collect()
    }

    fn is_smooth(&self, values: &[Option<Value>]) -> bool {
        let excludes_zero = |interval: Interval| interval.inf() > 0.0 || interval.sup() < 0.0;
        match *self {
            Self::NegativeRealAxis(input) => {
                let z = Value::at(values, input).scalar();
                z.re.inf() > 0.0 || excludes_zero(z.im)
            }
            Self::Atan2 { y, x } => {
                Value::at(values, x).scalar().re.inf() > 0.0
                    || excludes_zero(Value::at(values, y).scalar().re)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use laddu_data::{data::EventBatchBuilder, schema::Schema};
    use laddu_expr::{Expr, complex, event_scalar, matrix, parameter, solve, vector};

    use super::*;

    #[test]
    fn cached_parallel_rows_preserve_bounds_and_enclose_derivatives() {
        let x = Expr::from(parameter!("x", initial: 1.0));
        let argument = event_scalar("e") * event_scalar("e") + x;
        let expression = argument.log();
        let model = Arc::new(
            IntervalModel::prepare(&CompiledModel::from_expr(&expression).unwrap()).unwrap(),
        );
        let schema = Arc::new(Schema::new(std::iter::empty::<&str>(), ["e"], true).unwrap());
        let mut events = EventBatchBuilder::new(schema);
        for row in 0..128 {
            events
                .push_weighted([], [f64::from(row) / 128.0], f64::from(row) + 1.0)
                .unwrap();
        }
        let events = events.finish().unwrap();
        let original = model
            .bounds_batch(&[Interval::new(1.0, 2.0)], &events)
            .unwrap();
        let dataset = Dataset::from_batch(events);
        let prepared = PreparedIntervalDataset::prepare(model, &dataset).unwrap();
        let result = prepared.bounds(&[Interval::new(1.0, 2.0)], true).unwrap();
        for (index, (row, expected)) in result.into_iter().zip(original).enumerate() {
            let event = index as f64 / 128.0;
            assert_eq!(row.value, expected);
            assert_eq!(row.weight, index as f64 + 1.0);
            let grad = row.real_gradient.unwrap()[0];
            assert!(grad.inf() <= 1.0 / (event * event + 2.0));
            assert!(grad.sup() >= 1.0 / (event * event + 1.0));
        }
        let negative = [Interval::new(-2.0, -1.5)];
        assert!(matches!(
            prepared.bounds(&negative, true),
            Err(IntervalError::Unresolved {
                operation: "Log",
                ..
            })
        ));
        let complex_model = Arc::new(
            IntervalModel::prepare(&CompiledModel::from_expr(&argument.clog()).unwrap()).unwrap(),
        );
        let prepared_complex = PreparedIntervalDataset::prepare(complex_model, &dataset).unwrap();
        let cut = prepared_complex.bounds(&negative, true).unwrap();
        assert!(cut.iter().all(|row| row.real_gradient.is_none()));
    }

    #[test]
    fn derivative_kernel_uses_full_verified_solves() {
        let x = Expr::from(parameter!("x", initial: 1.0));
        let a = matrix([[2.0, 0.5], [1.0, 3.0]]);
        let expression = solve(a, vector([x.clone(), x * 2.0 + 1.0])).component(0);
        let model = Arc::new(
            IntervalModel::prepare(&CompiledModel::from_expr(&expression).unwrap()).unwrap(),
        );
        let schema = Arc::new(
            Schema::new(
                std::iter::empty::<&str>(),
                std::iter::empty::<&str>(),
                false,
            )
            .unwrap(),
        );
        let mut builder = EventBatchBuilder::new(schema);
        builder.push([], []).unwrap();
        let data = Dataset::from_batch(builder.finish().unwrap());
        let prepared = PreparedIntervalDataset::prepare(model, &data).unwrap();
        let result = prepared.bounds(&[Interval::new(0.5, 1.5)], true).unwrap();
        let gradient = result[0].real_gradient.as_ref().unwrap()[0];
        assert!(gradient.inf() - 1e-14 <= 2.0 / 5.5 && 2.0 / 5.5 <= gradient.sup() + 1e-14);
        assert!(gradient.wid() < 1e-12);
    }

    #[test]
    fn interval_hessian_encloses_mixed_partials_and_diagonals() {
        let a = Expr::from(parameter!("a", initial: 1.5));
        let b = Expr::from(parameter!("b", initial: 0.2));
        let expression = (&a * &b).norm_sqr() + a.norm_sqr() * 0.5 + b.sin();
        let model = Arc::new(
            IntervalModel::prepare(&CompiledModel::from_expr(&expression).unwrap()).unwrap(),
        );
        let schema = Arc::new(
            Schema::new(
                std::iter::empty::<&str>(),
                std::iter::empty::<&str>(),
                false,
            )
            .unwrap(),
        );
        let mut builder = EventBatchBuilder::new(schema);
        builder.push([], []).unwrap();
        let data = Dataset::from_batch(builder.finish().unwrap());
        let prepared = PreparedIntervalDataset::prepare(model, &data).unwrap();
        let wide = prepared
            .bounds_with_hessian(&[Interval::new(1.0, 2.0), Interval::new(-0.5, 0.5)])
            .unwrap();
        for (a, b) in [(1.0, -0.5_f64), (1.3, 0.2), (1.7, -0.1), (2.0, 0.5)] {
            let single = prepared
                .bounds_with_hessian(&[Interval::from(a), Interval::from(b)])
                .unwrap();
            let expected = [1.0 + 2.0 * b * b, 4.0 * a * b, 2.0 * a * a - b.sin()];
            for ((&range, &point), exact) in wide[0]
                .real_hessian
                .as_ref()
                .unwrap()
                .iter()
                .zip(single[0].real_hessian.as_ref().unwrap())
                .zip(expected)
            {
                assert!(range.inf() - 1e-14 <= exact && exact <= range.sup() + 1e-14);
                assert!(point.inf() - 1e-14 <= exact && exact <= point.sup() + 1e-14);
                assert!(point.wid() < 1e-12);
            }
        }
    }

    #[test]
    fn quotient_reuse_verifies_a_derivative_when_the_divisor_square_wraps() {
        let x = Expr::from(parameter!("x", initial: 1.0));
        let expression = (Expr::from(1.0) / complex(x, 1.0)).real();
        let model = Arc::new(
            IntervalModel::prepare(&CompiledModel::from_expr(&expression).unwrap()).unwrap(),
        );
        let schema = Arc::new(
            Schema::new(
                std::iter::empty::<&str>(),
                std::iter::empty::<&str>(),
                false,
            )
            .unwrap(),
        );
        let mut builder = EventBatchBuilder::new(schema);
        builder.push([], []).unwrap();
        let data = Dataset::from_batch(builder.finish().unwrap());
        let domain = [Interval::new(0.0, 2.0)];
        let primal = model.bounds(&domain, &[]).unwrap();
        let rewritten = PreparedIntervalDataset::prepare(model, &data)
            .unwrap()
            .bounds(&domain, true)
            .unwrap();
        assert_eq!(rewritten[0].value, primal);
        let g = rewritten[0].real_gradient.as_ref().unwrap()[0];
        for x in [0.0_f64, 0.25, 0.5, 1.0, 2.0] {
            let analytic = (1.0 - x * x) / (1.0 + x * x).powi(2);
            assert!(g.inf() <= analytic && analytic <= g.sup());
        }
    }
}
