use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use laddu_expr::parameters::ParamLayout;
use laddu_kernel::ir::{KernelInstruction, ScalarKernelIr};
use maryada::{
    DComplexIntervalMatrix, DComplexIntervalVector, EnclosureOps, Interval, IntervalOps,
};

use super::{ComplexBounds, multiply};

// Bound retained storage, including the matrix endpoints used for cache keys.
const CACHE_ROWS: usize = 256;
const CACHE_DIMENSION: usize = 16;

type RowKey = (usize, Vec<[u64; 4]>);
type VerifiedRow = Arc<DComplexIntervalVector<Interval>>;
type RowCache = HashMap<RowKey, Option<VerifiedRow>>;

#[derive(Clone, Debug)]
pub(super) struct SolveRows {
    selected: Vec<Option<usize>>,
    cache: Arc<Mutex<RowCache>>,
}

#[derive(Clone, Copy)]
enum Uses {
    Unused,
    Component(usize),
    General,
}

impl SolveRows {
    pub(super) fn new(kernel: &ScalarKernelIr, params: &ParamLayout) -> Self {
        let mut uses = vec![Uses::Unused; kernel.values().len()];
        let mut depends_on_free = vec![false; kernel.values().len()];
        for (index, value) in kernel.values().iter().enumerate() {
            let mut free = matches!(value.instruction, KernelInstruction::Parameter(id)
                if params.spec(id).is_ok_and(|param| param.is_free()));
            value.instruction.for_each_operand(|operand| {
                let operand = operand.index();
                free |= depends_on_free[operand];
                uses[operand] = match (&value.instruction, uses[operand]) {
                    (KernelInstruction::Component { index, .. }, Uses::Unused) => {
                        Uses::Component(*index)
                    }
                    (KernelInstruction::Component { index, .. }, Uses::Component(row))
                        if *index == row =>
                    {
                        Uses::Component(row)
                    }
                    _ => Uses::General,
                };
            });
            depends_on_free[index] = free;
        }
        let selected = kernel
            .values()
            .iter()
            .zip(uses)
            .map(|(value, uses)| match (&value.instruction, uses) {
                (KernelInstruction::Solve { matrix, rhs }, Uses::Component(row))
                    if !depends_on_free[matrix.index()] && depends_on_free[rhs.index()] =>
                {
                    Some(row)
                }
                _ => None,
            })
            .collect();
        Self {
            selected,
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub(super) fn evaluate(
        &self,
        instruction: usize,
        matrix: &DComplexIntervalMatrix<Interval>,
        rhs: &DComplexIntervalVector<Interval>,
    ) -> Option<DComplexIntervalVector<Interval>> {
        let row = self.selected.get(instruction).copied().flatten()?;
        if matrix.nrows() > CACHE_DIMENSION {
            return None;
        }
        let inverse_row = self.verified_row(matrix, row)?;
        let result = inverse_row
            .iter()
            .zip(rhs.iter())
            .fold(ComplexBounds::ZERO, |sum, (&entry, &rhs)| {
                sum + multiply(entry, rhs)
            });
        if result.is_empty() {
            return None;
        }
        // Planning established that every consumer selects this component.
        let mut solution = DComplexIntervalVector::zeros(matrix.nrows());
        solution[row] = result;
        Some(solution)
    }

    fn verified_row(
        &self,
        matrix: &DComplexIntervalMatrix<Interval>,
        row: usize,
    ) -> Option<VerifiedRow> {
        // Verify and key the actual enclosure. A different dataset or event box
        // may reuse this row only when its entire matrix enclosure matches.
        let key = (
            row,
            matrix
                .iter()
                .map(|entry| {
                    [
                        entry.re.inf(),
                        entry.re.sup(),
                        entry.im.inf(),
                        entry.im.sup(),
                    ]
                    .map(f64::to_bits)
                })
                .collect(),
        );
        {
            let cache = self.cache.lock().unwrap_or_else(|err| err.into_inner());
            if let Some(row) = cache.get(&key) {
                return row.clone();
            }
        }
        let mut basis = DComplexIntervalVector::zeros(matrix.nrows());
        basis[row] = ComplexBounds::ONE;
        // A row of A^-1 is the transpose of the solution to A^T r = e_i.
        let verified = matrix.transpose().try_solve(&basis).ok().map(Arc::new);
        let mut cache = self.cache.lock().unwrap_or_else(|err| err.into_inner());
        if cache.len() < CACHE_ROWS {
            cache.insert(key, verified.clone());
        }
        verified
    }
}

#[cfg(test)]
mod tests {
    use laddu_compile::CompiledModel;
    use laddu_expr::{Expr, complex, event_scalar, matrix, parameter, solve, vector};

    use super::super::{IntervalError, IntervalModel};
    use super::*;

    #[test]
    fn verifies_and_reuses_the_correct_row_of_a_complex_inverse() {
        let x = event_scalar("x");
        let g = Expr::from(parameter!("g"));
        let a = matrix([[complex(&x, 1.0), 2.0.into()], [0.0.into(), 3.0.into()]]);
        let solve = solve(a, vector([g, 3.0.into()]));
        let selected = solve.component(0);
        let evaluator =
            IntervalModel::prepare(&CompiledModel::from_expr(&selected).unwrap()).unwrap();
        assert_eq!(
            evaluator
                .solve_rows
                .selected
                .iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
            [0]
        );
        for (g, x, re, im) in [
            (4.0, 1.0, 1.0, -1.0),
            (6.0, 1.0, 2.0, -2.0),
            (4.0, 2.0, 0.8, -0.4),
        ] {
            let value = evaluator
                .bounds(&[Interval::from(g)], &[Interval::from(x)])
                .unwrap();
            assert!(value.re.contains(re) && value.im.contains(im), "{value:?}");
        }
        let cache = evaluator.solve_rows.cache.lock().unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.values().all(Option::is_some));

        let two_rows = solve.component(0) + solve.component(1);
        let evaluator =
            IntervalModel::prepare(&CompiledModel::from_expr(&two_rows).unwrap()).unwrap();
        assert!(evaluator.solve_rows.selected.iter().all(Option::is_none));
    }

    #[test]
    fn uncertified_inverse_row_preserves_the_solve_error() {
        let a = matrix([[event_scalar("x")]]);
        let rhs = vector([parameter!("g")]);
        let expression = solve(a, rhs).component(0);
        let evaluator =
            IntervalModel::prepare(&CompiledModel::from_expr(&expression).unwrap()).unwrap();
        let result = evaluator.bounds(&[Interval::ONE], &[Interval::new(-1.0, 1.0)]);
        assert!(matches!(
            result,
            Err(IntervalError::Unresolved {
                operation: "Solve",
                ..
            })
        ));
        let cache = evaluator.solve_rows.cache.lock().unwrap();
        assert_eq!(cache.len(), 1);
        assert!(cache.values().all(Option::is_none));
    }
}
