use crate::{Expr, ExprShape, ExprShapeError, expression::matrix_with, vector};

/// A normalized selection along one axis of an expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExprIndex {
    /// Select one zero-based index and remove its axis from the result.
    Index(usize),
    /// Select a possibly empty, strided range and retain its axis in the result.
    Slice {
        /// Zero-based index of the first selected entry. Ignored for empty slices.
        start: usize,
        /// Number of selected entries.
        len: usize,
        /// Signed stride between selected entries. Must be nonzero.
        step: isize,
    },
}

impl ExprIndex {
    /// Select an entire axis of length `len`.
    pub const fn full(len: usize) -> Self {
        Self::Slice {
            start: 0,
            len,
            step: 1,
        }
    }

    fn validate(self, axis_len: usize, operation: &'static str) -> Result<(), ExprShapeError> {
        let valid = match self {
            Self::Index(i) => i < axis_len,
            Self::Slice { start, len, step } => {
                step != 0
                    && (len == 0
                        || (start < axis_len
                            && self.at(len - 1).is_some_and(|last| last < axis_len)))
            }
        };
        if valid {
            Ok(())
        } else {
            Err(ExprShapeError::new(
                operation,
                format!("{self:?} is invalid for axis of length {axis_len}"),
            ))
        }
    }

    fn at(self, offset: usize) -> Option<usize> {
        match self {
            Self::Index(i) => Some(i),
            Self::Slice { start, step, .. } => {
                let delta = offset.checked_mul(step.unsigned_abs())?;
                if step > 0 {
                    start.checked_add(delta)
                } else {
                    start.checked_sub(delta)
                }
            }
        }
    }

    fn position(self, index: usize) -> Option<usize> {
        match self {
            Self::Index(i) => (i == index).then_some(0),
            Self::Slice { start, len, step } => {
                let delta = if step > 0 {
                    index.checked_sub(start)?
                } else {
                    start.checked_sub(index)?
                };
                let stride = step.unsigned_abs();
                let offset = delta / stride;
                (offset < len && delta.is_multiple_of(stride)).then_some(offset)
            }
        }
    }
}

struct Selection {
    rows: ExprIndex,
    cols: ExprIndex,
    input: ExprShape,
    output: ExprShape,
}

impl Selection {
    fn new(
        input: ExprShape,
        axes: &[ExprIndex],
        operation: &'static str,
    ) -> Result<Self, ExprShapeError> {
        let (rows, cols, nrows, ncols) = match (input, axes) {
            (ExprShape::Vector { len }, &[col]) => (ExprIndex::Index(0), col, 1, len),
            (ExprShape::Matrix { rows, cols }, &[row, col]) => (row, col, rows, cols),
            _ => {
                return Err(ExprShapeError::new(
                    operation,
                    format!("cannot apply {} indices to {input}", axes.len()),
                ));
            }
        };
        rows.validate(nrows, operation)?;
        cols.validate(ncols, operation)?;
        let output = match (rows, cols) {
            (ExprIndex::Index(_), ExprIndex::Index(_)) => ExprShape::Scalar,
            (ExprIndex::Index(_), ExprIndex::Slice { len, .. })
            | (ExprIndex::Slice { len, .. }, ExprIndex::Index(_)) => ExprShape::Vector { len },
            (ExprIndex::Slice { len: rows, .. }, ExprIndex::Slice { len: cols, .. }) => {
                ExprShape::Matrix { rows, cols }
            }
        };
        Ok(Self {
            rows,
            cols,
            input,
            output,
        })
    }

    fn vector_coords(&self, i: usize) -> (usize, usize) {
        if matches!(self.rows, ExprIndex::Index(_)) {
            (0, i)
        } else {
            (i, 0)
        }
    }

    fn entry(&self, expr: &Expr, i: usize, j: usize) -> Expr {
        let row = self.rows.at(i).expect("validated row selection");
        let col = self.cols.at(j).expect("validated column selection");
        match self.input {
            ExprShape::Vector { .. } => expr.component(col),
            _ => expr.matrix_element(row, col),
        }
    }
}

impl Expr {
    /// Select entries of a vector or matrix using one normalized index per axis.
    ///
    /// # Errors
    /// Returns an error for invalid shapes, indices, or strides.
    pub fn select(&self, axes: &[ExprIndex]) -> Result<Self, ExprShapeError> {
        let selection = Selection::new(self.shape()?, axes, "selection")?;
        let element = |i, j| selection.entry(self, i, j);
        match selection.output {
            ExprShape::Scalar => Ok(element(0, 0)),
            ExprShape::Vector { len } => Ok(vector((0..len).map(|i| {
                let (i, j) = selection.vector_coords(i);
                element(i, j)
            }))),
            ExprShape::Matrix { rows, cols } => matrix_with(rows, cols, element),
        }
    }

    /// Return a new expression with the selected entries replaced.
    ///
    /// A scalar replacement fills the selection. Vector and matrix replacements
    /// must match the shape of the selection.
    ///
    /// # Errors
    /// Returns an error for invalid shapes, indices, or strides.
    pub fn with_selection(&self, axes: &[ExprIndex], value: &Self) -> Result<Self, ExprShapeError> {
        let selection = Selection::new(self.shape()?, axes, "replacement")?;
        let value_shape = value.shape()?;
        if value_shape != ExprShape::Scalar && value_shape != selection.output {
            return Err(ExprShapeError::new(
                "replacement",
                format!("expected {}, got {value_shape}", selection.output),
            ));
        }
        let replace = |i, j| {
            let row = selection.rows.position(i)?;
            let col = selection.cols.position(j)?;
            Some(match value_shape {
                ExprShape::Scalar => value.clone(),
                ExprShape::Vector { .. } => value.tensor_entry(value_shape, row + col),
                ExprShape::Matrix { cols, .. } => value.tensor_entry(value_shape, row * cols + col),
            })
        };
        match selection.input {
            ExprShape::Vector { len } => Ok(self.replace_vector_entries(len, |i| replace(0, i))),
            ExprShape::Matrix { rows, cols } => self.replace_matrix_entries(rows, cols, replace),
            ExprShape::Scalar => unreachable!("a selection requires a vector or matrix"),
        }
    }
}
