use std::ops::Range;

use crate::{
    Expr, ExprShape, ExprShapeError, dot, matmul, matrix_from_flat, matvec, solve, vector,
};

pub(crate) fn vector_len(expr: &Expr, operation: &'static str) -> Result<usize, ExprShapeError> {
    match expr.shape()? {
        ExprShape::Vector { len } => Ok(len),
        shape => Err(ExprShapeError::new(
            operation,
            format!("expected vector, got {shape}"),
        )),
    }
}

pub(crate) fn matrix_dims(
    expr: &Expr,
    operation: &'static str,
) -> Result<(usize, usize), ExprShapeError> {
    match expr.shape()? {
        ExprShape::Matrix { rows, cols } => Ok((rows, cols)),
        shape => Err(ExprShapeError::new(
            operation,
            format!("expected matrix, got {shape}"),
        )),
    }
}

fn square_size(expr: &Expr, operation: &'static str) -> Result<usize, ExprShapeError> {
    let (rows, cols) = matrix_dims(expr, operation)?;
    if rows != cols {
        return Err(ExprShapeError::new(
            operation,
            format!("expected square matrix, got {rows}x{cols}"),
        ));
    }
    Ok(rows)
}

fn matrix_with(
    rows: usize,
    cols: usize,
    element: impl Fn(usize, usize) -> Expr,
) -> Result<Expr, ExprShapeError> {
    let element = &element;
    matrix_from_flat(
        rows,
        cols,
        (0..rows).flat_map(|i| (0..cols).map(move |j| element(i, j))),
    )
}

pub(crate) fn sum(range: Range<usize>, element: &impl Fn(usize) -> Expr) -> Expr {
    match range.len() {
        0 => 0.0.into(),
        1 => element(range.start),
        len => {
            // Keep large symbolic reductions from building a deep chain of additions.
            let mid = range.start + len / 2;
            sum(range.start..mid, element) + sum(mid..range.end, element)
        }
    }
}

impl Expr {
    /// Transpose a matrix. A vector or scalar retains its shape and value.
    ///
    /// # Errors
    /// Returns an error if the expression has an invalid shape.
    pub fn transpose(&self) -> Result<Self, ExprShapeError> {
        match self.shape()? {
            ExprShape::Matrix { rows, cols } => {
                matrix_with(cols, rows, |i, j| self.matrix_element(j, i))
            }
            _ => Ok(self.clone()),
        }
    }

    /// Take the conjugate transpose. On a vector or scalar, apply conjugation.
    ///
    /// # Errors
    /// Returns an error if the expression has an invalid shape.
    pub fn dagger(&self) -> Result<Self, ExprShapeError> {
        match self.shape()? {
            ExprShape::Matrix { rows, cols } => {
                matrix_with(cols, rows, |i, j| self.matrix_element(j, i).conj())
            }
            _ => Ok(self.conj()),
        }
    }

    /// Sum the main diagonal of a matrix.
    ///
    /// # Errors
    /// Returns an error if the expression is not a valid matrix.
    pub fn trace(&self) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "trace")?;
        Ok(sum(0..rows.min(cols), &|i| self.matrix_element(i, i)))
    }

    /// Extract the main diagonal of a matrix as a vector.
    ///
    /// # Errors
    /// Returns an error if the expression is not a valid matrix.
    pub fn diagonal(&self) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "diagonal")?;
        Ok(vector(
            (0..rows.min(cols)).map(|i| self.matrix_element(i, i)),
        ))
    }

    /// Extract zero-based row `i` as a vector.
    ///
    /// # Errors
    /// Returns an error for an invalid matrix or out-of-bounds index.
    pub fn row(&self, i: usize) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "row")?;
        if i >= rows {
            return Err(ExprShapeError::new(
                "row",
                format!("index {i} is out of bounds for {rows} rows"),
            ));
        }
        Ok(vector((0..cols).map(|j| self.matrix_element(i, j))))
    }

    /// Extract zero-based column `j` as a vector.
    ///
    /// # Errors
    /// Returns an error for an invalid matrix or out-of-bounds index.
    pub fn col(&self, j: usize) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "col")?;
        if j >= cols {
            return Err(ExprShapeError::new(
                "col",
                format!("index {j} is out of bounds for {cols} columns"),
            ));
        }
        Ok(vector((0..rows).map(|i| self.matrix_element(i, j))))
    }

    /// Return the elements as a vector in row-major order.
    ///
    /// # Errors
    /// Returns an error if the expression has an invalid shape.
    pub fn flatten(&self) -> Result<Self, ExprShapeError> {
        let shape = self.shape()?;
        self.reshape(ExprShape::Vector {
            len: element_count(shape, "flatten")?,
        })
    }

    /// Rearrange elements in row-major order into a scalar, vector, or matrix.
    ///
    /// # Errors
    /// Returns an error if a shape is invalid or the element count changes.
    pub fn reshape(&self, shape: ExprShape) -> Result<Self, ExprShapeError> {
        let input = self.shape()?;
        let len = element_count(input, "reshape")?;
        if len != element_count(shape, "reshape")? {
            return Err(ExprShapeError::new(
                "reshape",
                format!("cannot reshape {input} to {shape}"),
            ));
        }
        if input == shape {
            return Ok(self.clone());
        }
        let element = |i| match input {
            ExprShape::Scalar => self.clone(),
            ExprShape::Vector { .. } => self.component(i),
            ExprShape::Matrix { cols, .. } => self.matrix_element(i / cols, i % cols),
        };
        match shape {
            ExprShape::Scalar => Ok(element(0)),
            ExprShape::Vector { .. } => Ok(vector((0..len).map(element))),
            ExprShape::Matrix { rows, cols } => matrix_from_flat(rows, cols, (0..len).map(element)),
        }
    }

    /// Compute the outer product of two vectors without conjugation.
    ///
    /// # Errors
    /// Returns an error if either operand is not a nonempty vector.
    pub fn outer(&self, other: &Self) -> Result<Self, ExprShapeError> {
        let rows = vector_len(self, "outer")?;
        let cols = vector_len(other, "outer")?;
        matrix_with(rows, cols, |i, j| self.component(i) * other.component(j))
    }

    /// Compute the dot product after conjugating this vector.
    ///
    /// # Errors
    /// Returns an error unless both operands are vectors of the same length.
    pub fn vdot(&self, other: &Self) -> Result<Self, ExprShapeError> {
        vector_len(self, "vdot")?;
        let product = dot(self.conj(), other);
        product.shape()?;
        Ok(product)
    }

    /// Compute the cross product of two three-component vectors.
    ///
    /// # Errors
    /// Returns an error unless both operands have shape `vector[3]`.
    pub fn cross(&self, other: &Self) -> Result<Self, ExprShapeError> {
        if vector_len(self, "cross")? != 3 || vector_len(other, "cross")? != 3 {
            return Err(ExprShapeError::new(
                "cross",
                "expected two vectors of length 3",
            ));
        }
        Ok(vector([(1usize, 2usize), (2, 0), (0, 1)].map(|(j, k)| {
            self.component(j) * other.component(k) - self.component(k) * other.component(j)
        })))
    }

    /// Return the absolute, Euclidean, or Frobenius norm, according to rank.
    #[must_use]
    pub fn norm(&self) -> Self {
        self.norm_sqr().sqrt()
    }

    /// Divide each element by the norm. A zero norm yields an undefined quotient.
    #[must_use]
    pub fn normalize(&self) -> Self {
        self / self.norm()
    }

    /// Form the outer product with this vector's conjugate.
    ///
    /// # Errors
    /// Returns an error if the expression is not a nonempty vector.
    pub fn projector(&self) -> Result<Self, ExprShapeError> {
        vector_len(self, "projector")?;
        self.outer(&self.conj())
    }

    /// Compute a Kronecker product. Mixed ranks align on the right.
    ///
    /// # Errors
    /// Returns an error for invalid inputs or unrepresentable output dimensions.
    pub fn kron(&self, other: &Self) -> Result<Self, ExprShapeError> {
        let left = self.shape()?;
        let right = other.shape()?;
        match (left, right) {
            (ExprShape::Scalar, _) | (_, ExprShape::Scalar) => Ok(self * other),
            (ExprShape::Vector { len: a }, ExprShape::Vector { len: b }) => {
                let len = checked_product(a, b, "kron")?;
                Ok(vector(
                    (0..len).map(|i| self.component(i / b) * other.component(i % b)),
                ))
            }
            _ => {
                let (a_rows, a_cols) = as_matrix_dims(left);
                let (b_rows, b_cols) = as_matrix_dims(right);
                matrix_with(
                    checked_product(a_rows, b_rows, "kron")?,
                    checked_product(a_cols, b_cols, "kron")?,
                    |i, j| {
                        as_matrix_element(self, left, i / b_rows, j / b_cols)
                            * as_matrix_element(other, right, i % b_rows, j % b_cols)
                    },
                )
            }
        }
    }

    /// Keep the main diagonal and entries below it.
    ///
    /// # Errors
    /// Returns an error if the expression is not a valid matrix.
    pub fn tril(&self) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "tril")?;
        matrix_with(rows, cols, |i, j| {
            if i >= j {
                self.matrix_element(i, j)
            } else {
                0.0.into()
            }
        })
    }

    /// Keep the main diagonal and entries above it.
    ///
    /// # Errors
    /// Returns an error if the expression is not a valid matrix.
    pub fn triu(&self) -> Result<Self, ExprShapeError> {
        let (rows, cols) = matrix_dims(self, "triu")?;
        matrix_with(rows, cols, |i, j| {
            if i <= j {
                self.matrix_element(i, j)
            } else {
                0.0.into()
            }
        })
    }

    /// Return the average of a square matrix and its adjoint.
    ///
    /// # Errors
    /// Returns an error if the expression is not a square matrix.
    pub fn hermitian_part(&self) -> Result<Self, ExprShapeError> {
        let n = square_size(self, "hermitian_part")?;
        matrix_with(n, n, |i, j| {
            (self.matrix_element(i, j) + self.matrix_element(j, i).conj()) / 2.0
        })
    }

    /// Compute the scalar quadratic form `v† A v`.
    ///
    /// # Errors
    /// Returns an error unless this is a square matrix and `v` has matching length.
    pub fn quadratic_form(&self, v: &Self) -> Result<Self, ExprShapeError> {
        v.vdot(&matvec(self, v))
    }

    /// Compute `AB - BA` for two square matrices of the same size.
    ///
    /// # Errors
    /// Returns an error unless both operands are square matrices of the same size.
    pub fn commutator(&self, other: &Self) -> Result<Self, ExprShapeError> {
        self.combine_products(other, "commutator", |ab, ba| ab - ba)
    }

    /// Compute `AB + BA` for two square matrices of the same size.
    ///
    /// # Errors
    /// Returns an error unless both operands are square matrices of the same size.
    pub fn anticommutator(&self, other: &Self) -> Result<Self, ExprShapeError> {
        self.combine_products(other, "anticommutator", |ab, ba| ab + ba)
    }

    fn combine_products(
        &self,
        other: &Self,
        operation: &'static str,
        combine: impl Fn(Self, Self) -> Self,
    ) -> Result<Self, ExprShapeError> {
        let n = square_size(self, operation)?;
        if square_size(other, operation)? != n {
            return Err(ExprShapeError::new(operation, "matrix sizes must match"));
        }
        let ab = matmul(self, other);
        let ba = matmul(other, self);
        matrix_with(n, n, |i, j| {
            combine(ab.matrix_element(i, j), ba.matrix_element(i, j))
        })
    }

    /// Raise a square matrix to an integer power by repeated squaring.
    /// Power zero gives the identity. Negative powers use linear solves.
    ///
    /// # Errors
    /// Returns an error if the expression is not a square matrix.
    pub fn matrix_power(&self, n: i32) -> Result<Self, ExprShapeError> {
        let size = square_size(self, "matrix_power")?;
        if n == 0 {
            return eye(size);
        }
        let base = if n < 0 {
            let identity = eye(size)?;
            let columns = (0..size)
                .map(|j| Ok(solve(self, identity.col(j)?)))
                .collect::<Result<Vec<_>, ExprShapeError>>()?;
            stack(&columns, 1)?
        } else {
            self.clone()
        };
        Ok(positive_power(base, n.unsigned_abs()))
    }

    /// Trace out the given zero-based subsystem axes in row-major tensor order.
    ///
    /// The retained subsystems stay in their original order. Tracing out every
    /// subsystem returns a 1-by-1 matrix.
    ///
    /// # Errors
    /// Returns an error if the dimensions do not multiply to the square matrix
    /// size, or if an axis is repeated or out of bounds.
    pub fn partial_trace(&self, dims: &[usize], axes: &[usize]) -> Result<Self, ExprShapeError> {
        let size = square_size(self, "partial_trace")?;
        if dims.contains(&0) || dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(size)
        {
            return Err(ExprShapeError::new(
                "partial_trace",
                format!("positive subsystem dimensions must multiply to {size}"),
            ));
        }
        let mut traced = vec![false; dims.len()];
        for &axis in axes {
            let Some(was_traced) = traced.get_mut(axis) else {
                return Err(ExprShapeError::new(
                    "partial_trace",
                    format!("subsystem axis {axis} is out of bounds"),
                ));
            };
            if std::mem::replace(was_traced, true) {
                return Err(ExprShapeError::new(
                    "partial_trace",
                    format!("subsystem axis {axis} is repeated"),
                ));
            }
        }
        if axes.is_empty() {
            return Ok(self.clone());
        }
        let mut kept_axes = Vec::new();
        let mut traced_axes = Vec::new();
        let mut stride = 1;
        for (&dim, is_traced) in dims.iter().zip(traced).rev() {
            let group = if is_traced {
                &mut traced_axes
            } else {
                &mut kept_axes
            };
            group.push((dim, stride));
            stride *= dim;
        }
        let kept = subsystem_offsets(&kept_axes);
        let traced = subsystem_offsets(&traced_axes);
        matrix_with(kept.len(), kept.len(), |i, j| {
            sum(0..traced.len(), &|k| {
                self.matrix_element(kept[i] + traced[k], kept[j] + traced[k])
            })
        })
    }
}

fn positive_power(base: Expr, n: u32) -> Expr {
    if n == 1 {
        return base;
    }
    let half = positive_power(base.clone(), n / 2);
    let square = matmul(&half, &half);
    if n.is_multiple_of(2) {
        square
    } else {
        matmul(square, base)
    }
}

fn subsystem_offsets(axes: &[(usize, usize)]) -> Vec<usize> {
    let len = axes.iter().map(|(dim, _)| dim).product();
    (0..len)
        .map(|mut index| {
            axes.iter()
                .map(|&(dim, stride)| {
                    let offset = (index % dim) * stride;
                    index /= dim;
                    offset
                })
                .sum()
        })
        .collect()
}

fn checked_product(a: usize, b: usize, operation: &'static str) -> Result<usize, ExprShapeError> {
    a.checked_mul(b)
        .ok_or_else(|| ExprShapeError::new(operation, "dimension product overflowed"))
}

fn element_count(shape: ExprShape, operation: &'static str) -> Result<usize, ExprShapeError> {
    match shape {
        ExprShape::Scalar => Ok(1),
        ExprShape::Vector { len } => Ok(len),
        ExprShape::Matrix { rows, cols } => checked_product(rows, cols, operation),
    }
}

/// Build an identity matrix of size `n`.
///
/// # Errors
/// Returns an error if `n` is zero or the size overflows.
pub fn eye(n: usize) -> Result<Expr, ExprShapeError> {
    matrix_with(n, n, |i, j| f64::from(i == j).into())
}

/// Build a scalar, vector, or matrix filled with zero.
///
/// # Errors
/// Returns an error for invalid matrix dimensions.
pub fn zeros(shape: ExprShape) -> Result<Expr, ExprShapeError> {
    filled(shape, 0.0)
}

/// Build a scalar, vector, or matrix filled with one.
///
/// # Errors
/// Returns an error for invalid matrix dimensions.
pub fn ones(shape: ExprShape) -> Result<Expr, ExprShapeError> {
    filled(shape, 1.0)
}

fn filled(shape: ExprShape, value: f64) -> Result<Expr, ExprShapeError> {
    let value = Expr::from(value);
    match shape {
        ExprShape::Scalar => Ok(value),
        ExprShape::Vector { len } => Ok(vector(std::iter::repeat_n(value, len))),
        ExprShape::Matrix { rows, cols } => matrix_with(rows, cols, |_, _| value.clone()),
    }
}

/// Build a diagonal matrix from a vector.
///
/// # Errors
/// Returns an error if the input is not a nonempty vector or the size overflows.
pub fn diag(v: &Expr) -> Result<Expr, ExprShapeError> {
    let n = vector_len(v, "diag")?;
    matrix_with(
        n,
        n,
        |i, j| if i == j { v.component(i) } else { 0.0.into() },
    )
}

fn axis_index(axis: isize, rank: isize, operation: &'static str) -> Result<usize, ExprShapeError> {
    let normalized = if axis < 0 { axis + rank } else { axis };
    if !(0..rank).contains(&normalized) {
        return Err(ExprShapeError::new(
            operation,
            format!("axis {axis} is out of bounds for rank {rank}"),
        ));
    }
    Ok(normalized as usize)
}

/// Stack scalars into a vector or equal-length vectors into a matrix.
/// Use axis 0 for rows or axis 1 for columns. Negative axes count from the end.
///
/// # Errors
/// Returns an error for an empty input list, incompatible shapes, or invalid axis.
pub fn stack(expressions: &[Expr], axis: isize) -> Result<Expr, ExprShapeError> {
    let shape = expressions
        .first()
        .ok_or_else(|| ExprShapeError::new("stack", "expected at least one expression"))?
        .shape()?;
    for expr in expressions {
        if expr.shape()? != shape {
            return Err(ExprShapeError::new(
                "stack",
                "all expressions must have the same shape",
            ));
        }
    }
    match shape {
        ExprShape::Scalar => {
            axis_index(axis, 1, "stack")?;
            Ok(vector(expressions.iter().cloned()))
        }
        ExprShape::Vector { len } => match axis_index(axis, 2, "stack")? {
            0 => matrix_with(expressions.len(), len, |i, j| expressions[i].component(j)),
            _ => matrix_with(len, expressions.len(), |i, j| expressions[j].component(i)),
        },
        ExprShape::Matrix { .. } => Err(ExprShapeError::new(
            "stack",
            "stacking matrices requires rank 3",
        )),
    }
}

/// Join vectors or matrices along an existing axis. Negative axes count from the end.
///
/// # Errors
/// Returns an error for an empty input list, incompatible shapes, invalid axis,
/// or unrepresentable output dimensions.
pub fn concatenate(expressions: &[Expr], axis: isize) -> Result<Expr, ExprShapeError> {
    let shape = expressions
        .first()
        .ok_or_else(|| ExprShapeError::new("concatenate", "expected at least one expression"))?
        .shape()?;
    match shape {
        ExprShape::Vector { .. } => {
            axis_index(axis, 1, "concatenate")?;
            let lengths = expressions
                .iter()
                .map(|expr| vector_len(expr, "concatenate"))
                .collect::<Result<Vec<_>, _>>()?;
            checked_sum(lengths.iter().copied(), "concatenate")?;
            Ok(vector(expressions.iter().zip(lengths).flat_map(
                |(expr, len)| (0..len).map(|i| expr.component(i)),
            )))
        }
        ExprShape::Matrix { .. } => {
            let axis = axis_index(axis, 2, "concatenate")?;
            let dims = expressions
                .iter()
                .map(|expr| matrix_dims(expr, "concatenate"))
                .collect::<Result<Vec<_>, _>>()?;
            join_matrices(expressions, &dims, axis, "concatenate")
        }
        ExprShape::Scalar => Err(ExprShapeError::new(
            "concatenate",
            "expected vectors or matrices",
        )),
    }
}

fn checked_sum(
    values: impl IntoIterator<Item = usize>,
    operation: &'static str,
) -> Result<usize, ExprShapeError> {
    values
        .into_iter()
        .try_fold(0usize, |sum, n| sum.checked_add(n))
        .ok_or_else(|| ExprShapeError::new(operation, "dimension sum overflowed"))
}

fn join_matrices(
    expressions: &[Expr],
    dims: &[(usize, usize)],
    axis: usize,
    operation: &'static str,
) -> Result<Expr, ExprShapeError> {
    let (first_rows, first_cols) = dims[0];
    let (along, across): (Vec<_>, Vec<_>) = dims
        .iter()
        .map(|&(rows, cols)| {
            if axis == 0 {
                (rows, cols)
            } else {
                (cols, rows)
            }
        })
        .unzip();
    if across.iter().any(|&n| n != across[0]) {
        return Err(ExprShapeError::new(
            operation,
            "dimensions outside the join axis must match",
        ));
    }
    let total = checked_sum(along.iter().copied(), operation)?;
    let boundaries: Vec<_> = along
        .into_iter()
        .scan(0, |end, len| {
            *end += len;
            Some(*end)
        })
        .collect();
    let (rows, cols) = if axis == 0 {
        (total, first_cols)
    } else {
        (first_rows, total)
    };
    matrix_with(rows, cols, |i, j| {
        let index = if axis == 0 { i } else { j };
        let block = boundaries.partition_point(|&end| end <= index);
        let local = index - if block == 0 { 0 } else { boundaries[block - 1] };
        if axis == 0 {
            expressions[block].matrix_element(local, j)
        } else {
            expressions[block].matrix_element(i, local)
        }
    })
}

fn as_matrix_dims(shape: ExprShape) -> (usize, usize) {
    match shape {
        ExprShape::Scalar => (1, 1),
        ExprShape::Vector { len } => (1, len),
        ExprShape::Matrix { rows, cols } => (rows, cols),
    }
}

fn as_matrix_element(expr: &Expr, shape: ExprShape, i: usize, j: usize) -> Expr {
    match shape {
        ExprShape::Scalar => expr.clone(),
        ExprShape::Vector { .. } => expr.component(j),
        ExprShape::Matrix { .. } => expr.matrix_element(i, j),
    }
}

/// Assemble a matrix by joining each block row horizontally and then joining
/// the resulting rows vertically. Scalars and vectors act as single-row blocks.
///
/// # Errors
/// Returns an error for empty block rows, incompatible dimensions, or an empty grid.
pub fn block(blocks: &[Vec<Expr>]) -> Result<Expr, ExprShapeError> {
    if blocks.is_empty() || blocks.iter().any(Vec::is_empty) {
        return Err(ExprShapeError::new(
            "block",
            "expected a nonempty grid of blocks",
        ));
    }
    let block_rows = blocks
        .iter()
        .map(|row| {
            let matrices = row
                .iter()
                .map(|expr| {
                    let shape = expr.shape()?;
                    let (rows, cols) = as_matrix_dims(shape);
                    expr.reshape(ExprShape::Matrix { rows, cols })
                })
                .collect::<Result<Vec<_>, ExprShapeError>>()?;
            let dims = matrices
                .iter()
                .map(|expr| matrix_dims(expr, "block"))
                .collect::<Result<Vec<_>, _>>()?;
            join_matrices(&matrices, &dims, 1, "block")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let dims = block_rows
        .iter()
        .map(|expr| matrix_dims(expr, "block"))
        .collect::<Result<Vec<_>, _>>()?;
    join_matrices(&block_rows, &dims, 0, "block")
}
