use ganesh::{
    Matrix, Vector,
    traits::{LeastSquaresProblem, ResidualEvaluation, Transform},
};
use laddu_expr::parameters::ParamLayout;
use laddu_likelihood::{Likelihood, LikelihoodResiduals};
use laddu_runtime::RuntimeError;

use crate::{FitError, FitResult};

/// Analytic residual and Jacobian adapter for ganesh's least-squares methods.
pub struct LeastSquaresFitProblem<'a> {
    layout: &'a ParamLayout,
    residuals: LikelihoodResiduals<'a>,
    transform: Option<&'a dyn Transform<f64, ganesh::NalgebraProvider>>,
}

impl<'a> LeastSquaresFitProblem<'a> {
    /// Prepare the resolved likelihood's residuals.
    ///
    /// # Errors
    /// Returns an error for unsupported terms or execution.
    pub fn prepare(likelihood: &'a Likelihood) -> FitResult<Self> {
        Ok(Self {
            layout: likelihood.params(),
            residuals: likelihood.prepare_residuals()?,
            transform: None,
        })
    }
    /// Fit residuals in the coordinates defined by an optimizer transform.
    pub fn with_transform(
        mut self,
        transform: &'a dyn Transform<f64, ganesh::NalgebraProvider>,
    ) -> Self {
        self.transform = Some(transform);
        self
    }
}

impl LeastSquaresProblem<f64, ganesh::NalgebraProvider, (), FitError>
    for LeastSquaresFitProblem<'_>
{
    fn evaluate_residuals(&self, x: &Vector, _: &()) -> FitResult<ResidualEvaluation> {
        let free = self
            .transform
            .map_or_else(|| x.to_vec(), |transform| transform.to_external(x).to_vec());
        self.layout.validate_free_values_classified(&free)?;
        let evaluation = self.residuals.evaluate(&free)?;
        if evaluation.values.len().checked_mul(free.len()) != Some(evaluation.jacobian.len()) {
            return Err(laddu_likelihood::LikelihoodError::from(RuntimeError::InvalidShape {
                index: 0,
                message: "residual Jacobian must have one row per residual and one column per free parameter".into(),
            }).into());
        }
        let jacobian = Matrix::from_vec(evaluation.values.len(), free.len(), evaluation.jacobian);
        Ok(ResidualEvaluation {
            residuals: Vector::from_vec(evaluation.values),
            jacobian: Some(match self.transform {
                Some(transform) => jacobian.mul_mat(&transform.to_external_jacobian(x)),
                None => jacobian,
            }),
        })
    }

    fn is_recoverable_trial_error(&self, error: &FitError) -> bool {
        matches!(error, FitError::InvalidEndpoint(_)) || error.is_objective_domain()
    }
}
