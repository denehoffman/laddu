use laddu_runtime::Device;

use super::{
    CompiledModel, CpuParameterTerm, Execution, GaussianNllTerm, Likelihood, LikelihoodResult,
    ParamLayout, ParamValues, ParameterTermKind, PreparedModel, RuntimeError, gaussian_pull,
};

/// Residual values and Jacobian in global free-parameter order.
#[derive(Debug, Default)]
pub struct ResidualEvaluation {
    /// One residual per observation or penalty component.
    pub values: Vec<f64>,
    /// Jacobian in row-major order, with one row per value.
    pub jacobian: Vec<f64>,
}

/// A prepared contributor to the residual vector and row-major Jacobian.
pub type ResidualTerm<'a> =
    Box<dyn Fn(&ParamValues, &mut ResidualEvaluation) -> LikelihoodResult<()> + Send + Sync + 'a>;

/// A prepared residual representation of a Gaussian likelihood and compatible penalties.
pub struct LikelihoodResiduals<'a> {
    layout: &'a ParamLayout,
    terms: Vec<ResidualTerm<'a>>,
}

impl Likelihood {
    /// Prepare unweighted Gaussian pulls and compatible penalty residuals.
    ///
    /// # Errors
    /// Returns an error for unsupported terms or nonlocal CPU execution.
    pub fn prepare_residuals(&self) -> LikelihoodResult<LikelihoodResiduals<'_>> {
        if self.execution.is_distributed()
            || matches!(self.execution.requested_device(), Device::Gpu(_))
        {
            return Err(RuntimeError::Data(
                "likelihood residuals require local CPU execution".into(),
            )
            .into());
        }
        Ok(LikelihoodResiduals {
            layout: self.params(),
            terms: self
                .terms
                .iter()
                .map(|term| term.prepare_residuals(&self.execution))
                .collect::<LikelihoodResult<_>>()?,
        })
    }
}

impl LikelihoodResiduals<'_> {
    /// Evaluate all residuals and their analytic Jacobian at this point.
    ///
    /// # Errors
    /// Returns an error for invalid parameters or a residual evaluation failure.
    pub fn evaluate(&self, free: &[f64]) -> LikelihoodResult<ResidualEvaluation> {
        let params = self.layout.values(free)?;
        let mut evaluation = ResidualEvaluation::default();
        for term in &self.terms {
            term(&params, &mut evaluation)?;
        }
        Ok(evaluation)
    }
}

impl GaussianNllTerm {
    pub(super) fn prepare_gaussian_residuals(
        &self,
        execution: &Execution,
    ) -> LikelihoodResult<ResidualTerm<'_>> {
        let projection = &self.prepared()?.projection;
        let plan = PreparedModel::prepare(&CompiledModel::from_expr(&self.pull)?, execution)?;
        Ok(Box::new(move |params, output| {
            let local = projection.project(params)?;
            let columns = params.layout().n_free();
            let mut row = vec![0.0; columns];
            for batch in self.data.batches()? {
                for evaluation in plan.evaluate_batch_with_gradient(&local, &batch?)? {
                    row.fill(0.0);
                    for (&column, derivative) in projection
                        .local_free_to_global_free
                        .iter()
                        .zip(evaluation.gradient())
                    {
                        row[column] = derivative.re;
                    }
                    output.values.push(evaluation.value().re);
                    output.jacobian.extend_from_slice(&row);
                }
            }
            Ok(())
        }))
    }
}

impl CpuParameterTerm {
    pub(super) fn prepare_parameter_residuals(&self) -> ResidualTerm<'_> {
        Box::new(move |params, output| {
            let columns = params.layout().n_free();
            let mut row = vec![0.0; columns];
            for &id in &self.parameter_ids {
                let value = params.get(id)?;
                let (residual, derivative) = match self.kind {
                    ParameterTermKind::Ridge { lambda } => {
                        let scale = lambda.sqrt() * std::f64::consts::SQRT_2;
                        (scale * value, scale)
                    }
                    ParameterTermKind::GaussianPrior {
                        mean: center,
                        sigma,
                    }
                    | ParameterTermKind::GaussianLikelihood {
                        observed: center,
                        sigma,
                    } => (gaussian_pull(value, center, sigma), sigma.recip()),
                    ParameterTermKind::Lasso { .. } => {
                        unreachable!("lasso does not register a residual evaluator")
                    }
                };
                row.fill(0.0);
                if let Some(index) = params.layout().free_id(id)? {
                    row[index.index()] = derivative;
                }
                output.values.push(residual);
                output.jacobian.extend_from_slice(&row);
            }
            Ok(())
        })
    }
}
