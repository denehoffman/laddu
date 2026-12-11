use laddu_data::LadduDataError;
use laddu_expr::parameters::ParamError;
use laddu_runtime::RuntimeError;
use thiserror::Error;

/// Result type returned by likelihood operations.
pub type LikelihoodResult<T> = Result<T, LikelihoodError>;

/// Error produced while constructing or evaluating a likelihood.
#[derive(Clone, Debug, Error)]
pub enum LikelihoodError {
    /// A term cannot be expressed as differentiable residuals.
    #[error("likelihood term `{0}` does not support least-squares residuals")]
    UnsupportedResidualTerm(String),
    /// A model could not be compiled for a likelihood term.
    #[error(transparent)]
    Compile(#[from] laddu_compile::CompileError),
    /// Dataset access failed.
    #[error(transparent)]
    Data(#[from] LadduDataError),
    /// Model preparation or execution failed.
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
    /// Parameter registration, validation, or lookup failed.
    #[error(transparent)]
    Params(#[from] ParamError),
    /// A likelihood intensity was non-positive.
    #[error("{dataset} intensity must be positive for a likelihood term, got {value}")]
    NonPositiveIntensity {
        /// Dataset on which the invalid intensity occurred.
        dataset: &'static str,
        /// Invalid intensity value.
        value: f64,
    },
    /// The accepted Monte Carlo integral was non-positive.
    #[error("accepted MC integral must be positive for acceptance correction, got {0}")]
    NonPositiveAcceptedIntegral(f64),
    /// The accepted Monte Carlo sample has no fitted support.
    #[error("accepted MC sample has zero fitted support")]
    MissingAcceptedSupport,
    /// The accepted Monte Carlo fitted integral was exactly zero.
    #[error("accepted MC fitted integral is zero")]
    ZeroAcceptedIntegral,
    /// The generated Monte Carlo integral was not positive.
    #[error("generated MC integral must be positive for yield evaluation, got {0}")]
    NonPositiveGeneratedIntegral(f64),
    /// The generated Monte Carlo sample has no fitted support.
    #[error("generated MC sample has zero fitted support")]
    MissingGeneratedSupport,
    /// The generated Monte Carlo fitted integral was exactly zero.
    #[error("generated MC fitted integral is zero")]
    ZeroGeneratedIntegral,
    /// A scalar yield quantity was not finite.
    #[error("{quantity} must be finite for yield evaluation, got {value}")]
    NonFiniteYield {
        /// Quantity whose evaluation was non-finite.
        quantity: &'static str,
        /// Non-finite value returned by the evaluator.
        value: f64,
    },
    /// A cross-section calculation received non-positive luminosity.
    #[error("luminosity must be positive for a cross section, got {0}")]
    NonPositiveLuminosity(f64),
    /// Two likelihood terms used the same name.
    #[error("duplicate likelihood term name: {0}")]
    DuplicateTermName(String),
    /// No likelihood term had the requested name.
    #[error("unknown likelihood term: {0}")]
    MissingTerm(String),
    /// The requested term was not an intensity term.
    #[error("likelihood term is not an intensity term: {0}")]
    NotIntensityTerm(String),
    /// The requested term does not determine an absolute intensity scale.
    #[error("likelihood term does not determine an absolute rate: {0}")]
    AbsoluteRateUnavailable(String),
    /// A term referenced a parameter absent from the global layout.
    #[error("likelihood term {term} references unknown parameter {parameter}")]
    MissingParameter {
        /// Likelihood term name.
        term: String,
        /// Missing parameter name.
        parameter: String,
    },
    /// A regularization term received an invalid weight.
    #[error("likelihood term {term} has invalid penalty weight {lambda}")]
    InvalidPenaltyWeight {
        /// Penalty term name.
        term: String,
        /// Invalid regularization weight.
        lambda: f64,
    },
    /// A Gaussian term received an invalid center or standard deviation.
    #[error(
        "likelihood term {term} requires a finite Gaussian center and positive finite sigma, got center {center} and sigma {sigma}"
    )]
    InvalidGaussianConstraint {
        /// Constraint term name.
        term: String,
        /// Gaussian center.
        center: f64,
        /// Gaussian standard deviation.
        sigma: f64,
    },
    /// A Gaussian data term received incompatible or invalid inputs.
    #[error("Gaussian data term {term}: {message}")]
    InvalidGaussianData {
        /// Likelihood term name.
        term: String,
        /// Description of the invalid model or data.
        message: String,
    },
    /// Parameter values belong to a different layout.
    #[error("parameter values were built for a different likelihood parameter layout")]
    ParameterLayoutMismatch,
    /// A destination gradient had the wrong length.
    #[error("gradient has length {actual}, expected {expected}")]
    GradientLengthMismatch {
        /// Expected gradient length.
        expected: usize,
        /// Actual gradient length.
        actual: usize,
    },
    /// A likelihood term was used before resolution.
    #[error("likelihood term has not been resolved: {0}")]
    UnresolvedTerm(String),
    /// A stochastic batch fraction was outside `(0, 1]`.
    #[error("stochastic batch fraction must be in (0, 1], got {0}")]
    InvalidBatchFraction(f64),
    /// A cross-section analysis input or operation was invalid.
    #[error("invalid cross-section analysis: {0}")]
    InvalidCrossSection(String),
}
