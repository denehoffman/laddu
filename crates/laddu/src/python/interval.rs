use laddu_expr::parameters::ParamLayout;
use laddu_runtime::interval::{EventInput, Interval, IntervalError, IntervalModel, IntervalOps};
use numpy::{
    IntoPyArray,
    ndarray::{Array2, Array3},
};
use pyo3::{
    IntoPyObjectExt, create_exception, exceptions::PyTypeError, prelude::*, types::PyMapping,
};

use super::{
    data::PyDataset,
    error::{LadduError, to_py_err},
};

create_exception!(
    laddu,
    IntervalDomainError,
    LadduError,
    "An enclosure could not be verified on the supplied interval box."
);

create_exception!(
    laddu,
    MatrixVerificationError,
    IntervalDomainError,
    "A requested matrix property failed verification."
);

pub(super) fn matrix_verification_error(
    error: laddu_runtime::interval::MatrixVerificationError,
) -> PyErr {
    let result = MatrixVerificationError::new_err(error.to_string());
    Python::attach(|py| {
        let value = result.value(py);
        value.setattr("property", error.property)?;
        value.setattr("matrix", error.matrix)?;
        value.setattr("row", error.row)?;
        value.setattr("outcome", error.outcome.to_string())
    })
    .map_or_else(|attr_error| attr_error, |()| result)
}

fn interval_error(error: IntervalError) -> PyErr {
    match error {
        IntervalError::MatrixVerification(error) => matrix_verification_error(error),
        IntervalError::Unresolved { .. } => IntervalDomainError::new_err(error.to_string()),
        _ => to_py_err(error),
    }
}

pub(super) fn parameter_box(
    layout: &ParamLayout,
    bounds: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<Interval>> {
    let defaults = || {
        layout
            .free_parameters()
            .map(|spec| {
                let bounds = spec.bounds_spec();
                Interval::try_new(
                    bounds.min.unwrap_or(f64::NEG_INFINITY),
                    bounds.max.unwrap_or(f64::INFINITY),
                )
                .map_err(|err| to_py_err(format!("parameter `{}`: {err}", spec.name())))
            })
            .collect::<PyResult<Vec<_>>>()
    };
    let Some(bounds) = bounds else {
        return defaults();
    };
    let Ok(mapping) = bounds.cast::<PyMapping>() else {
        let values = bounds.extract::<Vec<Bound<'_, PyAny>>>().map_err(|_| {
            PyTypeError::new_err("parameters must be a sequence or a mapping by name")
        })?;
        return values
            .iter()
            .map(|value| extract_interval(value, "parameter bounds"))
            .collect();
    };
    let mut result = defaults()?;
    for item in mapping.items()? {
        let (key, value) = item.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
        let name = key.extract::<String>()?;
        let id = layout
            .id(&name)
            .ok_or_else(|| to_py_err(format!("unknown parameter `{name}`")))?;
        let free = layout
            .free_id(id)
            .map_err(to_py_err)?
            .ok_or_else(|| to_py_err(format!("parameter `{name}` is fixed")))?;
        result[free.index()] = extract_interval(&value, &name)?;
    }
    Ok(result)
}

fn event_box(
    model: &IntervalModel,
    event_bounds: Option<&Bound<'_, PyMapping>>,
) -> PyResult<Vec<Interval>> {
    let inputs = model.required_event_inputs();
    let Some(event_bounds) = event_bounds else {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        return Err(to_py_err(
            "model requires event inputs; supply a dataset or event_bounds",
        ));
    };
    for key in event_bounds.keys()? {
        let name = key.extract::<String>()?;
        if name != "scalars" && name != "p4" {
            return Err(to_py_err(format!("unknown event_bounds group `{name}`")));
        }
    }
    inputs
        .iter()
        .map(|input| {
            let missing = || to_py_err(format!("missing event bounds for {input:?}"));
            let group = match input {
                EventInput::Scalar(_) => "scalars",
                EventInput::P4(_, _) => "p4",
            };
            if !event_bounds.contains(group)? {
                return Err(missing());
            }
            let group = event_bounds.get_item(group)?.cast_into::<PyMapping>()?;
            match input {
                EventInput::Scalar(name) => {
                    if !group.contains(name)? {
                        return Err(missing());
                    }
                    extract_interval(&group.get_item(name)?, name)
                }
                EventInput::P4(name, component) => {
                    if !group.contains(name)? {
                        return Err(missing());
                    }
                    let components = group.get_item(name)?.cast_into::<PyMapping>()?;
                    if !components.contains(component.label())? {
                        return Err(missing());
                    }
                    extract_interval(
                        &components.get_item(component.label())?,
                        &format!("{name}.{}", component.label()),
                    )
                }
            }
        })
        .collect()
}
pub(super) fn evaluate<'py>(
    model: &IntervalModel,
    py: Python<'py>,
    dataset: Option<&PyDataset>,
    parameters: Option<&Bound<'_, PyAny>>,
    event_bounds: Option<&Bound<'_, PyMapping>>,
    real: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let parameters = parameter_box(model.params(), parameters)?;
    if let Some(dataset) = dataset {
        if event_bounds.is_some() {
            return Err(to_py_err("supply either dataset or event_bounds"));
        }
        let values = py
            .detach(|| model.bounds_dataset(&parameters, &dataset.inner))
            .map_err(interval_error)?;
        let rows = values.len();
        return if real {
            let endpoints = values
                .into_iter()
                .flat_map(|value| [value.re.inf(), value.re.sup()])
                .collect();
            Ok(Array2::from_shape_vec((rows, 2), endpoints)
                .map_err(to_py_err)?
                .into_pyarray(py)
                .into_any())
        } else {
            let endpoints = values
                .into_iter()
                .flat_map(|value| {
                    [
                        value.re.inf(),
                        value.re.sup(),
                        value.im.inf(),
                        value.im.sup(),
                    ]
                })
                .collect();
            Ok(Array3::from_shape_vec((rows, 2, 2), endpoints)
                .map_err(to_py_err)?
                .into_pyarray(py)
                .into_any())
        };
    }
    let events = event_box(model, event_bounds)?;
    let value = py
        .detach(|| model.bounds(&parameters, &events))
        .map_err(interval_error)?;
    if real {
        value.re.bounds().into_bound_py_any(py)
    } else {
        (value.re.bounds(), value.im.bounds()).into_bound_py_any(py)
    }
}

fn extract_interval(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Interval> {
    if let Ok(point) = value.extract::<f64>() {
        return checked_interval(point, point, name);
    }
    let [lower, upper] = value.extract::<[Option<f64>; 2]>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} requires a number or a pair of interval endpoints"
        ))
    })?;
    checked_interval(
        lower.unwrap_or(f64::NEG_INFINITY),
        upper.unwrap_or(f64::INFINITY),
        name,
    )
}

fn checked_interval(lower: f64, upper: f64, name: &str) -> PyResult<Interval> {
    Interval::try_new(lower, upper).map_err(|err| to_py_err(format!("{name}: {err}")))
}
