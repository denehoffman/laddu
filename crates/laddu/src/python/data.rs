use std::{path::PathBuf, sync::Arc};

use laddu_data::{
    LadduDataError, LadduDataResult,
    columns::{Column, ColumnDType},
    data::{Dataset, DatasetStats, EventBatch, MemoryPolicy},
    io::{
        EventBatchIter, EventSource, ReadPlan, SourceCapabilities, parquet::ParquetSource,
        root::RootSource,
    },
    schema::Schema,
};
use laddu_physics::vectors::RealVec4;
use laddu_runtime::{BinSpec, DatasetExprExt, MemoryBudget};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    inspect::PyStaticExpr,
    prelude::*,
    type_hint_identifier, type_hint_subscript, type_hint_union,
    types::{PyAny, PyDict, PyIterator},
};

super::io::hinted_input!(
    ExpressionInput,
    type_hint_union!(
        type_hint_identifier!("laddu", "Expr"),
        type_hint_subscript!(
            type_hint_identifier!("collections.abc", "Mapping"),
            type_hint_identifier!("builtins", "str"),
            type_hint_identifier!("laddu", "Expr")
        )
    )
);

use super::{
    error::to_py_err,
    expr::PyExpr,
    float_vec,
    histogram::{PyHistogram, PyJointHistogram},
    query::{PyBin, PyPredicate},
    runtime::{PyExecution, memory_decision_dict, parse_memory_budget},
};

fn path_string(path: &Bound<'_, PyAny>) -> PyResult<String> {
    let path: PathBuf = path.extract()?;
    Ok(path.to_string_lossy().into_owned())
}

pub(super) fn configure(
    dataset: Dataset,
    memory: Option<&Bound<'_, PyAny>>,
    cache: &str,
) -> PyResult<Dataset> {
    let budget = memory
        .map(parse_memory_budget)
        .transpose()?
        .unwrap_or(MemoryBudget::Auto);
    let dataset = dataset.with_memory_budget(budget);
    match cache.trim().to_ascii_lowercase().as_str() {
        "fastest" | "auto" => Ok(dataset.fastest()),
        "resident" => Ok(dataset.resident()),
        "streaming" => Ok(dataset.streaming()),
        _ => Err(PyValueError::new_err(
            "cache must be 'fastest', 'resident', or 'streaming'",
        )),
    }
}

#[pyclass(name = "ParquetSource", module = "laddu", frozen)]
#[derive(Clone)]
/// A configurable Parquet dataset source.
///
/// Parameters
/// ----------
/// path : path-like
///     Parquet file, directory, or glob understood by the Arrow reader.
/// memory : MemoryBudget, int, or str, optional
///     Host-memory budget. Defaults to automatic memory planning.
/// cache : {'fastest', 'resident', 'streaming'}, default='fastest'
///     Prefer the fastest fitting strategy or require a particular cache mode.
/// nulls : {'error', 'nan'}, default='error'
///     Reject null scalar values or replace them with NaN.
/// validate : bool, default=True
///     Validate every matched file when constructing the source.
///
/// Notes
/// -----
/// Constructing a source records the read plan. Data are loaded when the
/// resulting :class:`Dataset` is traversed.
pub struct PyParquetSource {
    inner: Dataset,
}

#[pymethods]
impl PyParquetSource {
    /// Configure a Parquet source.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``cache`` or ``nulls`` is invalid.
    /// LadduError
    ///     If the source cannot be discovered or validated.
    #[new]
    #[pyo3(signature = (
        path: "PathLike[str] | str",
        *,
        memory: "MemoryBudget | int | str | None" = None,
        cache="fastest",
        nulls="error",
        validate=true,
        schema=None
    ))]
    fn new(
        path: &Bound<'_, PyAny>,
        memory: Option<&Bound<'_, PyAny>>,
        cache: &str,
        nulls: &str,
        validate: bool,
        schema: Option<&super::io::PySchema>,
    ) -> PyResult<Self> {
        let mut builder = ParquetSource::builder(path_string(path)?).validate_all_files(validate);
        if let Some(schema) = schema {
            builder = builder.schema(Arc::clone(&schema.inner));
        }
        builder = match nulls {
            "error" => builder.error_on_nulls(),
            "nan" => builder.nulls_as_nan(),
            _ => return Err(PyValueError::new_err("nulls must be 'error' or 'nan'")),
        };
        Ok(Self {
            inner: configure(
                Dataset::new(builder.build().map_err(to_py_err)?),
                memory,
                cache,
            )?,
        })
    }
}

#[pyclass(name = "RootSource", module = "laddu", frozen)]
#[derive(Clone)]
/// A configurable ROOT TTree dataset source.
///
/// Parameters
/// ----------
/// path : path-like
///     ROOT file, directory, or glob.
/// tree : str, optional
///     TTree name. If omitted, the reader discovers a compatible tree.
/// memory : MemoryBudget, int, or str, optional
///     Host-memory budget. Defaults to automatic memory planning.
/// cache : {'fastest', 'resident', 'streaming'}, default='fastest'
///     Prefer the fastest fitting strategy or require a particular cache mode.
/// validate : bool, default=True
///     Validate every matched file when constructing the source.
pub struct PyRootSource {
    inner: Dataset,
}

#[pymethods]
impl PyRootSource {
    /// Configure a ROOT source.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``cache`` is invalid.
    /// LadduError
    ///     If the source, tree, or schema is invalid.
    #[new]
    #[pyo3(signature = (
        path: "PathLike[str] | str",
        *,
        tree=None,
        memory: "MemoryBudget | int | str | None" = None,
        cache="fastest",
        validate=true,
        schema=None
    ))]
    fn new(
        path: &Bound<'_, PyAny>,
        tree: Option<&str>,
        memory: Option<&Bound<'_, PyAny>>,
        cache: &str,
        validate: bool,
        schema: Option<&super::io::PySchema>,
    ) -> PyResult<Self> {
        let mut builder = RootSource::builder(path_string(path)?).validate_all_files(validate);
        if let Some(schema) = schema {
            builder = builder.schema(Arc::clone(&schema.inner));
        }
        if let Some(tree) = tree {
            builder = builder.tree(tree);
        }
        Ok(Self {
            inner: configure(
                Dataset::new(builder.build().map_err(to_py_err)?),
                memory,
                cache,
            )?,
        })
    }
}

#[pyclass(name = "ParquetSink", module = "laddu", frozen)]
#[derive(Clone)]
/// A destination for writing a dataset as Parquet.
///
/// Parameters
/// ----------
/// path : path-like
///     Output file or dataset directory.
/// precision : {'f32', 'f64'}, default='f64'
///     Floating-point storage precision.
pub struct PyParquetSink {
    path: PathBuf,
    precision: String,
}

#[pymethods]
impl PyParquetSink {
    /// Configure a Parquet destination.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``precision`` is not ``'f32'`` or ``'f64'``.
    #[new]
    #[pyo3(signature = (path, *, precision="f64"))]
    fn new(path: PathBuf, precision: &str) -> PyResult<Self> {
        validate_precision(precision)?;
        Ok(Self {
            path,
            precision: precision.to_owned(),
        })
    }
}

#[pyclass(name = "RootSink", module = "laddu", frozen)]
#[derive(Clone)]
/// A destination for writing a dataset as a ROOT TTree.
///
/// Parameters
/// ----------
/// path : path-like
///     Output ROOT file.
/// tree : str, default='tree'
///     Name of the output TTree.
/// precision : {'f32', 'f64'}, default='f64'
///     Floating-point storage precision.
pub struct PyRootSink {
    path: PathBuf,
    tree: String,
    precision: String,
}

#[pymethods]
impl PyRootSink {
    /// Configure a ROOT destination.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``precision`` is not ``'f32'`` or ``'f64'``.
    #[new]
    #[pyo3(signature = (path, *, tree="tree", precision="f64"))]
    fn new(path: PathBuf, tree: &str, precision: &str) -> PyResult<Self> {
        validate_precision(precision)?;
        Ok(Self {
            path,
            tree: tree.to_owned(),
            precision: precision.to_owned(),
        })
    }
}

fn validate_precision(precision: &str) -> PyResult<()> {
    match precision {
        "f32" | "f64" => Ok(()),
        _ => Err(PyValueError::new_err("precision must be 'f32' or 'f64'")),
    }
}

fn precision(value: &str) -> laddu_data::schema::Precision {
    match value {
        "f32" => laddu_data::schema::Precision::F32,
        _ => laddu_data::schema::Precision::F64,
    }
}

fn p4_array(values: &Bound<'_, PyAny>, name: &str) -> PyResult<(usize, Arc<[RealVec4]>)> {
    if let Ok(values) = values.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = values.shape();
        if shape[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "p4 column {name:?} must have shape (events, 4), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let column = values
            .as_array()
            .rows()
            .into_iter()
            .map(|row| RealVec4::new(row[0], row[1], row[2], row[3]))
            .collect();
        return Ok((shape[0], column));
    }
    if let Ok(values) = values.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = values.shape();
        if shape[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "p4 column {name:?} must have shape (events, 4), got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let column = values
            .as_array()
            .rows()
            .into_iter()
            .map(|row| RealVec4::new(row[0] as f64, row[1] as f64, row[2] as f64, row[3] as f64))
            .collect();
        return Ok((shape[0], column));
    }
    Err(PyValueError::new_err(format!(
        "p4 column {name:?} must be a float32 or float64 NumPy array"
    )))
}

fn scalar_array(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Arc<[f64]>> {
    if let Ok(values) = values.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(values.as_array().iter().copied().collect());
    }
    if let Ok(values) = values.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(values
            .as_array()
            .iter()
            .map(|&value| value as f64)
            .collect());
    }
    if let Ok(values) = float_vec(values) {
        return Ok(values.into());
    }
    Err(PyValueError::new_err(format!(
        "scalar column {name:?} must be a float32 or float64 NumPy array"
    )))
}

pub(super) fn parse_column_dtype(value: &Bound<'_, PyAny>) -> PyResult<ColumnDType> {
    if let Ok(name) = value.extract::<String>() {
        return name
            .parse()
            .map_err(|error| PyValueError::new_err(format!("{error}")));
    }
    let dtype = value
        .py()
        .import("numpy")?
        .getattr("dtype")?
        .call1((value,))?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "i" | "u") {
        return Err(PyValueError::new_err(
            "column dtype must be a supported integer type",
        ));
    }
    let name: String = dtype.getattr("name")?.extract()?;
    name.parse()
        .map_err(|error| PyValueError::new_err(format!("{error}")))
}

pub(super) fn column_declarations(
    columns: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(String, ColumnDType)>> {
    columns
        .map(|columns| {
            columns
                .iter()
                .map(|(name, dtype)| Ok((name.extract()?, parse_column_dtype(&dtype)?)))
                .collect()
        })
        .unwrap_or_else(|| Ok(Vec::new()))
}

fn exact_column(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Column> {
    let array = values
        .py()
        .import("numpy")?
        .getattr("asarray")?
        .call1((values,))?;
    if array.getattr("ndim")?.extract::<usize>()? != 1 {
        return Err(PyValueError::new_err(format!(
            "column {name:?} must be one-dimensional"
        )));
    }
    let dtype = parse_column_dtype(&array.getattr("dtype")?)?;
    let array = if array
        .getattr("dtype")?
        .getattr("isnative")?
        .extract::<bool>()?
    {
        array
    } else {
        array.call_method1("astype", (dtype.name(),))?
    };
    macro_rules! extract_column {
        ($ty:ty, $variant:ident) => {
            Column::$variant(
                array
                    .extract::<PyReadonlyArray1<'_, $ty>>()?
                    .as_array()
                    .iter()
                    .copied()
                    .collect(),
            )
        };
    }
    Ok(match dtype {
        ColumnDType::I8 => extract_column!(i8, I8),
        ColumnDType::U8 => extract_column!(u8, U8),
        ColumnDType::I16 => extract_column!(i16, I16),
        ColumnDType::U16 => extract_column!(u16, U16),
        ColumnDType::I32 => extract_column!(i32, I32),
        ColumnDType::U32 => extract_column!(u32, U32),
        ColumnDType::I64 => extract_column!(i64, I64),
        ColumnDType::U64 => extract_column!(u64, U64),
    })
}

pub(super) fn column_array<'py>(py: Python<'py>, column: &Column) -> Bound<'py, PyAny> {
    macro_rules! array {
        ($values:expr) => {{
            let array = PyArray1::from_vec(py, $values.to_vec());
            array.readwrite().make_nonwriteable();
            array.into_any()
        }};
    }
    match column {
        Column::I8(values) => array!(values),
        Column::U8(values) => array!(values),
        Column::I16(values) => array!(values),
        Column::U16(values) => array!(values),
        Column::I32(values) => array!(values),
        Column::U32(values) => array!(values),
        Column::I64(values) => array!(values),
        Column::U64(values) => array!(values),
    }
}

pub(super) fn event_batch_from_arrays(
    p4s: &Bound<'_, PyDict>,
    scalars: &Bound<'_, PyDict>,
    weights: Option<&Bound<'_, PyAny>>,
    columns: Option<&Bound<'_, PyDict>>,
) -> PyResult<EventBatch> {
    let mut p4_names = Vec::with_capacity(p4s.len());
    let mut p4_columns = Vec::with_capacity(p4s.len());
    let mut expected_len = None;

    for (name, values) in p4s.iter() {
        let name = name.extract::<String>()?;
        let (len, column) = p4_array(&values, &name)?;
        if expected_len.is_some_and(|expected| expected != len) {
            return Err(PyValueError::new_err(
                "all dataset columns must have the same number of events",
            ));
        }
        expected_len = Some(len);
        p4_names.push(name);
        p4_columns.push(column);
    }

    let mut scalar_names = Vec::with_capacity(scalars.len());
    let mut scalar_columns = Vec::with_capacity(scalars.len());
    for (name, values) in scalars.iter() {
        let name = name.extract::<String>()?;
        let values = scalar_array(&values, &name)?;
        let len = values.len();
        if expected_len.is_some_and(|expected| expected != len) {
            return Err(PyValueError::new_err(
                "all dataset columns must have the same number of events",
            ));
        }
        expected_len = Some(len);
        scalar_names.push(name);
        scalar_columns.push(values);
    }

    let mut declarations = Vec::new();
    let mut exact_columns = Vec::new();
    if let Some(columns) = columns {
        for (name, values) in columns {
            let name: String = name.extract()?;
            let column = exact_column(&values, &name)?;
            if expected_len.is_some_and(|len| len != column.len()) {
                return Err(PyValueError::new_err(
                    "all dataset columns must have the same number of events",
                ));
            }
            expected_len = Some(column.len());
            declarations.push((name, column.dtype()));
            exact_columns.push(column);
        }
    }

    let weights = weights
        .map(|weights| {
            let values = scalar_array(weights, "weights")?;
            if expected_len.is_some_and(|expected| expected != values.len()) {
                return Err(PyValueError::new_err(
                    "weights must have the same number of events as the dataset columns",
                ));
            }
            Ok(values)
        })
        .transpose()?;
    let schema = Schema::new(p4_names, scalar_names, weights.is_some())
        .and_then(|schema| schema.with_columns(declarations))
        .map_err(to_py_err)?;
    schema
        .validate_column_names(&Default::default())
        .map_err(to_py_err)?;
    EventBatch::new_with_columns(
        Arc::new(schema),
        p4_columns,
        scalar_columns,
        exact_columns,
        weights,
    )
    .map_err(to_py_err)
}

struct PythonBatchSource {
    schema: Arc<Schema>,
    batch_factory: Py<PyAny>,
    length: Option<u64>,
}

impl EventSource for PythonBatchSource {
    fn schema(&self) -> LadduDataResult<Arc<Schema>> {
        Ok(Arc::clone(&self.schema))
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            exact_len: self.length.is_some(),
            streaming: true,
            ..SourceCapabilities::default()
        }
    }

    fn num_events(&self) -> LadduDataResult<Option<u64>> {
        Ok(self.length)
    }

    fn batches(&self, plan: ReadPlan) -> LadduDataResult<EventBatchIter> {
        let iterator = Python::attach(|py| {
            let kwargs = PyDict::new(py);
            kwargs.set_item("chunk_size", plan.chunk_size)?;
            kwargs.set_item("rank", plan.rank())?;
            kwargs.set_item("nranks", plan.nranks())?;
            self.batch_factory
                .bind(py)
                .call((), Some(&kwargs))?
                .try_iter()
                .map(Bound::unbind)
        })
        .map_err(|error| python_source_error("batch factory failed", error))?;

        Ok(Box::new(PythonBatchIter {
            schema: Arc::clone(&self.schema),
            iterator,
        }))
    }
}

struct PythonBatchIter {
    schema: Arc<Schema>,
    iterator: Py<PyIterator>,
}

impl Iterator for PythonBatchIter {
    type Item = LadduDataResult<EventBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        Python::attach(|py| {
            let mut iterator = self.iterator.bind(py).clone();
            match iterator.next()? {
                Ok(value) => Some(
                    event_batch_from_mapping(&value, &self.schema)
                        .map_err(|error| python_source_error("invalid batch", error)),
                ),
                Err(error) => Some(Err(python_source_error("batch iterator failed", error))),
            }
        })
    }
}

fn python_source_error(context: &str, error: PyErr) -> LadduDataError {
    super::io::callback_error(format!("Python {context}"), error)
}

impl Drop for PythonBatchIter {
    fn drop(&mut self) {
        Python::attach(|py| {
            if let Ok(close) = self.iterator.bind(py).getattr("close") {
                let _ = close.call0();
            }
        });
    }
}

pub(super) fn event_batch_from_mapping(
    value: &Bound<'_, PyAny>,
    schema: &Schema,
) -> PyResult<EventBatch> {
    if let Ok(batch) = value.extract::<PyRef<'_, super::io::PyEventBatch>>() {
        return reorder_batch(&batch.inner, schema);
    }
    let mapping = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("each batch must be a dict with 'p4s' and 'scalars' mappings")
    })?;
    let p4s = mapping
        .get_item("p4s")?
        .ok_or_else(|| PyValueError::new_err("batch is missing 'p4s'"))?;
    let p4s = p4s
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("batch 'p4s' must be a dict"))?;
    let scalars = mapping
        .get_item("scalars")?
        .ok_or_else(|| PyValueError::new_err("batch is missing 'scalars'"))?;
    let scalars = scalars
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("batch 'scalars' must be a dict"))?;
    let weights = mapping.get_item("weights")?;
    let columns = mapping.get_item("columns")?;
    let columns = columns
        .as_ref()
        .map(|value| value.cast::<PyDict>())
        .transpose()?;
    let weights = weights.as_ref().filter(|weights| !weights.is_none());
    let batch = event_batch_from_arrays(p4s, scalars, weights, columns)?;

    reorder_batch(&batch, schema)
}

fn reorder_batch(batch: &EventBatch, schema: &Schema) -> PyResult<EventBatch> {
    if batch.schema().n_p4s() != schema.n_p4s()
        || batch.schema().n_scalars() != schema.n_scalars()
        || batch.schema().n_columns() != schema.n_columns()
        || schema.columns().iter().any(|(name, dtype)| {
            batch
                .column_named(name)
                .is_none_or(|column| column.dtype() != *dtype)
        })
        || batch.weights_column().is_some() != schema.has_weight()
        || schema
            .p4s()
            .iter()
            .any(|name| batch.schema().p4_index(name).is_none())
        || schema
            .scalars()
            .iter()
            .any(|name| batch.schema().scalar_index(name).is_none())
    {
        return Err(PyValueError::new_err(format!(
            "batch schema {:?} does not match declared schema {schema:?}",
            batch.schema()
        )));
    }

    let reordered = EventBatch::new_with_columns_and_len(
        Arc::new(schema.clone()),
        schema
            .p4s()
            .iter()
            .map(|name| Arc::from(batch.vec4_column_named(name).expect("validated column")))
            .collect(),
        schema
            .scalars()
            .iter()
            .map(|name| Arc::from(batch.scalar_column_named(name).expect("validated column")))
            .collect(),
        schema
            .columns()
            .iter()
            .map(|(name, _)| batch.column_named(name).expect("validated column").clone())
            .collect(),
        batch.weights_column().map(Arc::from),
        batch.len(),
    )
    .map_err(to_py_err)?;
    match batch.row_ids() {
        Some(ids) => reordered.with_row_ids(Arc::from(ids)).map_err(to_py_err),
        None => Ok(reordered),
    }
}

#[pyclass(name = "Dataset", module = "laddu", frozen)]
#[derive(Clone)]
/// A reusable collection of weighted physics events.
///
/// Parameters
/// ----------
/// source : ParquetSource or RootSource
///     Lazy source that defines the dataset schema and read plan.
/// bootstrap_groups : Sequence[str], optional
///     Exact integer columns whose equal tuples share one Poisson multiplier.
/// bootstrap_namespace : str, default=''
///     Separate independent samples; reuse across cuts/models of the same sample.
///
/// Examples
/// --------
/// Construct a dataset directly from NumPy arrays:
///
/// >>> import laddu as ld
/// >>> import numpy as np
/// >>> events = ld.Dataset.from_arrays(
/// ...     p4s={"beam": np.array([[5.0, 0.0, 0.0, 5.0]])},
/// ...     scalars={"run": np.array([1.0])},
/// ... )
/// >>> len(events)
/// 1
/// >>> events.p4_names()
/// ['beam']
pub struct PyDataset {
    pub(crate) inner: Dataset,
}

#[pyclass(name = "DatasetStats", module = "laddu", frozen)]
#[derive(Clone)]
/// Cached weight diagnostics for one immutable :class:`Dataset` view.
///
/// ``sum_weights`` is signed, while ``positive_weights`` and
/// ``negative_weights`` report the separated signed contributions. The
/// squared-weight sum and effective entries are the fill-statistics quantities
/// used for weighted uncertainty calculations; they are distinct from any
/// later yield error budget.
pub struct PyDatasetStats {
    #[pyo3(get)]
    events: u64,
    #[pyo3(get)]
    sum_weights: f64,
    #[pyo3(get)]
    sum_squared_weights: f64,
    #[pyo3(get)]
    effective_entries: Option<f64>,
    #[pyo3(get)]
    positive_weights: f64,
    #[pyo3(get)]
    negative_weights: f64,
}

impl From<DatasetStats> for PyDatasetStats {
    fn from(stats: DatasetStats) -> Self {
        Self {
            events: stats.events(),
            sum_weights: stats.sum_weights(),
            sum_squared_weights: stats.sum_squared_weights(),
            effective_entries: stats.effective_entries(),
            positive_weights: stats.positive_weights(),
            negative_weights: stats.negative_weights(),
        }
    }
}

#[pymethods]
impl PyDatasetStats {
    fn __repr__(&self) -> String {
        format!(
            "DatasetStats(events={}, sum_weights={}, sum_squared_weights={}, effective_entries={:?}, positive_weights={}, negative_weights={})",
            self.events,
            self.sum_weights,
            self.sum_squared_weights,
            self.effective_entries,
            self.positive_weights,
            self.negative_weights,
        )
    }
}

fn configure_bootstrap(
    dataset: Dataset,
    groups: Option<Vec<String>>,
    namespace: &str,
) -> PyResult<Dataset> {
    match groups {
        Some(columns) => dataset
            .with_bootstrap_groups(columns, namespace.to_owned())
            .map_err(to_py_err),
        None if namespace.is_empty() => Ok(dataset),
        None => Err(PyValueError::new_err(
            "bootstrap_namespace requires bootstrap_groups",
        )),
    }
}

#[pymethods]
impl PyDataset {
    /// Create a dataset from a file source.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``source`` is not a :class:`ParquetSource`, :class:`RootSource`,
    ///     or :class:`laddu.io.FormatSource`.
    #[new]
    #[pyo3(signature = (source: "ParquetSource | RootSource | io.FormatSource", *,
        bootstrap_groups: "Sequence[str] | None" = None, bootstrap_namespace=""))]
    fn new(
        source: &Bound<'_, PyAny>,
        bootstrap_groups: Option<Vec<String>>,
        bootstrap_namespace: &str,
    ) -> PyResult<Self> {
        if let Ok(source) = source.extract::<PyRef<'_, super::io::PyFormatSource>>() {
            return Ok(Self {
                inner: configure_bootstrap(
                    source.dataset.clone(),
                    bootstrap_groups,
                    bootstrap_namespace,
                )?,
            });
        }
        if let Ok(source) = source.extract::<PyRef<'_, PyParquetSource>>() {
            return Ok(Self {
                inner: configure_bootstrap(
                    source.inner.clone(),
                    bootstrap_groups,
                    bootstrap_namespace,
                )?,
            });
        }
        if let Ok(source) = source.extract::<PyRef<'_, PyRootSource>>() {
            return Ok(Self {
                inner: configure_bootstrap(
                    source.inner.clone(),
                    bootstrap_groups,
                    bootstrap_namespace,
                )?,
            });
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Dataset source must be a ParquetSource, RootSource, or FormatSource",
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (
        *,
        p4s: "dict[str, numpy.typing.NDArray[numpy.float32 | numpy.float64]] | None" = None,
        scalars: "dict[str, numpy.typing.NDArray[numpy.float32 | numpy.float64]] | None" = None,
        columns: "dict[str, numpy.typing.ArrayLike] | None" = None,
        weights: "Sequence[float] | numpy.typing.NDArray[numpy.float32 | numpy.float64] | None" = None,
        bootstrap_groups: "Sequence[str] | None" = None,
        bootstrap_namespace=""
    ))]
    /// Create an in-memory dataset from NumPy columns.
    ///
    /// Parameters
    /// ----------
    /// p4s : dict[str, numpy.ndarray], optional
    ///     Four-vector columns with shape ``(n_events, 4)`` and components in
    ///     ``(E, px, py, pz)`` order.
    /// scalars : dict[str, numpy.ndarray], optional
    ///     One-dimensional scalar columns.
    /// columns : dict[str, array-like], optional
    ///     Exact integer row-data columns, distinct from expression scalars.
    ///     Signed and unsigned 8-, 16-, 32-, and 64-bit dtypes are preserved.
    ///     Inputs are copied; floats, booleans, objects, and nulls are rejected.
    /// weights : numpy.ndarray, optional
    ///     One-dimensional event weights. Unit weights are used by default.
    /// bootstrap_groups : Sequence[str], optional
    ///     Exact integer grouping columns for shared Poisson bootstrap draws.
    ///     Equal keys share a multiplier applied to existing signed weights.
    /// bootstrap_namespace : str, default=''
    ///     Sample namespace, independent of row order, cuts and likelihood term order.
    ///     Requires bootstrap_groups; central weights and MC stay unchanged.
    ///
    /// Returns
    /// -------
    /// Dataset
    ///     A resident, in-memory dataset.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If a dtype or shape is invalid, or column lengths differ.
    /// LadduError
    ///     If the column names do not form a valid schema.
    fn from_arrays(
        py: Python<'_>,
        p4s: Option<&Bound<'_, PyDict>>,
        scalars: Option<&Bound<'_, PyDict>>,
        columns: Option<&Bound<'_, PyDict>>,
        weights: Option<&Bound<'_, PyAny>>,
        bootstrap_groups: Option<Vec<String>>,
        bootstrap_namespace: &str,
    ) -> PyResult<Self> {
        let empty = PyDict::new(py);
        let p4s = p4s.unwrap_or(&empty);
        let scalars = scalars.unwrap_or(&empty);
        Ok(Self {
            inner: configure_bootstrap(
                Dataset::from_batch(event_batch_from_arrays(p4s, scalars, weights, columns)?),
                bootstrap_groups,
                bootstrap_namespace,
            )?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        batch_factory: "Callable[..., Iterable[io.EventBatch | dict[str, object]]]",
        *,
        schema: "Schema | dict[str, object]",
        length=None,
        memory: "MemoryBudget | int | str | None" = None,
        cache="fastest",
        bootstrap_groups: "Sequence[str] | None" = None,
        bootstrap_namespace=""
    ))]
    /// Create a reusable streaming dataset from a Python batch factory.
    ///
    /// The factory is called for every source traversal with keyword arguments
    /// ``chunk_size``, ``rank``, and ``nranks``. It must return a fresh iterable
    /// of :class:`laddu.io.EventBatch` objects or dictionaries containing
    /// ``p4s`` and ``scalars`` mappings and an optional ``weights`` array.
    ///
    /// Parameters
    /// ----------
    /// batch_factory : callable
    ///     Callable replaying identical ordered rows on every traversal.
    ///     Batch boundaries may vary; row order and contents must remain stable.
    /// schema : laddu.io.Schema or dict
    ///     Canonical schema or mapping with ``p4s`` and ``scalars`` name
    ///     sequences, optional integer ``columns`` dtype mapping, and boolean
    ///     ``weights`` entry. Integer batch dtypes must match exactly.
    /// length : int, optional
    ///     Exact number of events, when cheaply known.
    /// memory : MemoryBudget, int, or str, optional
    ///     Host-memory budget. Defaults to automatic memory planning.
    /// cache : {'fastest', 'resident', 'streaming'}, default='fastest'
    ///     Prefer the fastest fitting strategy or require a cache mode.
    /// bootstrap_groups : Sequence[str], optional
    ///     Exact integer grouping columns for shared Poisson bootstrap draws.
    ///     Equal keys share a multiplier applied to existing signed weights.
    /// bootstrap_namespace : str, default=''
    ///     Sample namespace, independent of row order, cuts and likelihood term order.
    ///     Requires bootstrap_groups; central weights and MC stay unchanged.
    ///
    /// Returns
    /// -------
    /// Dataset
    ///     A lazy dataset that requests fresh batches for each traversal.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``batch_factory`` is not callable or ``schema`` has invalid types.
    /// ValueError
    ///     If the schema or cache mode is invalid.
    fn from_batches(
        batch_factory: Py<PyAny>,
        schema: &Bound<'_, PyAny>,
        length: Option<u64>,
        memory: Option<&Bound<'_, PyAny>>,
        cache: &str,
        bootstrap_groups: Option<Vec<String>>,
        bootstrap_namespace: &str,
    ) -> PyResult<Self> {
        if !batch_factory.bind(schema.py()).is_callable() {
            return Err(PyTypeError::new_err("batch_factory must be callable"));
        }
        let schema = if let Ok(schema) = schema.extract::<PyRef<'_, super::io::PySchema>>() {
            Arc::clone(&schema.inner)
        } else {
            let schema = schema.cast::<PyDict>()?;
            let p4s = schema
                .get_item("p4s")?
                .ok_or_else(|| PyValueError::new_err("schema is missing 'p4s'"))?
                .extract::<Vec<String>>()?;
            let scalars = schema
                .get_item("scalars")?
                .ok_or_else(|| PyValueError::new_err("schema is missing 'scalars'"))?
                .extract::<Vec<String>>()?;
            let has_weight = schema
                .get_item("weights")?
                .map(|value| value.extract::<bool>())
                .transpose()?
                .unwrap_or(false);
            let columns = schema.get_item("columns")?;
            let columns = columns
                .as_ref()
                .map(|value| value.cast::<PyDict>())
                .transpose()?;
            let schema = Schema::new(p4s, scalars, has_weight)
                .map_err(to_py_err)?
                .with_columns(column_declarations(columns)?)
                .map_err(to_py_err)?;
            schema
                .validate_column_names(&laddu_data::schema::SchemaColumnNames::default())
                .map_err(to_py_err)?;
            Arc::new(schema)
        };
        let source = PythonBatchSource {
            schema,
            batch_factory,
            length,
        };
        Ok(Self {
            inner: configure_bootstrap(
                configure(Dataset::new(source), memory, cache)?,
                bootstrap_groups,
                bootstrap_namespace,
            )?,
        })
    }

    fn __repr__(&self) -> String {
        let policy = match self.inner.memory_policy() {
            MemoryPolicy::Fastest => "fastest",
            MemoryPolicy::Resident => "resident",
            MemoryPolicy::Streaming => "streaming",
        };
        format!(
            "Dataset(memory_policy={policy:?}, memory={:?})",
            self.inner.memory_budget()
        )
    }

    /// Return the most recent memory-derived read decision, if data were read.
    fn memory_decision<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .last_memory_decision()
            .as_ref()
            .map(|decision| memory_decision_dict(py, decision))
            .transpose()
    }

    /// Return the names of all four-vector columns.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     Names in schema order.
    fn p4_names(&self) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .schema()
            .map_err(to_py_err)?
            .p4s()
            .iter()
            .map(ToString::to_string)
            .collect())
    }

    /// Return the names of all scalar columns.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     Names in schema order.
    fn scalar_names(&self) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .schema()
            .map_err(to_py_err)?
            .scalars()
            .iter()
            .map(ToString::to_string)
            .collect())
    }

    /// Return float scalar names followed by exact column names in schema order.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     Names accepted by :meth:`column`; four-momenta and weights are excluded.
    fn column_names(&self) -> PyResult<Vec<String>> {
        let schema = self.inner.schema().map_err(to_py_err)?;
        Ok(schema
            .scalars()
            .iter()
            .map(ToString::to_string)
            .chain(schema.columns().iter().map(|(name, _)| name.to_string()))
            .collect())
    }

    /// Materialize a float scalar or exact integer column in this view's row order.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     A name returned by :meth:`column_names`.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     An independent, initially read-only one-dimensional array. Integer
    ///     dtype is preserved; existing float scalar storage returns ``float64``.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If the name is unknown or the dataset cannot be read.
    fn column<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let schema = self.inner.schema().map_err(to_py_err)?;
        let dataset = self.inner.clone();
        if let Some(index) = schema.scalar_index(name) {
            let values = py
                .detach(move || {
                    let mut values = Vec::new();
                    for batch in dataset.batches()? {
                        values.extend_from_slice(batch?.scalar_column(index));
                    }
                    Ok::<_, LadduDataError>(values)
                })
                .map_err(to_py_err)?;
            let array = PyArray1::from_vec(py, values);
            array.readwrite().make_nonwriteable();
            return Ok(array.into_any());
        }
        let values = py.detach(move || dataset.column(name)).map_err(to_py_err)?;
        Ok(column_array(py, &values))
    }

    #[pyo3(signature = (
        expr,
        *,
        execution=None,
        real=false
    ) -> "Any")]
    /// Evaluate one expression or a named mapping for every dataset row.
    ///
    /// Parameters
    /// ----------
    /// expr : Expr or Mapping[str, Expr]
    ///     One expression, or named expressions evaluated in one bounded source
    ///     traversal. Mapping order is preserved; an empty mapping reads no rows.
    /// execution : Execution, optional
    ///     Runtime configuration. Automatic local execution is used by default.
    /// real : bool, default=False
    ///     Require real-valued expressions and return ``float64`` arrays.
    ///     Complex expressions are rejected, not projected onto real components.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray or dict of numpy.ndarray
    ///     One value per row, or an array for each supplied name. Complex outputs
    ///     use ``complex128`` even when computation uses single precision.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If the expression cannot be compiled or the dataset cannot be read.
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        expr: ExpressionInput,
        execution: Option<&PyExecution>,
        real: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let expr = expr.0.bind(py);
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let dataset = self.inner.clone();
        if !expr.is_instance_of::<PyExpr>() {
            let mapping = py.import("collections.abc")?.getattr("Mapping")?;
            if !expr.is_instance(&mapping)? {
                return Err(PyTypeError::new_err(
                    "expr must be an Expr or a mapping of names to Expr",
                ));
            }
            let mut names = Vec::new();
            let mut expressions = Vec::new();
            for item in expr.call_method0("items")?.try_iter()? {
                let (name, value): (String, Py<PyExpr>) = item?.extract()?;
                names.push(name);
                expressions.push(value.borrow(py).inner.clone());
            }
            let result = PyDict::new(py);
            if expressions.is_empty() {
                return Ok(result.into_any());
            }
            let outputs = py
                .detach(move || dataset.evaluate_exprs(&expressions, &execution.inner, real))
                .map_err(to_py_err)?;
            for (name, values) in names.into_iter().zip(outputs) {
                if real {
                    result.set_item(
                        name,
                        PyArray1::from_vec(py, values.into_iter().map(|value| value.re).collect()),
                    )?;
                } else {
                    result.set_item(name, PyArray1::from_vec(py, values))?;
                }
            }
            return Ok(result.into_any());
        }
        let expr = expr.extract::<PyRef<'_, PyExpr>>()?.inner.clone();
        if real {
            let values = py
                .detach(move || dataset.evaluate_real(&expr, &execution.inner))
                .map_err(to_py_err)?;
            Ok(PyArray1::from_vec(py, values).into_any())
        } else {
            let values = py
                .detach(move || dataset.evaluate_expr(&expr, &execution.inner))
                .map_err(to_py_err)?;
            Ok(PyArray1::from_vec(py, values).into_any())
        }
    }

    #[pyo3(signature = (
        expr,
        *,
        bin_edges,
        event_weights=true,
        weight=None,
        execution=None
    ))]
    /// Evaluate a real scalar expression and fill a weighted histogram.
    ///
    /// The dataset is traversed once in bounded batches. Dataset event weights
    /// are enabled by default; ``weight`` multiplies either those weights or
    /// unit weights when ``event_weights`` is false. All upper edges are
    /// exclusive; the final upper edge belongs to overflow.
    ///
    /// Parameters
    /// ----------
    /// expr : Expr
    ///     Real scalar observable to histogram.
    /// bin_edges : sequence of float
    ///     Strictly increasing finite bin edges.
    /// event_weights : bool, default=True
    ///     Include the dataset's event weights.
    /// weight : Expr, optional
    ///     Additional real scalar weight multiplied event by event.
    /// execution : Execution, optional
    ///     Runtime configuration. Automatic local execution is used by default.
    ///
    /// Returns
    /// -------
    /// Histogram
    ///     Empirical weighted histogram with squared-weight uncertainties.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If edges, expressions, evaluated values, or the dataset are invalid.
    fn histogram(
        &self,
        py: Python<'_>,
        expr: &PyExpr,
        bin_edges: &Bound<'_, PyAny>,
        event_weights: bool,
        weight: Option<&PyExpr>,
        execution: Option<&PyExecution>,
    ) -> PyResult<PyHistogram> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let bins = BinSpec::edges(float_vec(bin_edges)?).map_err(to_py_err)?;
        let dataset = self.inner.clone();
        let expr = expr.inner.clone();
        let weight = weight.map(|weight| weight.inner.clone());
        let inner = py
            .detach(move || {
                dataset.histogram(
                    &expr,
                    bins,
                    event_weights,
                    weight.as_ref(),
                    &execution.inner,
                )
            })
            .map_err(to_py_err)?;
        Ok(PyHistogram { inner })
    }

    #[pyo3(signature = (
        axes,
        *,
        bin_edges,
        event_weights=true,
        weight=None,
        execution=None
    ))]
    /// Evaluate ordered real scalar axes and fill a bounded joint histogram.
    ///
    /// The returned values are flattened in row-major order (the last axis
    /// varies fastest). Nonfinite events take precedence over range diagnostics.
    fn joint_histogram(
        &self,
        py: Python<'_>,
        axes: &Bound<'_, PyAny>,
        bin_edges: &Bound<'_, PyAny>,
        event_weights: bool,
        weight: Option<&PyExpr>,
        execution: Option<&PyExecution>,
    ) -> PyResult<PyJointHistogram> {
        let axes = PyIterator::from_object(axes)?
            .map(|axis| -> PyResult<_> {
                let axis = axis?;
                Ok(axis.extract::<PyRef<'_, PyExpr>>()?.inner.clone())
            })
            .collect::<PyResult<Vec<_>>>()?;
        let bins = PyIterator::from_object(bin_edges)?
            .map(|edges| -> PyResult<_> {
                let edges = edges?;
                BinSpec::edges(float_vec(&edges)?).map_err(to_py_err)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        let dataset = self.inner.clone();
        let weight = weight.map(|weight| weight.inner.clone());
        let inner = py
            .detach(move || {
                dataset.joint_histogram(
                    &axes,
                    bins,
                    event_weights,
                    weight.as_ref(),
                    &execution.inner,
                )
            })
            .map_err(to_py_err)?;
        Ok(PyJointHistogram { inner })
    }

    /// Sum the event weights.
    ///
    /// Returns
    /// -------
    /// float
    ///     Sum over all explicit or implicit unit weights.
    fn sum_weights(&self, py: Python<'_>) -> PyResult<f64> {
        let dataset = self.inner.clone();
        py.detach(move || dataset.sum_weights()).map_err(to_py_err)
    }

    /// Return cached event and weight diagnostics for this immutable view.
    ///
    /// Returns
    /// -------
    /// DatasetStats
    ///     Event count, signed and separated weight totals, squared-weight
    ///     total, and effective entries.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If reading or transforming the dataset fails.
    fn stats(&self, py: Python<'_>) -> PyResult<PyDatasetStats> {
        let dataset = self.inner.clone();
        let stats = py
            .detach(move || dataset.stats())
            .map_err(|error| super::io::data_error(py, error))?;
        Ok(stats.into())
    }

    /// Materialize the event weights.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Array with shape ``(n_events,)``.
    #[pyo3(signature = () -> "Sequence[float]")]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let dataset = self.inner.clone();
        let weights = py
            .detach(move || {
                dataset.try_fold_events(Vec::new(), |mut weights, event| {
                    weights.push(event.weight());
                    Ok(weights)
                })
            })
            .map_err(|error| super::io::data_error(py, error))?;
        Ok(PyArray1::from_vec(py, weights))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        let dataset = self.inner.clone();
        let events = py
            .detach(move || dataset.stats().map(|stats| stats.events()))
            .map_err(|error| super::io::data_error(py, error))?;
        usize::try_from(events).map_err(|_| {
            pyo3::exceptions::PyOverflowError::new_err("dataset length does not fit in usize")
        })
    }

    #[pyo3(signature = (fraction, *, seed=0))]
    /// Select a reproducible random fraction of events.
    ///
    /// Parameters
    /// ----------
    /// fraction : float
    ///     Selection probability in the closed interval ``[0, 1]``.
    /// seed : int, default=0
    ///     Random seed.
    ///
    /// Returns
    /// -------
    /// Dataset
    ///     A lazily transformed dataset.
    ///
    /// Raises
    /// ------
    /// LadduError
    ///     If ``fraction`` is outside its valid range.
    fn subsample(&self, fraction: f64, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: self
                .inner
                .clone()
                .subsample(fraction, seed)
                .map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (*, seed=0))]
    /// Create a Poisson-bootstrap replica of the dataset.
    ///
    /// Each row weight is multiplied by a Poisson(1) draw. With configured
    /// bootstrap groups, equal keys share the draw; otherwise rows are independent.
    /// The transformation is deterministic for a given seed.
    ///
    /// Parameters
    /// ----------
    /// seed : int, default=0
    ///     Random seed.
    ///
    /// Returns
    /// -------
    /// Dataset
    ///     A lazily reweighted dataset.
    fn bootstrap(&self, seed: u64) -> Self {
        Self {
            inner: self.inner.clone().bootstrap(seed),
        }
    }

    #[pyo3(signature = (predicate, *, execution=None))]
    /// Retain events satisfying a symbolic predicate.
    ///
    /// Parameters
    /// ----------
    /// predicate : Predicate
    ///     Event-wise selection condition.
    /// execution : Execution, optional
    ///     Runtime configuration.
    ///
    /// Returns
    /// -------
    /// Dataset
    ///     The selected events.
    fn select(&self, predicate: &PyPredicate, execution: Option<&PyExecution>) -> PyResult<Self> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        Ok(Self {
            inner: self
                .inner
                .select(&predicate.inner, &execution.inner)
                .map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (expr, *, bins, execution=None))]
    /// Partition events into bins of an evaluated expression.
    ///
    /// Parameters
    /// ----------
    /// expr : Expr
    ///     Real-valued binning expression.
    /// bins : Bin
    ///     Uniform or explicitly edged bin specification.
    /// execution : Execution, optional
    ///     Runtime configuration.
    ///
    /// Returns
    /// -------
    /// list of BinnedDataset
    ///     Bin metadata and the events assigned to each bin.
    fn bin_by(
        &self,
        expr: &PyExpr,
        bins: &PyBin,
        execution: Option<&PyExecution>,
    ) -> PyResult<Vec<PyBinDataset>> {
        let execution = execution
            .cloned()
            .map(Ok)
            .unwrap_or_else(PyExecution::default_inner)?;
        Ok(self
            .inner
            .bin_by(&expr.inner, bins.inner.clone(), &execution.inner)
            .map_err(to_py_err)?
            .into_iter()
            .map(|bin| PyBinDataset {
                index: bin.index(),
                low: bin.lower(),
                high: bin.upper(),
                dataset: PyDataset {
                    inner: bin.into_dataset(),
                },
            })
            .collect())
    }

    /// Write all events to a configured file destination.
    ///
    /// Parameters
    /// ----------
    /// sink : ParquetSink or RootSink
    ///     Output format and path.
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If ``sink`` has an unsupported type.
    /// LadduError
    ///     If reading or writing fails.
    #[pyo3(signature = (sink: "ParquetSink | RootSink | io.FormatSink", *, output=None, chunk_size=None, execution=None))]
    fn write_to(
        &self,
        py: Python<'_>,
        sink: &Bound<'_, PyAny>,
        output: Option<&str>,
        chunk_size: Option<usize>,
        execution: Option<&PyExecution>,
    ) -> PyResult<super::io::PyWriteResult> {
        if let Ok(sink) = sink.extract::<PyRef<'_, super::io::PyFormatSink>>() {
            return sink.write_with_overrides(py, self, output, chunk_size, execution);
        }
        if let Ok(sink) = sink.extract::<PyRef<'_, PyParquetSink>>() {
            return super::io::builtin_write(
                py,
                self,
                sink.path.clone(),
                precision(&sink.precision),
                None,
                output.unwrap_or("auto"),
                chunk_size,
                execution,
            );
        }
        if let Ok(sink) = sink.extract::<PyRef<'_, PyRootSink>>() {
            return super::io::builtin_write(
                py,
                self,
                sink.path.clone(),
                precision(&sink.precision),
                Some(sink.tree.clone()),
                output.unwrap_or("auto"),
                chunk_size,
                execution,
            );
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Dataset sink must be a ParquetSink, RootSink, or FormatSink",
        ))
    }

    #[getter]
    /// Logical export schema. Exported batches always carry effective weights.
    fn schema(&self, py: Python<'_>) -> PyResult<super::io::PySchema> {
        Ok(super::io::PySchema {
            inner: super::io::export_schema(&self.inner)
                .map_err(|e| super::io::data_error(py, e))?,
        })
    }

    #[pyo3(signature = (*, chunk_size=None, execution=None))]
    /// Stream transformed events in closeable batches, with explicit effective weights.
    fn batches(
        &self,
        py: Python<'_>,
        chunk_size: Option<usize>,
        execution: Option<&PyExecution>,
    ) -> PyResult<super::io::PyBatchIterator> {
        super::io::dataset_batches(py, &self.inner, chunk_size, execution)
    }
}

#[pyclass(name = "BinnedDataset", module = "laddu", frozen)]
/// A dataset and the numeric interval that selected it.
///
/// Attributes
/// ----------
/// index : int
///     Zero-based bin index.
/// low : float
///     Inclusive lower edge.
/// high : float
///     Exclusive upper edge, except where the binning policy includes the final
///     boundary.
/// dataset : Dataset
///     Events assigned to this interval.
pub struct PyBinDataset {
    #[pyo3(get)]
    index: usize,
    #[pyo3(get)]
    low: f64,
    #[pyo3(get)]
    high: f64,
    #[pyo3(get)]
    dataset: PyDataset,
}

#[pyfunction]
#[pyo3(signature = (
    path: "PathLike[str] | str",
    *,
    memory: "MemoryBudget | int | str | None" = None,
    cache="fastest",
    nulls="error",
    validate=true,
    schema=None,
    bootstrap_groups: "Sequence[str] | None" = None,
    bootstrap_namespace=""
))]
/// Read a Parquet dataset.
///
/// This is shorthand for ``Dataset(ParquetSource(...))``.
///
/// Parameters
/// ----------
/// path : path-like
///     Parquet file, directory, or glob.
/// memory : MemoryBudget, int, or str, optional
///     Host-memory budget. Defaults to automatic memory planning.
/// cache : {'fastest', 'resident', 'streaming'}, default='fastest'
///     Dataset cache policy.
/// nulls : {'error', 'nan'}, default='error'
///     Null-value policy.
/// validate : bool, default=True
///     Validate every matched file.
/// schema : Schema, optional
///     Select only these logical fields before decoding. Integer dtypes must match exactly.
/// bootstrap_groups : Sequence[str], optional
///     Exact integer grouping columns for shared Poisson bootstrap draws.
///     Equal keys share a multiplier applied to existing signed weights.
/// bootstrap_namespace : str, default=''
///     Sample namespace, independent of row order, cuts and likelihood term order.
///     Requires bootstrap_groups; central weights and MC stay unchanged.
///
/// Returns
/// -------
/// Dataset
///     Configured dataset.
#[allow(clippy::too_many_arguments)]
pub fn read_parquet(
    path: &Bound<'_, PyAny>,
    memory: Option<&Bound<'_, PyAny>>,
    cache: &str,
    nulls: &str,
    validate: bool,
    schema: Option<&super::io::PySchema>,
    bootstrap_groups: Option<Vec<String>>,
    bootstrap_namespace: &str,
) -> PyResult<PyDataset> {
    let mut builder = ParquetSource::builder(path_string(path)?).validate_all_files(validate);
    if let Some(schema) = schema {
        builder = builder.schema(Arc::clone(&schema.inner));
    }
    builder = match nulls {
        "error" => builder.error_on_nulls(),
        "nan" => builder.nulls_as_nan(),
        _ => return Err(PyValueError::new_err("nulls must be 'error' or 'nan'")),
    };
    let dataset = Dataset::new(builder.build().map_err(to_py_err)?);
    Ok(PyDataset {
        inner: configure_bootstrap(
            configure(dataset, memory, cache)?,
            bootstrap_groups,
            bootstrap_namespace,
        )?,
    })
}

#[pyfunction]
#[pyo3(signature = (
    path: "PathLike[str] | str",
    *,
    tree=None,
    memory: "MemoryBudget | int | str | None" = None,
    cache="fastest",
    validate=true,
    schema=None,
    bootstrap_groups: "Sequence[str] | None" = None,
    bootstrap_namespace=""
))]
/// Read a ROOT TTree dataset.
///
/// This is shorthand for ``Dataset(RootSource(...))``.
///
/// Parameters
/// ----------
/// path : path-like
///     ROOT file, directory, or glob.
/// tree : str, optional
///     TTree name, or automatic discovery when omitted.
/// memory : MemoryBudget, int, or str, optional
///     Host-memory budget. Defaults to automatic memory planning.
/// cache : {'fastest', 'resident', 'streaming'}, default='fastest'
///     Dataset cache policy.
/// validate : bool, default=True
///     Validate every matched file.
/// schema : Schema, optional
///     Select only these logical fields before decoding. Integer dtypes must match exactly.
/// bootstrap_groups : Sequence[str], optional
///     Exact integer grouping columns for shared Poisson bootstrap draws.
///     Equal keys share a multiplier applied to existing signed weights.
/// bootstrap_namespace : str, default=''
///     Sample namespace, independent of row order, cuts and likelihood term order.
///     Requires bootstrap_groups; central weights and MC stay unchanged.
///
/// Returns
/// -------
/// Dataset
///     Configured dataset.
#[allow(clippy::too_many_arguments)]
pub fn read_root(
    path: &Bound<'_, PyAny>,
    tree: Option<&str>,
    memory: Option<&Bound<'_, PyAny>>,
    cache: &str,
    validate: bool,
    schema: Option<&super::io::PySchema>,
    bootstrap_groups: Option<Vec<String>>,
    bootstrap_namespace: &str,
) -> PyResult<PyDataset> {
    let mut builder = RootSource::builder(path_string(path)?).validate_all_files(validate);
    if let Some(schema) = schema {
        builder = builder.schema(Arc::clone(&schema.inner));
    }
    if let Some(tree) = tree {
        builder = builder.tree(tree);
    }
    let dataset = Dataset::new(builder.build().map_err(to_py_err)?);
    Ok(PyDataset {
        inner: configure_bootstrap(
            configure(dataset, memory, cache)?,
            bootstrap_groups,
            bootstrap_namespace,
        )?,
    })
}

#[pymodule]
/// Dataset sources, sinks, transformations, and file-reading helpers.
pub mod data {
    #[pymodule_export]
    use super::{
        PyBinDataset as BinnedDataset, PyDataset as Dataset, PyParquetSink as ParquetSink,
        PyParquetSource as ParquetSource, PyRootSink as RootSink, PyRootSource as RootSource,
        read_parquet, read_root,
    };
}
