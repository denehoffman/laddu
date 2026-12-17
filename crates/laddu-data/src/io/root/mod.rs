use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
};

use froot::{PrimitiveSlice, PrimitiveType, Shape};
use laddu_physics::vectors::RealVec4;

use crate::{
    LadduDataError, LadduDataResult, Name,
    columns::{Column, ColumnDType},
    data::EventBatch,
    io::{
        DataFragment, EventSink, EventSource, FragmentedSource, OutputMode, OutputPath, ReadPlan,
        SinkState, SourceBuild, SourceBuildOptions, SourceCapabilities, WritePlan, build_source,
        fragmented_batches, sink_error, source_error,
    },
    schema::{
        ColumnInfo, ColumnType, PhysicalColumnRole, PhysicalSchemaPlan, Precision, Schema,
        SchemaColumnNames, SchemaInferenceOptions, SchemaWriteOptions, WriteWeightColumn,
    },
};

mod encode;

use encode::{WriteMessage, write_root_tree};

/// Event source backed by one or more ROOT TTrees.
#[derive(Clone, Debug)]
pub struct RootSource {
    files: Arc<[Arc<PathBuf>]>,
    tree_name: Name,
    schema: Arc<Schema>,
    options: RootReadOptions,
}

/// Schema, validation, glob, and tree-selection options for ROOT reads.
#[derive(Clone, Debug)]
pub struct RootReadOptions {
    /// Infer a logical schema when none is supplied.
    pub infer_schema: bool,
    /// Validate required columns in every matched file.
    pub validate_all_files: bool,
    /// Sort glob results for deterministic global row order.
    pub sort_glob: bool,
    /// TTree selection policy.
    pub tree: RootTreeSelection,
    /// Logical schema inference options.
    pub schema_inference: SchemaInferenceOptions,
}

impl Default for RootReadOptions {
    fn default() -> Self {
        Self {
            infer_schema: true,
            validate_all_files: true,
            sort_glob: true,
            tree: RootTreeSelection::First,
            schema_inference: SchemaInferenceOptions::default(),
        }
    }
}

/// Policy for selecting a TTree from each ROOT file.
#[derive(Clone, Debug, Default)]
pub enum RootTreeSelection {
    /// Select the first TTree.
    #[default]
    First,
    /// Select a TTree by name.
    Named(Name),
}

/// Key identifying one TTree within a ROOT file.
#[derive(Clone, Debug)]
pub struct RootFragmentKey {
    /// Input file path.
    pub file: Arc<PathBuf>,
    /// TTree name.
    pub tree_name: Name,
}

/// Introspection metadata for one ROOT branch.
#[derive(Clone, Debug)]
pub struct RootColumnInfo {
    /// Branch name.
    pub name: Name,
    /// Rust item type reported by the reader.
    pub item_type_name: String,
    /// ROOT interpretation string.
    pub interpretation: String,
    /// Number of branch entries.
    pub entries: i64,
}

impl RootSource {
    /// Opens files matching a glob with default options.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the glob is invalid or empty, a ROOT
    /// file or tree cannot be read, or schemas are incompatible.
    pub fn open(pattern: impl AsRef<str>) -> LadduDataResult<Self> {
        Self::builder(pattern).build()
    }

    /// Creates a configurable source builder for a file glob.
    pub fn builder(pattern: impl AsRef<str>) -> RootSourceBuilder {
        RootSourceBuilder {
            pattern: pattern.as_ref().to_owned(),
            schema: None,
            options: RootReadOptions::default(),
        }
    }

    /// Returns matched files in global row order.
    pub fn files(&self) -> &[Arc<PathBuf>] {
        &self.files
    }

    /// Returns the selected TTree name.
    pub fn tree_name(&self) -> &str {
        self.tree_name.as_ref()
    }

    /// Lists TTrees in one ROOT file.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the ROOT file cannot be opened or read.
    pub fn tree_names(path: impl AsRef<Path>) -> LadduDataResult<Vec<Name>> {
        let path = path.as_ref();
        let file = froot::open(path)
            .map_err(|error| source_error("open ROOT file", path.display(), error))?;
        let mut names = Vec::new();
        for key in file.keys() {
            let key = key.map_err(|error| source_error("read ROOT key", path.display(), error))?;
            if key.class_name() == b"TTree" {
                let name = std::str::from_utf8(key.name())
                    .map_err(|error| source_error("read ROOT tree name", path.display(), error))?;
                if !names.iter().any(|other: &Name| other.as_ref() == name) {
                    names.push(Name::from(name));
                }
            }
        }
        Ok(names)
    }

    /// Lists branch metadata for a selected or first TTree.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the file or tree cannot be read, no tree
    /// exists, or branch metadata is invalid.
    pub fn columns(
        path: impl AsRef<Path>,
        tree: Option<&str>,
    ) -> LadduDataResult<Vec<RootColumnInfo>> {
        let path = path.as_ref();
        let tree_name = match tree {
            Some(name) => Name::from(name),
            None => first_tree_name(path)?,
        };
        let file = open_file(path)?;
        let tree = open_tree(&file, path, &tree_name)?;
        let mut columns = Vec::new();
        for (branch, field) in tree.branches().zip(tree.schema().fields()) {
            describe_branch(branch, field.shape(), &mut columns)?;
        }
        Ok(columns)
    }
}

/// Builder for a [`RootSource`].
pub struct RootSourceBuilder {
    pattern: String,
    schema: Option<Arc<Schema>>,
    options: RootReadOptions,
}

impl RootSourceBuilder {
    /// Supplies an explicit logical schema and disables inference.
    pub fn schema(mut self, schema: Arc<Schema>) -> Self {
        self.schema = Some(schema);
        self.options.infer_schema = false;
        self
    }

    /// Enables or disables logical schema inference.
    pub fn infer_schema(mut self, value: bool) -> Self {
        self.options.infer_schema = value;
        self
    }

    /// Selects a TTree by name.
    pub fn tree(mut self, name: impl Into<Name>) -> Self {
        self.options.tree = RootTreeSelection::Named(name.into());
        self
    }

    /// Selects the first TTree.
    pub fn first_tree(mut self) -> Self {
        self.options.tree = RootTreeSelection::First;
        self
    }

    /// Requires a physical weight column during inference.
    pub fn require_weight(mut self, value: bool) -> Self {
        self.options.schema_inference.require_weight = value;
        self
    }

    /// Chooses whether every matched file is schema-validated eagerly.
    pub fn validate_all_files(mut self, value: bool) -> Self {
        self.options.validate_all_files = value;
        self
    }

    /// Chooses whether matched paths are sorted.
    pub fn sort_glob(mut self, value: bool) -> Self {
        self.options.sort_glob = value;
        self
    }

    /// Replaces logical schema inference options.
    pub fn schema_inference(mut self, options: SchemaInferenceOptions) -> Self {
        self.options.schema_inference = options;
        self
    }

    /// Resolves files and tree, validates schema, and builds the source.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the glob is invalid or empty, files or
    /// trees cannot be read, schema inference fails, or files disagree.
    pub fn build(self) -> LadduDataResult<RootSource> {
        let RootSourceBuilder {
            pattern,
            schema: explicit_schema,
            options,
        } = self;
        let tree_selection = options.tree.clone();
        let infer_options = options.schema_inference.clone();
        let validate_options = options.schema_inference.clone();
        let SourceBuild {
            files,
            context: tree_name,
            schema,
        } = build_source(
            SourceBuildOptions {
                pattern: &pattern,
                sort: options.sort_glob,
                format: "ROOT",
                explicit_schema,
                infer_schema: options.infer_schema,
                validate_all_files: options.validate_all_files,
            },
            move |path| resolve_tree_name(path, &tree_selection),
            move |path, tree_name| {
                let columns = root_columns(path, tree_name.as_ref())?;
                Schema::infer_from_columns(
                    columns.iter().map(OwnedColumnInfo::as_column_info),
                    &infer_options,
                )
            },
            move |path, schema, tree_name| {
                validate_root_file(path, tree_name.as_ref(), schema, &validate_options)
            },
        )?;

        Ok(RootSource {
            files,
            tree_name,
            schema,
            options,
        })
    }
}

impl EventSource for RootSource {
    fn schema(&self) -> LadduDataResult<Arc<Schema>> {
        Ok(Arc::clone(&self.schema))
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            exact_len: true,
            exact_weighted_total: false,
            random_access: false,
            deterministic_partitioning: true,
            predicate_pushdown: false,
            projection_pushdown: true,
            streaming: true,
        }
    }

    fn num_events(&self) -> LadduDataResult<Option<u64>> {
        Ok(Some(self.fragments()?.iter().map(|f| f.rows).sum()))
    }

    fn batches(
        &self,
        plan: ReadPlan,
    ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
        fragmented_batches(Arc::new(self.clone()), plan)
    }
}

impl FragmentedSource for RootSource {
    type Key = RootFragmentKey;

    fn fragments(&self) -> LadduDataResult<Vec<DataFragment<Self::Key>>> {
        let mut fragments = Vec::new();
        let mut global_start = 0_u64;

        for path in self.files.iter() {
            let file = open_file(path)?;
            let rows = open_tree(&file, path, &self.tree_name)?.entries();

            fragments.push(DataFragment {
                key: RootFragmentKey {
                    file: Arc::clone(path),
                    tree_name: self.tree_name.clone(),
                },
                global_start,
                rows,
            });

            global_start += rows;
        }

        Ok(fragments)
    }

    fn read_fragment_range(
        &self,
        key: &Self::Key,
        local_start: usize,
        local_len: usize,
        chunk_size: Option<usize>,
    ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
        if matches!(chunk_size, Some(0)) {
            return Err(LadduDataError::InvalidArgument(
                "chunk_size must be nonzero",
            ));
        }

        Ok(Box::new(RootBatchIter::spawn(
            Arc::clone(&self.schema),
            self.options.clone(),
            key.clone(),
            local_start,
            local_len,
            chunk_size,
        )))
    }
}

struct RootBatchIter {
    rx: Receiver<LadduDataResult<EventBatch>>,
    state: RootBatchState,
}

enum RootBatchState {
    Receiving(JoinHandle<()>),
    Done,
}

impl RootBatchIter {
    fn spawn(
        schema: Arc<Schema>,
        options: RootReadOptions,
        key: RootFragmentKey,
        local_start: usize,
        local_len: usize,
        chunk_size: Option<usize>,
    ) -> Self {
        // Keep at most one decoded batch ahead of the consumer so ROOT I/O
        // cannot silently exceed the dataset's memory-derived chunk budget.
        let (tx, rx) = mpsc::sync_channel(1);

        let handle = thread::spawn(move || {
            if let Err(err) = read_root_range_and_send_batches(
                schema,
                options,
                key,
                local_start,
                local_len,
                chunk_size,
                tx.clone(),
            ) {
                let _ = tx.send(Err(err));
            }
        });

        Self {
            rx,
            state: RootBatchState::Receiving(handle),
        }
    }

    fn join_if_needed(&mut self) -> Option<LadduDataResult<EventBatch>> {
        let state = std::mem::replace(&mut self.state, RootBatchState::Done);
        match state {
            RootBatchState::Done => None,
            RootBatchState::Receiving(handle) => {
                if handle.join().is_err() {
                    Some(Err(LadduDataError::Source(
                        "ROOT reader thread panicked".into(),
                    )))
                } else {
                    None
                }
            }
        }
    }
}

impl Iterator for RootBatchIter {
    type Item = LadduDataResult<EventBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if matches!(self.state, RootBatchState::Done) {
            return None;
        }

        match self.rx.recv() {
            Ok(item) => Some(item),
            Err(_) => self.join_if_needed(),
        }
    }
}

fn read_root_range_and_send_batches(
    schema: Arc<Schema>,
    options: RootReadOptions,
    key: RootFragmentKey,
    local_start: usize,
    local_len: usize,
    chunk_size: Option<usize>,
    tx: SyncSender<LadduDataResult<EventBatch>>,
) -> LadduDataResult<()> {
    let resource = format!("{}::{}", key.file.as_ref().display(), key.tree_name);
    let file = open_file(&key.file)?;
    let tree = open_tree(&file, &key.file, &key.tree_name)?;
    let plan = PhysicalSchemaPlan::for_read(&schema, &options.schema_inference.column_names);
    let end = local_start
        .checked_add(local_len)
        .ok_or_else(|| source_error("read ROOT range", &resource, "entry range overflows usize"))?;
    let size = chunk_size.unwrap_or(local_len.max(1));
    let fields = plan
        .columns()
        .iter()
        .map(|column| {
            tree.schema()
                .field_named(column.name().as_bytes())
                .map_err(|error| source_error("resolve ROOT column", &resource, error))?
                .ok_or_else(|| source_error("resolve ROOT column", &resource, column.name()))
        })
        .collect::<LadduDataResult<Vec<_>>>()?;
    if fields.is_empty() {
        if end as u64 > tree.entries() {
            return Err(source_error(
                "read ROOT range",
                &resource,
                "range exceeds tree length",
            ));
        }
        for start in (local_start..end).step_by(size) {
            let batch = EventBatch::new_with_len(
                schema.clone(),
                vec![],
                vec![],
                None,
                size.min(end - start),
            )?;
            if tx.send(Ok(batch)).is_err() {
                break;
            }
        }
        return Ok(());
    }
    // Cache baskets spanning successive chunks, particularly for small chunk sizes.
    let mut reader = tree
        .prepare_projection(&fields)
        .and_then(|projection| {
            projection.reader_with_cache(
                local_start as u64..end as u64,
                size,
                usize::MAX,
                16 * 1024 * 1024,
            )
        })
        .map_err(|error| source_error("prepare ROOT projection", &resource, error))?;
    for batch in reader.batches() {
        let batch = batch.map_err(|error| source_error("read ROOT batch", &resource, error))?;
        let decoded = decode_batch(&batch, Arc::clone(&schema), &plan, &resource)?;
        if tx.send(Ok(decoded)).is_err() {
            break;
        }
    }
    Ok(())
}

fn decode_batch(
    batch: &froot::EventBatch,
    schema: Arc<Schema>,
    plan: &PhysicalSchemaPlan,
    resource: &str,
) -> LadduDataResult<EventBatch> {
    let mut vectors = vec![vec![RealVec4::new(0., 0., 0., 0.); batch.len()]; schema.n_p4s()];
    let mut scalars = Vec::with_capacity(schema.n_scalars());
    let mut columns = Vec::with_capacity(schema.columns().len());
    let mut weights = None;
    for (column, field) in plan.columns().iter().zip(batch.schema().fields()) {
        let values = batch
            .column(&field)
            .and_then(|c| c.as_primitive())
            .map_err(|error| {
                source_error(
                    "read ROOT column",
                    format!("{resource}::{}", column.name()),
                    error,
                )
            })?;
        let invalid = || {
            source_error(
                "read ROOT column",
                format!("{resource}::{}", column.name()),
                format!("unexpected type {:?}", values.kind()),
            )
        };
        if let PhysicalColumnRole::Column { dtype, .. } = column.role() {
            columns.push(match (dtype, values) {
                (ColumnDType::I8, PrimitiveSlice::I8(v)) => Column::I8(Arc::from(v)),
                (ColumnDType::U8, PrimitiveSlice::U8(v)) => Column::U8(Arc::from(v)),
                (ColumnDType::I16, PrimitiveSlice::I16(v)) => Column::I16(Arc::from(v)),
                (ColumnDType::U16, PrimitiveSlice::U16(v)) => Column::U16(Arc::from(v)),
                (ColumnDType::I32, PrimitiveSlice::I32(v)) => Column::I32(Arc::from(v)),
                (ColumnDType::U32, PrimitiveSlice::U32(v)) => Column::U32(Arc::from(v)),
                (ColumnDType::I64, PrimitiveSlice::I64(v)) => Column::I64(Arc::from(v)),
                (ColumnDType::U64, PrimitiveSlice::U64(v)) => Column::U64(Arc::from(v)),
                _ => return Err(invalid()),
            });
            continue;
        }
        if let PhysicalColumnRole::P4 { index, component } = column.role() {
            let set = |(p, value): (&mut RealVec4, f64)| match component {
                0 => p.e = value,
                1 => p.px = value,
                2 => p.py = value,
                3 => p.pz = value,
                _ => unreachable!("four-vector component"),
            };
            let dst = vectors[index].iter_mut();
            match values {
                PrimitiveSlice::F64(v) => dst.zip(v.iter().copied()).for_each(set),
                PrimitiveSlice::F32(v) => dst.zip(v.iter().copied().map(f64::from)).for_each(set),
                _ => return Err(invalid()),
            }
        } else {
            let values = match values {
                PrimitiveSlice::F64(v) => Arc::from(v),
                PrimitiveSlice::F32(v) => v.iter().copied().map(f64::from).collect(),
                _ => return Err(invalid()),
            };
            if matches!(column.role(), PhysicalColumnRole::Weight) {
                weights = Some(values);
            } else {
                scalars.push(values);
            }
        }
    }
    EventBatch::new_with_columns_and_len(
        schema,
        vectors.into_iter().map(Arc::from).collect(),
        scalars,
        columns,
        weights,
        batch.len(),
    )
}

fn open_file(path: &Path) -> LadduDataResult<froot::RootFile<froot::io::FileSource>> {
    froot::open(path).map_err(|error| source_error("open ROOT file", path.display(), error))
}

fn open_tree<'a>(
    file: &'a froot::RootFile<froot::io::FileSource>,
    path: &Path,
    name: &str,
) -> LadduDataResult<froot::TTree<'a, froot::io::FileSource>> {
    file.tree(name).map_err(|error| {
        source_error(
            "read ROOT tree",
            format!("{}::{name}", path.display()),
            error,
        )
    })
}

fn describe_branch(
    branch: froot::BranchInfo<'_>,
    shape: Option<Shape>,
    columns: &mut Vec<RootColumnInfo>,
) -> LadduDataResult<()> {
    let name = std::str::from_utf8(branch.name())
        .map_err(|e| source_error("read ROOT branch name", "TTree", e))?;
    let (item, interpretation) = match branch.primitive() {
        Some(PrimitiveType::I8) => ("int8_t", "i8"),
        Some(PrimitiveType::U8) => ("uint8_t", "u8"),
        Some(PrimitiveType::I16) => ("int16_t", "i16"),
        Some(PrimitiveType::U16) => ("uint16_t", "u16"),
        Some(PrimitiveType::I32) => ("int32_t", "i32"),
        Some(PrimitiveType::U32) => ("uint32_t", "u32"),
        Some(PrimitiveType::I64) => ("int64_t", "i64"),
        Some(PrimitiveType::U64) => ("uint64_t", "u64"),
        Some(PrimitiveType::F32) => ("float", "f32"),
        Some(PrimitiveType::F64) => ("double", "f64"),
        Some(PrimitiveType::Bool) => ("bool", "bool"),
        None => (
            std::str::from_utf8(branch.object_class().unwrap_or(branch.branch_class()))
                .unwrap_or("unknown"),
            "unknown",
        ),
    };
    columns.push(RootColumnInfo {
        name: Name::from(name),
        item_type_name: item.to_owned(),
        interpretation: match shape {
            Some(Shape::Sequence | Shape::FixedArray(_)) => format!("{interpretation}[]"),
            _ => interpretation.to_owned(),
        },
        entries: i64::try_from(branch.entries())
            .map_err(|e| source_error("read ROOT entry count", name, e))?,
    });
    for child in branch.children() {
        describe_branch(child, None, columns)?;
    }
    Ok(())
}

struct OwnedColumnInfo {
    name: Name,
    dtype: ColumnType,
}

impl OwnedColumnInfo {
    fn as_column_info(&self) -> ColumnInfo<'_> {
        ColumnInfo {
            name: self.name.as_ref(),
            dtype: self.dtype,
        }
    }
}

fn root_columns(path: &Path, tree_name: &str) -> LadduDataResult<Vec<OwnedColumnInfo>> {
    let file = open_file(path)?;
    let tree = open_tree(&file, path, tree_name)?;
    tree.schema()
        .fields()
        .map(|field| {
            let name = std::str::from_utf8(field.name())
                .map_err(|error| source_error("read ROOT branch name", path.display(), error))?;
            let dtype = match field.shape() {
                Some(Shape::Primitive(PrimitiveType::I8)) => ColumnType::Integer(ColumnDType::I8),
                Some(Shape::Primitive(PrimitiveType::U8)) => ColumnType::Integer(ColumnDType::U8),
                Some(Shape::Primitive(PrimitiveType::I16)) => ColumnType::Integer(ColumnDType::I16),
                Some(Shape::Primitive(PrimitiveType::U16)) => ColumnType::Integer(ColumnDType::U16),
                Some(Shape::Primitive(PrimitiveType::I32)) => ColumnType::Integer(ColumnDType::I32),
                Some(Shape::Primitive(PrimitiveType::U32)) => ColumnType::Integer(ColumnDType::U32),
                Some(Shape::Primitive(PrimitiveType::I64)) => ColumnType::Integer(ColumnDType::I64),
                Some(Shape::Primitive(PrimitiveType::U64)) => ColumnType::Integer(ColumnDType::U64),
                Some(Shape::Primitive(PrimitiveType::F32)) => ColumnType::F32,
                Some(Shape::Primitive(PrimitiveType::F64)) => ColumnType::F64,
                _ => ColumnType::Other,
            };
            Ok(OwnedColumnInfo {
                name: Name::from(name),
                dtype,
            })
        })
        .collect()
}

fn validate_root_file(
    path: &Path,
    tree_name: &str,
    schema: &Schema,
    options: &SchemaInferenceOptions,
) -> LadduDataResult<()> {
    let columns = root_columns(path, tree_name)?;

    schema.validate_required_columns(columns.iter().map(OwnedColumnInfo::as_column_info), options)
}

fn resolve_tree_name(path: &Path, selection: &RootTreeSelection) -> LadduDataResult<Name> {
    match selection {
        RootTreeSelection::Named(name) => {
            open_tree(&open_file(path)?, path, name)?;
            Ok(name.clone())
        }
        RootTreeSelection::First => first_tree_name(path),
    }
}

fn first_tree_name(path: &Path) -> LadduDataResult<Name> {
    RootSource::tree_names(path)?
        .into_iter()
        .next()
        .ok_or_else(|| {
            source_error(
                "resolve first ROOT tree",
                path.display(),
                "no TTree found in ROOT file",
            )
        })
}

/// Event sink that writes a ROOT TTree on a background thread.
pub struct RootSink {
    output: OutputPath,
    options: RootWriteOptions,
    resolved_path: Option<PathBuf>,
    event_schema: Option<Arc<Schema>>,
    sender: Option<SyncSender<WriteMessage>>,
    writer_thread: Option<JoinHandle<LadduDataResult<()>>>,
    state: SinkState,
}

/// ROOT tree and physical schema write options.
#[derive(Clone, Debug)]
pub struct RootWriteOptions {
    /// Output TTree name.
    pub tree_name: Name,
    /// Physical schema write options.
    pub schema_write: SchemaWriteOptions,
}

impl Default for RootWriteOptions {
    fn default() -> Self {
        Self {
            tree_name: Name::from("tree"),
            schema_write: SchemaWriteOptions::default(),
        }
    }
}

impl RootSink {
    /// Creates a sink with default options.
    pub fn create(path: impl Into<PathBuf>) -> Self {
        Self::builder(path).build()
    }

    /// Creates a configurable sink builder.
    pub fn builder(path: impl Into<PathBuf>) -> RootSinkBuilder {
        RootSinkBuilder {
            output: OutputPath::new(path),
            options: RootWriteOptions::default(),
        }
    }

    /// Returns the concrete path after writing has begun.
    pub fn resolved_path(&self) -> Option<&Path> {
        self.resolved_path.as_deref()
    }
}

/// Builder for a [`RootSink`].
pub struct RootSinkBuilder {
    output: OutputPath,
    options: RootWriteOptions,
}

impl RootSinkBuilder {
    /// Sets the output path mode.
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.output = self.output.with_mode(mode);
        self
    }

    /// Selects single-file output.
    pub fn single_file(self) -> Self {
        self.output_mode(OutputMode::SingleFile)
    }

    /// Selects one output file per rank.
    pub fn per_rank_files(self) -> Self {
        self.output_mode(OutputMode::PerRankFiles)
    }

    /// Selects output mode from the write plan.
    pub fn auto_output(self) -> Self {
        self.output_mode(OutputMode::Auto)
    }

    /// Sets the output TTree name.
    pub fn tree(mut self, name: impl Into<Name>) -> Self {
        self.options.tree_name = name.into();
        self
    }

    /// Replaces physical schema write options.
    pub fn schema_write(mut self, options: SchemaWriteOptions) -> Self {
        self.options.schema_write = options;
        self
    }

    /// Sets physical column naming conventions.
    pub fn column_names(mut self, column_names: SchemaColumnNames) -> Self {
        self.options.schema_write.column_names = column_names;
        self
    }

    /// Sets floating-point output precision.
    pub fn precision(mut self, precision: Precision) -> Self {
        self.options.schema_write.precision = precision;
        self
    }

    /// Sets the weight-column emission policy.
    pub fn write_weight_column(mut self, value: WriteWeightColumn) -> Self {
        self.options.schema_write.write_weight_column = value;
        self
    }

    /// Builds the sink.
    pub fn build(self) -> RootSink {
        RootSink {
            output: self.output,
            options: self.options,
            resolved_path: None,
            event_schema: None,
            sender: None,
            writer_thread: None,
            state: SinkState::Idle,
        }
    }
}

impl EventSink for RootSink {
    fn begin(&mut self, schema: Arc<Schema>, plan: WritePlan) -> LadduDataResult<()> {
        schema.validate_column_names(&self.options.schema_write.column_names)?;
        match self.state {
            SinkState::Idle => {}
            SinkState::Writing => {
                return Err(LadduDataError::Sink("ROOT sink already initialized".into()));
            }
            SinkState::Failed => {
                return Err(LadduDataError::Sink(
                    "ROOT sink requires abort after failure".into(),
                ));
            }
        }

        let path = self.output.resolve(plan, "root")?;
        OutputPath::create_parent_dirs(&path)?;

        let (sender, receiver) = mpsc::sync_channel(1);
        let writer_path = path.clone();
        let options = self.options.clone();
        let writer_schema = schema.clone();
        let handle = thread::spawn(move || {
            write_root_tree(&writer_path, &options, &writer_schema, receiver)
        });

        self.resolved_path = Some(path);
        self.event_schema = Some(schema);
        self.sender = Some(sender);
        self.writer_thread = Some(handle);
        self.state = SinkState::Writing;

        Ok(())
    }

    fn write_batch(&mut self, batch: &EventBatch) -> LadduDataResult<()> {
        if !matches!(self.state, SinkState::Writing) {
            return Err(LadduDataError::Sink(
                match self.state {
                    SinkState::Idle => "ROOT sink not initialized",
                    SinkState::Failed => "ROOT sink requires abort after failure",
                    SinkState::Writing => unreachable!(),
                }
                .into(),
            ));
        }

        let event_schema = self
            .event_schema
            .as_ref()
            .ok_or_else(|| LadduDataError::Sink("ROOT sink not initialized".into()))?;

        if event_schema.as_ref() != batch.schema().as_ref() {
            return Err(LadduDataError::Sink(
                "batch schema does not match ROOT sink schema".into(),
            ));
        }

        if self
            .sender
            .as_ref()
            .expect("active ROOT writer")
            .send(WriteMessage::Batch(batch.clone()))
            .is_err()
        {
            self.state = SinkState::Failed;
            self.join_writer()?;
            return Err(LadduDataError::Sink("ROOT writer disconnected".into()));
        }
        Ok(())
    }

    fn finish(&mut self) -> LadduDataResult<()> {
        if matches!(self.state, SinkState::Idle) {
            return Ok(());
        }
        if matches!(self.state, SinkState::Failed) {
            return Err(LadduDataError::Sink(
                "ROOT sink requires abort after failure".into(),
            ));
        }

        let sender = self.sender.take().expect("active ROOT writer");
        let _ = sender.send(WriteMessage::Finish);
        if let Err(error) = self.join_writer() {
            self.state = SinkState::Failed;
            return Err(error);
        }
        self.event_schema = None;
        self.state = SinkState::Idle;
        Ok(())
    }

    fn abort(&mut self) -> LadduDataResult<()> {
        // Only an explicit finish publishes the staged file.
        self.sender.take();
        self.event_schema = None;
        self.state = SinkState::Idle;
        self.join_writer()
    }
}

impl RootSink {
    fn join_writer(&mut self) -> LadduDataResult<()> {
        if let Some(handle) = self.writer_thread.take() {
            handle
                .join()
                .map_err(|_| LadduDataError::Sink("ROOT writer thread panicked".into()))??;
        }
        Ok(())
    }
}

impl Drop for RootSink {
    fn drop(&mut self) {
        let _ = self.abort();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::data::{Dataset, EventBatchBuilder};

    fn temp_path(ext: &str) -> PathBuf {
        static NEXT_TEMP_FILE_ID: AtomicU64 = AtomicU64::new(0);

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = NEXT_TEMP_FILE_ID.fetch_add(1, Ordering::Relaxed);

        std::env::temp_dir().join(format!(
            "laddu-root-test-{}-{nanos}-{id}.{ext}",
            std::process::id()
        ))
    }

    fn v(x: f64) -> RealVec4 {
        RealVec4 {
            e: x + 0.3,
            px: x,
            py: x + 0.1,
            pz: x + 0.2,
        }
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(["p"], ["mass"], true).unwrap())
    }

    fn batch() -> EventBatch {
        let schema = schema();
        let mut builder = EventBatchBuilder::new(schema);

        for i in 0..4 {
            builder
                .push_weighted([v(i as f64)], [100.0 + i as f64], 10.0 + i as f64)
                .unwrap();
        }

        builder.finish().unwrap()
    }

    #[test]
    fn root_sink_and_source_roundtrip_named_tree_with_f32_precision() {
        let path = temp_path("root");
        let batch = batch();

        let mut sink = RootSink::builder(path.clone())
            .tree("events")
            .precision(Precision::F32)
            .build();

        sink.begin(Arc::clone(batch.schema()), WritePlan::default())
            .unwrap();
        sink.write_batch(&batch).unwrap();
        sink.finish().unwrap();

        let tree_names = RootSource::tree_names(&path).unwrap();
        assert!(tree_names.iter().any(|name| name.as_ref() == "events"));

        let columns = RootSource::columns(&path, Some("events")).unwrap();
        let names = columns
            .iter()
            .map(|col| col.name.to_string())
            .collect::<Vec<_>>();

        for expected in ["p_e", "p_px", "p_py", "p_pz", "mass", "weight"] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected}"
            );
        }

        let source = RootSource::builder(path.to_str().unwrap())
            .tree("events")
            .build()
            .unwrap();

        assert_eq!(source.tree_name(), "events");
        assert_eq!(source.num_events().unwrap(), Some(4));

        let read_batches: Vec<EventBatch> = source
            .batches(ReadPlan {
                chunk_size: Some(2),
                #[cfg(feature = "mpi")]
                distribution: Default::default(),
            })
            .unwrap()
            .map(Result::unwrap)
            .collect();

        assert_eq!(
            read_batches.iter().map(EventBatch::len).collect::<Vec<_>>(),
            vec![2, 2]
        );

        let read = EventBatch::concat(&read_batches).unwrap();

        assert_eq!(read.scalar_column(0), &[100.0, 101.0, 102.0, 103.0]);
        assert_eq!(read.weights_column().unwrap(), &[10.0, 11.0, 12.0, 13.0]);
        assert!((read.p4_at(0, 2).e - 2.3).abs() < 1.0e-6);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_source_infers_first_tree_when_no_tree_is_named() {
        let path = temp_path("root");
        let batch = batch();

        let mut sink = RootSink::builder(path.clone()).tree("first_tree").build();

        sink.begin(Arc::clone(batch.schema()), WritePlan::default())
            .unwrap();
        sink.write_batch(&batch).unwrap();
        sink.finish().unwrap();

        let source = RootSource::builder(path.to_str().unwrap())
            .first_tree()
            .build()
            .unwrap();

        assert_eq!(source.tree_name(), "first_tree");

        let read = EventBatch::concat(
            &source
                .batches(ReadPlan::default())
                .unwrap()
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        assert_eq!(read.scalar_column(0), &[100.0, 101.0, 102.0, 103.0]);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_fragment_range_starts_inside_a_basket_and_stops_at_the_requested_entry() {
        let path = temp_path("root");
        let batch = batch();
        let mut sink = RootSink::builder(&path).build();
        sink.begin(Arc::clone(batch.schema()), WritePlan::default())
            .unwrap();
        sink.write_batch(&batch).unwrap();
        sink.write_batch(&batch).unwrap();
        sink.finish().unwrap();

        let source = RootSource::builder(path.to_str().unwrap()).build().unwrap();
        let fragment = &source.fragments().unwrap()[0];
        let chunks = source
            .read_fragment_range(&fragment.key, 2, 5, Some(3))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            chunks.iter().map(EventBatch::len).collect::<Vec<_>>(),
            [3, 2]
        );
        let read = EventBatch::concat(&chunks).unwrap();
        assert_eq!(read.scalar_column(0), &[102., 103., 100., 101., 102.]);
        assert_eq!(read.weights_column().unwrap(), &[12., 13., 10., 11., 12.]);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_sink_abort_does_not_replace_existing_output() {
        let path = temp_path("root");
        std::fs::write(&path, b"original").unwrap();
        let mut sink = RootSink::create(&path);
        let batch = batch();
        sink.begin(batch.schema().clone(), WritePlan::default())
            .unwrap();
        sink.write_batch(&batch).unwrap();
        sink.abort().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_source_named_missing_tree_fails() {
        let path = temp_path("root");
        let batch = batch();

        let mut sink = RootSink::builder(path.clone()).tree("events").build();

        sink.begin(Arc::clone(batch.schema()), WritePlan::default())
            .unwrap();
        sink.write_batch(&batch).unwrap();
        sink.finish().unwrap();

        let err = RootSource::builder(path.to_str().unwrap())
            .tree("missing")
            .build()
            .unwrap_err();

        assert!(matches!(err, LadduDataError::Source(_)));

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_sink_rejects_batches_with_different_schema() {
        let path = temp_path("root");
        let batch = batch();

        let mut sink = RootSink::builder(path.clone()).tree("events").build();

        sink.begin(Arc::clone(batch.schema()), WritePlan::default())
            .unwrap();

        let other_schema = Arc::new(Schema::new(["q"], ["mass"], true).unwrap());
        let mut builder = EventBatchBuilder::new(other_schema);
        builder.push_weighted([v(1.0)], [1.0], 1.0).unwrap();
        let other = builder.finish().unwrap();

        let err = sink.write_batch(&other).unwrap_err();
        assert!(matches!(err, LadduDataError::Sink(msg) if msg.contains("schema")));

        sink.finish().unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn dataset_write_to_root_applies_dataset_transformations_before_writing() {
        let path = temp_path("root");

        let dataset = Dataset::from_batch(batch()).filter(|ev| ev.scalar(0) >= 102.0);

        let mut sink = RootSink::builder(path.clone()).tree("events").build();

        dataset.write_to(&mut sink).unwrap();

        let source = RootSource::builder(path.to_str().unwrap())
            .tree("events")
            .build()
            .unwrap();

        let read = EventBatch::concat(
            &source
                .batches(ReadPlan::default())
                .unwrap()
                .map(Result::unwrap)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        assert_eq!(read.scalar_column(0), &[102.0, 103.0]);
        assert_eq!(read.weights_column().unwrap(), &[12.0, 13.0]);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn root_batch_iter_disconnect_is_terminal_after_joining_reader() {
        let (tx, rx) = mpsc::sync_channel(1);
        drop(tx);
        let handle = thread::spawn(|| {});
        let mut iter = RootBatchIter {
            rx,
            state: RootBatchState::Receiving(handle),
        };

        assert!(iter.next().is_none());
        assert!(iter.next().is_none());
    }
}
