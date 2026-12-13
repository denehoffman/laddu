use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use crate::{
    LadduDataError, LadduDataResult,
    data::event::{Event, EventBatch, OwnedEvent},
    io::{EventSink, EventSource, ReadPlan, SourceCapabilities, WritePlan, memory::MemorySource},
    schema::Schema,
};
use laddu_memory::{MemoryBudget, MemoryDecision};
use num::complex::Complex64;

#[cfg(feature = "parallel")]
pub mod accurate;
mod execution;
mod ops;

use execution::{DatasetExecutionPlan, DatasetExecutor, visit_events};
use ops::{BootstrapGrouping, DatasetOp};
#[cfg(test)]
use ops::{poisson1_from_hash, uniform_hash_01};

static NEXT_DATASET_IDENTITY: AtomicU64 = AtomicU64::new(1);

fn next_dataset_identity() -> u64 {
    NEXT_DATASET_IDENTITY.fetch_add(1, Ordering::Relaxed)
}

/// Cached statistics for an immutable dataset view.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DatasetStats {
    events: u64,
    sum_weights: f64,
    sum_squared_weights: f64,
    positive_weights: f64,
    negative_weights: f64,
}

impl DatasetStats {
    /// Returns the number of transformed events.
    pub fn events(&self) -> u64 {
        self.events
    }

    /// Returns the accurately accumulated event-weight sum.
    pub fn sum_weights(&self) -> f64 {
        self.sum_weights
    }

    /// Returns the accurately accumulated sum of squared event weights.
    pub fn sum_squared_weights(&self) -> f64 {
        self.sum_squared_weights
    }

    /// Returns the effective number of entries, when the squared-weight sum is positive.
    ///
    /// Empty, all-zero-weight, and other datasets with a non-positive squared-weight sum have
    /// no defined effective entries and return `None`.
    pub fn effective_entries(&self) -> Option<f64> {
        (self.sum_squared_weights > 0.0)
            .then(|| self.sum_weights * self.sum_weights / self.sum_squared_weights)
    }

    /// Returns the sum of positive event weights.
    pub fn positive_weights(&self) -> f64 {
        self.positive_weights
    }

    /// Returns the signed sum of negative event weights.
    pub fn negative_weights(&self) -> f64 {
        self.negative_weights
    }
}

#[derive(Default)]
struct DatasetStatsCache {
    events: Option<u64>,
    sum_weights: Option<f64>,
    sum_squared_weights: Option<f64>,
    positive_weights: Option<f64>,
    negative_weights: Option<f64>,
}

/// Lazy event dataset combining a source, read plan, and row transformations.
#[derive(Clone)]
pub struct Dataset {
    identity: u64,
    source: Arc<dyn EventSource>,
    plan: ReadPlan,
    ops: Arc<[DatasetOp]>,
    bootstrap_grouping: Option<Arc<BootstrapGrouping>>,
    cache_storage: CacheStorage,
    memory_policy: MemoryPolicy,
    memory_budget: MemoryBudget,
    last_memory_decision: Arc<Mutex<Option<MemoryDecision>>>,
    stats: Arc<Mutex<DatasetStatsCache>>,
    source_traversals: Arc<AtomicU64>,
}

/// Memory policy for compiled event-dependent model caches.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CacheStorage {
    /// Materialize all event-dependent cache values once and retain them for repeated evaluations.
    #[default]
    Resident,
    /// Retain only dataset statistics and rebuild each batch cache during every evaluation.
    Streaming,
}

/// Strategy used to trade retained memory for execution speed.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MemoryPolicy {
    /// Select the fastest supported resident or streaming strategy that fits.
    #[default]
    Fastest,
    /// Require the complete compiled event cache to remain resident.
    Resident,
    /// Retain no compiled event cache between traversals.
    Streaming,
}

impl Dataset {
    /// Creates a dataset from an event source.
    pub fn new<S>(source: S) -> Self
    where
        S: EventSource + 'static,
    {
        Self {
            identity: next_dataset_identity(),
            source: Arc::new(source),
            plan: ReadPlan::default(),
            ops: Arc::from([]),
            bootstrap_grouping: None,
            cache_storage: CacheStorage::Resident,
            memory_policy: MemoryPolicy::Fastest,
            memory_budget: MemoryBudget::Auto,
            last_memory_decision: Default::default(),
            stats: Default::default(),
            source_traversals: Default::default(),
        }
    }

    /// Creates a dataset from a shared dynamically dispatched source.
    pub fn from_arc(source: Arc<dyn EventSource>) -> Self {
        Self {
            identity: next_dataset_identity(),
            source,
            plan: ReadPlan::default(),
            ops: Arc::from([]),
            bootstrap_grouping: None,
            cache_storage: CacheStorage::Resident,
            memory_policy: MemoryPolicy::Fastest,
            memory_budget: MemoryBudget::Auto,
            last_memory_decision: Default::default(),
            stats: Default::default(),
            source_traversals: Default::default(),
        }
    }

    /// Builds a derived dataset while preserving this dataset's read and cache policy.
    ///
    /// The derived source owns its row lifetime; this method only carries over
    /// execution policy and schema-independent dataset settings.
    pub fn with_derived_source<S>(&self, source: S) -> Self
    where
        S: EventSource + 'static,
    {
        Self {
            identity: next_dataset_identity(),
            source: Arc::new(source),
            plan: self.plan,
            ops: Arc::from([]),
            bootstrap_grouping: self.bootstrap_grouping.clone(),
            cache_storage: self.cache_storage,
            memory_policy: self.memory_policy,
            memory_budget: self.memory_budget,
            last_memory_decision: Default::default(),
            stats: Default::default(),
            source_traversals: Default::default(),
        }
    }

    /// Builds an empty derived dataset with this dataset's schema and policy.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the source schema cannot be read.
    pub fn empty_derived(&self) -> LadduDataResult<Self> {
        Ok(self.with_derived_source(MemorySource::empty(self.schema()?)))
    }

    /// Creates an in-memory dataset from one batch.
    pub fn from_batch(batch: EventBatch) -> Self {
        Self::new(MemorySource::new(batch))
    }

    /// Creates an in-memory dataset from schema-compatible batches.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when batch schemas are incompatible.
    pub fn from_batches(batches: Vec<EventBatch>) -> LadduDataResult<Self> {
        Ok(Self::new(MemorySource::from_batches(batches)?))
    }

    /// Collects owned events into an in-memory dataset.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when an event does not match `schema`.
    pub fn from_events<I>(schema: Arc<Schema>, events: I) -> LadduDataResult<Self>
    where
        I: IntoIterator<Item = OwnedEvent>,
    {
        Ok(Self::new(MemorySource::from_events(schema, events)?))
    }

    /// Returns the source schema.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the underlying source cannot determine
    /// or load its schema.
    pub fn schema(&self) -> LadduDataResult<Arc<Schema>> {
        self.source.schema()
    }

    /// Materializes an exact column in this view's row order.
    ///
    /// # Errors
    /// Returns an error for an unknown column, source failure, or dtype mismatch.
    pub fn column(&self, name: &str) -> LadduDataResult<crate::columns::Column> {
        let schema = self.schema()?;
        let index = schema
            .column_index(name)
            .ok_or_else(|| LadduDataError::MissingColumn(crate::Name::from(name)))?;
        let mut values = crate::columns::ColumnBuffer::new(schema.columns()[index].1, 0);
        for batch in self.batches()? {
            values.extend(batch?.column(index))?;
        }
        Ok(values.finish())
    }

    /// Returns source planning capabilities.
    pub fn capabilities(&self) -> SourceCapabilities {
        self.source.capabilities()
    }

    /// Returns the source event count when cheaply available.
    ///
    /// # Errors
    ///
    /// Returns an error when source metadata cannot be read.
    pub fn num_events(&self) -> LadduDataResult<Option<u64>> {
        {
            let stats = self.stats.lock().unwrap_or_else(|error| error.into_inner());
            if let Some(events) = stats.events {
                return Ok(Some(events));
            }
        }

        if self
            .ops
            .iter()
            .any(|op| !matches!(op, DatasetOp::Bootstrap { .. }))
        {
            return Ok(None);
        }

        let events = self.source.num_events()?;
        if let Some(events) = events {
            self.stats
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .events = Some(events);
        }
        Ok(events)
    }

    /// Returns cached event-count and weight-sum statistics, computing them once if needed.
    ///
    /// Clones of a dataset view share this cache. Failed traversals are not cached and may be
    /// retried.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the dataset fails.
    pub fn stats(&self) -> LadduDataResult<DatasetStats> {
        {
            let cache = self.stats.lock().unwrap_or_else(|error| error.into_inner());
            if let (
                Some(events),
                Some(sum_weights),
                Some(sum_squared_weights),
                Some(positive_weights),
                Some(negative_weights),
            ) = (
                cache.events,
                cache.sum_weights,
                cache.sum_squared_weights,
                cache.positive_weights,
                cache.negative_weights,
            ) {
                return Ok(DatasetStats {
                    events,
                    sum_weights,
                    sum_squared_weights,
                    positive_weights,
                    negative_weights,
                });
            }
        }

        let mut executor = self.executor_with_plan(self.plan)?;
        for batch in &mut executor {
            batch?;
        }

        Ok(executor.stats())
    }

    /// Returns the current read plan.
    pub fn read_plan(&self) -> ReadPlan {
        self.plan
    }

    /// Returns the compiled-cache memory policy.
    pub fn cache_storage(&self) -> CacheStorage {
        self.cache_storage
    }

    /// Returns the memory-first cache selection policy.
    pub fn memory_policy(&self) -> MemoryPolicy {
        self.memory_policy
    }

    /// Returns the dataset's host-memory budget.
    pub fn memory_budget(&self) -> MemoryBudget {
        self.memory_budget
    }

    /// Returns the most recent memory-derived read decision.
    pub fn last_memory_decision(&self) -> Option<MemoryDecision> {
        self.last_memory_decision
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    /// Returns the number of transformed source iterators opened by this dataset view.
    pub fn source_traversals(&self) -> u64 {
        self.source_traversals.load(Ordering::Relaxed)
    }

    /// Returns the immutable identity of this dataset view.
    ///
    /// Clones retain identity, while row, weight, and source transformations
    /// create a new identity. This is intended for execution-scoped caches.
    #[doc(hidden)]
    pub fn identity(&self) -> u64 {
        self.identity
    }

    /// Returns this dataset with a host-memory budget.
    pub fn with_memory_budget(mut self, budget: MemoryBudget) -> Self {
        self.memory_budget = budget;
        self
    }

    /// Select the fastest strategy allowed by the active memory budget.
    pub fn fastest(mut self) -> Self {
        self.memory_policy = MemoryPolicy::Fastest;
        self.cache_storage = CacheStorage::Resident;
        self
    }

    /// Retain compiled event-dependent values for every local event.
    ///
    /// This strict policy is intended for repeatedly evaluating a likelihood
    /// and returns an error if the resident cache cannot fit. [`Dataset::fastest`]
    /// is the default.
    pub fn resident(mut self) -> Self {
        self.memory_policy = MemoryPolicy::Resident;
        self.cache_storage = CacheStorage::Resident;
        self
    }

    /// Re-read the source and rebuild one batch cache during each parameter evaluation.
    ///
    /// Only fixed dataset statistics are retained. This minimizes memory use but requires a
    /// repeatable source and is expected to be slower than [`Dataset::resident`].
    pub fn streaming(mut self) -> Self {
        self.memory_policy = MemoryPolicy::Streaming;
        self.cache_storage = CacheStorage::Streaming;
        self
    }

    /// Returns this dataset with a low-level nonzero maximum event count.
    ///
    /// Prefer [`Dataset::with_memory_budget`] for portable application code.
    /// This explicit read-plan override remains available for source debugging
    /// and reproducibility and is always capped by execution memory planning.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError::InvalidArgument`] when `chunk_size` is zero.
    pub fn chunked(mut self, chunk_size: usize) -> LadduDataResult<Self> {
        if chunk_size == 0 {
            return Err(LadduDataError::InvalidArgument(
                "chunk_size must be nonzero",
            ));
        }
        self.plan.chunk_size = Some(chunk_size);
        Ok(self)
    }

    /// Returns this dataset with source-native batch sizes.
    pub fn unchunked(mut self) -> Self {
        self.plan.chunk_size = None;
        self
    }

    /// Lazily retains events satisfying `f`.
    pub fn filter<F>(self, f: F) -> Self
    where
        F: Fn(Event<'_>) -> bool + Send + Sync + 'static,
    {
        self.push_op(DatasetOp::Filter(Arc::new(f)))
    }

    /// Lazily retains a deterministic fraction of events.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError::InvalidArgument`] when `fraction` is outside
    /// `[0, 1]` or is NaN.
    pub fn subsample(self, fraction: f64, seed: u64) -> LadduDataResult<Self> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(LadduDataError::InvalidArgument(
                "fraction must be in [0, 1]",
            ));
        }

        Ok(self.push_op(DatasetOp::Subsample { fraction, seed }))
    }

    /// Selects exact integer columns whose equal tuples share a bootstrap multiplier.
    ///
    /// The namespace separates independent samples while keeping group draws stable
    /// across filters, row order, batch boundaries, models and likelihood term order.
    /// This configures future bootstraps; it does not reweight the central dataset.
    /// Existing bootstrap operations retain their original grouping configuration.
    ///
    /// # Errors
    /// Returns an error for an empty/repeated group list or missing integer column.
    pub fn with_bootstrap_groups(
        mut self,
        columns: Vec<String>,
        namespace: String,
    ) -> LadduDataResult<Self> {
        if columns.is_empty()
            || columns
                .iter()
                .enumerate()
                .any(|(i, name)| columns[..i].contains(name))
        {
            return Err(LadduDataError::InvalidArgument(
                "bootstrap group columns must be nonempty and unique",
            ));
        }
        let schema = self.schema()?;
        for name in &columns {
            if schema.column_index(name).is_none() {
                return Err(LadduDataError::MissingColumn(crate::Name::from(
                    name.as_str(),
                )));
            }
        }
        self.bootstrap_grouping = Some(Arc::new(BootstrapGrouping {
            columns: columns.into(),
            namespace,
        }));
        self.identity = next_dataset_identity();
        Ok(self)
    }

    /// Whether bootstraps use explicit group namespaces rather than likelihood term offsets.
    pub fn has_bootstrap_groups(&self) -> bool {
        self.bootstrap_grouping.is_some()
    }

    /// Versioned replay checksums for the sampling configuration, ordered rows and weights.
    /// Read through the same view as bootstrap so filtered rows retain their original keys.
    #[doc(hidden)]
    pub fn bootstrap_fingerprint(&self) -> LadduDataResult<[u64; 3]> {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        fn feed(hash: &mut u64, bytes: &[u8]) {
            for byte in bytes {
                *hash = (*hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        fn name(hash: &mut u64, text: &str) {
            feed(hash, &(text.len() as u64).to_le_bytes());
            feed(hash, text.as_bytes());
        }

        let schema = self.schema()?;
        let mut sampling = OFFSET;
        name(&mut sampling, "laddu-poisson-v1");
        if let Some(groups) = &self.bootstrap_grouping {
            name(&mut sampling, &groups.namespace);
            for column in groups.columns.iter() {
                name(&mut sampling, column);
            }
        }
        let mut rows = OFFSET;
        for names in [schema.p4s(), schema.scalars()] {
            feed(&mut rows, &(names.len() as u64).to_le_bytes());
            for column in names {
                name(&mut rows, column);
            }
        }
        feed(&mut rows, &(schema.n_columns() as u64).to_le_bytes());
        for (column, _) in schema.columns() {
            name(&mut rows, column);
        }
        let mut weights = OFFSET;
        visit_events(
            self,
            DatasetExecutionPlan::resolve(self, self.plan)?,
            |event, id| {
                let key = match &self.bootstrap_grouping {
                    Some(groups) => groups.key(event.batch, event.row)?,
                    None => id,
                };
                feed(&mut rows, &key.to_le_bytes());
                for index in 0..schema.n_p4s() {
                    let p = event.p4(index);
                    for value in [p.e, p.px, p.py, p.pz] {
                        feed(&mut rows, &value.to_le_bytes());
                    }
                }
                for index in 0..schema.n_scalars() {
                    feed(&mut rows, &event.scalar(index).to_le_bytes());
                }
                for index in 0..schema.n_columns() {
                    let value = ops::exact_integer(event.batch.column(index).at(event.row));
                    feed(&mut rows, &value.to_le_bytes());
                }
                feed(&mut weights, &event.weight().to_le_bytes());
                Ok(())
            },
        )?;
        Ok([sampling, rows, weights])
    }

    /// Applies deterministic Poisson bootstrap multiplicities to event weights.
    pub fn bootstrap(self, seed: u64) -> Self {
        let grouping = self.bootstrap_grouping.clone();
        self.push_op(DatasetOp::Bootstrap { seed, grouping })
    }

    /// Visits each transformed event.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn for_each_event<F>(&self, mut f: F) -> LadduDataResult<()>
    where
        F: FnMut(Event<'_>),
    {
        self.try_for_each_event(|ev| {
            f(ev);
            Ok(())
        })
    }

    /// Visits each transformed event and stops at the first error.
    ///
    /// # Errors
    ///
    /// Returns the first [`LadduDataError`] produced by the source,
    /// transformations, or callback.
    pub fn try_for_each_event<F>(&self, mut f: F) -> LadduDataResult<()>
    where
        F: FnMut(Event<'_>) -> LadduDataResult<()>,
    {
        visit_events(
            self,
            DatasetExecutionPlan::resolve(self, self.plan)?,
            |event, _| f(event),
        )
    }

    /// Fallibly maps transformed events into a vector.
    ///
    /// # Errors
    ///
    /// Returns the first [`LadduDataError`] produced while reading,
    /// transforming, or mapping an event.
    pub fn try_map_events<T, F>(&self, mut f: F) -> LadduDataResult<Vec<T>>
    where
        F: FnMut(Event<'_>) -> LadduDataResult<T>,
    {
        let mut out = Vec::new();
        self.try_for_each_event(|ev| {
            out.push(f(ev)?);
            Ok(())
        })?;

        Ok(out)
    }

    /// Maps transformed events into a vector.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn map_events<T, F>(&self, mut f: F) -> LadduDataResult<Vec<T>>
    where
        F: FnMut(Event<'_>) -> T,
    {
        let mut out = Vec::new();
        self.try_for_each_event(|ev| {
            out.push(f(ev));
            Ok(())
        })?;

        Ok(out)
    }

    /// Fallibly folds transformed events into an owned accumulator.
    ///
    /// # Errors
    ///
    /// Returns the first [`LadduDataError`] produced while reading,
    /// transforming, or folding an event.
    pub fn try_fold_events<T, F>(&self, init: T, mut f: F) -> LadduDataResult<T>
    where
        F: FnMut(T, Event<'_>) -> LadduDataResult<T>,
    {
        let mut acc = Some(init);

        self.try_for_each_event(|ev| {
            let current = acc.take().ok_or_else(|| {
                LadduDataError::Source("dataset fold accumulator was consumed".into())
            })?;
            acc = Some(f(current, ev)?);
            Ok(())
        })?;

        acc.ok_or_else(|| LadduDataError::Source("dataset fold produced no accumulator".into()))
    }

    /// Folds transformed events into an owned accumulator.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn fold_events<T, F>(&self, init: T, mut f: F) -> LadduDataResult<T>
    where
        F: FnMut(T, Event<'_>) -> T,
    {
        self.try_fold_events(init, |acc, ev| Ok(f(acc, ev)))
    }

    /// Fallibly folds transformed event batches into an owned accumulator.
    ///
    /// The callback receives each batch in source order and may stop the
    /// traversal by returning a data error.
    ///
    /// # Errors
    ///
    /// Returns the first source or callback error.
    pub fn try_fold_batches<T, F>(&self, init: T, mut f: F) -> LadduDataResult<T>
    where
        F: FnMut(T, EventBatch) -> LadduDataResult<T>,
    {
        let mut acc = init;
        for batch in self.batches()? {
            acc = f(acc, batch?)?;
        }
        Ok(acc)
    }

    /// Fallibly updates a mutable accumulator for every transformed event.
    ///
    /// # Errors
    ///
    /// Returns the first [`LadduDataError`] produced while reading,
    /// transforming, or accumulating an event.
    pub fn try_accumulate_events<T, F>(&self, mut acc: T, mut f: F) -> LadduDataResult<T>
    where
        F: FnMut(&mut T, Event<'_>) -> LadduDataResult<()>,
    {
        self.try_for_each_event(|ev| f(&mut acc, ev))?;
        Ok(acc)
    }

    /// Updates a mutable accumulator for every transformed event.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn accumulate_events<T, F>(&self, acc: T, mut f: F) -> LadduDataResult<T>
    where
        F: FnMut(&mut T, Event<'_>),
    {
        self.try_accumulate_events(acc, |acc, ev| {
            f(acc, ev);
            Ok(())
        })
    }

    /// Sums effective event weights.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn sum_weights(&self) -> LadduDataResult<f64> {
        Ok(self.stats()?.sum_weights())
    }

    /// Sums `weight * f(event)` over transformed events.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn weighted_sum<F>(&self, mut f: F) -> LadduDataResult<f64>
    where
        F: FnMut(Event<'_>) -> f64,
    {
        self.fold_events(0.0, |sum, ev| sum + ev.weight() * f(ev))
    }

    /// Sums complex `weight * f(event)` contributions.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming the source
    /// fails.
    pub fn weighted_complex_sum<F>(&self, mut f: F) -> LadduDataResult<Complex64>
    where
        F: FnMut(Event<'_>) -> Complex64,
    {
        self.fold_events(0.0.into(), |sum, ev| sum + ev.weight() * f(ev))
    }

    /// Opens an iterator of fully transformed event batches.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the underlying source cannot initialize
    /// a batch stream for the current plan.
    pub fn batches(
        &self,
    ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
        self.stream_with_plan(self.plan)
    }

    #[doc(hidden)]
    /// Opens the shared transformed batch stream using an explicit read plan.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when the underlying source cannot initialize
    /// the requested batch stream.
    pub fn stream_with_plan(
        &self,
        plan: ReadPlan,
    ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
        Ok(Box::new(self.executor_with_plan(plan)?))
    }

    #[doc(hidden)]
    /// Compatibility alias for the shared transformed batch stream.
    pub fn batches_with_plan(
        &self,
        plan: ReadPlan,
    ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
        self.stream_with_plan(plan)
    }

    fn executor_with_plan(&self, plan: ReadPlan) -> LadduDataResult<DatasetExecutor> {
        DatasetExecutor::new(self, DatasetExecutionPlan::resolve(self, plan)?)
    }

    /// Visits each transformed batch and stops at the first error.
    ///
    /// # Errors
    ///
    /// Returns the first [`LadduDataError`] produced by the source,
    /// transformations, or callback.
    pub fn try_for_each_batch<F>(&self, mut f: F) -> LadduDataResult<()>
    where
        F: FnMut(EventBatch) -> LadduDataResult<()>,
    {
        for batch in self.batches()? {
            f(batch?)?;
        }

        Ok(())
    }

    /// Maps transformed batches into a vector.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading or transforming a batch fails.
    pub fn map_batches<T, F>(&self, mut f: F) -> LadduDataResult<Vec<T>>
    where
        F: FnMut(EventBatch) -> T,
    {
        let mut out = Vec::new();

        self.try_for_each_batch(|batch| {
            out.push(f(batch));
            Ok(())
        })?;

        Ok(out)
    }

    /// Streams the transformed dataset into an event sink.
    ///
    /// # Errors
    ///
    /// Returns [`LadduDataError`] when reading, transforming, or writing a
    /// batch fails, or the sink cannot begin or finish the stream.
    pub fn write_to<S: EventSink>(&self, sink: &mut S) -> LadduDataResult<()> {
        sink.begin(self.schema()?, WritePlan::from(self.plan))?;

        let result = (|| {
            for batch in self.batches()? {
                sink.write_batch(&batch?)?;
            }

            sink.finish()
        })();

        if result.is_err() {
            // Preserve the operation error; abort is best-effort cleanup and
            // may itself report a backend failure.
            let _ = sink.abort();
        }

        result
    }

    fn push_op(self, op: DatasetOp) -> Self {
        let preserved_events = if matches!(&op, DatasetOp::Bootstrap { .. }) {
            self.num_events().ok().flatten()
        } else {
            None
        };
        let mut ops = self.ops.to_vec();
        ops.push(op);

        Self {
            identity: next_dataset_identity(),
            source: self.source,
            plan: self.plan,
            ops: ops.into(),
            bootstrap_grouping: self.bootstrap_grouping,
            cache_storage: self.cache_storage,
            memory_policy: self.memory_policy,
            memory_budget: self.memory_budget,
            last_memory_decision: Default::default(),
            stats: Arc::new(Mutex::new(DatasetStatsCache {
                events: preserved_events,
                sum_weights: None,
                sum_squared_weights: None,
                positive_weights: None,
                negative_weights: None,
            })),
            source_traversals: Default::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ops::materialize_batch;
    use super::*;
    use crate::io::{EventBatchIter, EventSource, ReadPlan, memory::MemorySink};
    use laddu_physics::vectors::RealVec4;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct CountingSource {
        batch: EventBatch,
        reads: Arc<AtomicUsize>,
    }

    impl EventSource for CountingSource {
        fn schema(&self) -> LadduDataResult<Arc<Schema>> {
            Ok(Arc::clone(self.batch.schema()))
        }

        fn batches(
            &self,
            _plan: ReadPlan,
        ) -> LadduDataResult<Box<dyn Iterator<Item = LadduDataResult<EventBatch>> + Send>> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(std::iter::once(Ok(self.batch.clone()))))
        }
    }

    #[derive(Clone)]
    struct ErrorSource {
        schema: Arc<Schema>,
        items: Arc<[LadduDataResult<EventBatch>]>,
    }

    impl EventSource for ErrorSource {
        fn schema(&self) -> LadduDataResult<Arc<Schema>> {
            Ok(Arc::clone(&self.schema))
        }

        fn batches(&self, _plan: ReadPlan) -> LadduDataResult<EventBatchIter> {
            let items = Arc::clone(&self.items);
            Ok(Box::new(
                (0..items.len()).map(move |index| items[index].clone()),
            ))
        }
    }

    fn v(x: f64) -> RealVec4 {
        RealVec4 {
            e: x + 0.3,
            px: x,
            py: x + 0.1,
            pz: x + 0.2,
        }
    }

    fn schema_with_weight() -> Arc<Schema> {
        Arc::new(Schema::new(["p"], ["x"], true).unwrap())
    }

    fn schema_without_weight() -> Arc<Schema> {
        Arc::new(Schema::new(["p"], ["x"], false).unwrap())
    }

    fn weighted_batch(start: usize, len: usize) -> EventBatch {
        let schema = schema_with_weight();

        let events = (start..start + len)
            .map(|i| OwnedEvent::weighted(vec![v(i as f64)], vec![i as f64], 10.0 + i as f64));

        EventBatch::from_events(schema, events).unwrap()
    }

    fn unweighted_batch(start: usize, len: usize) -> EventBatch {
        let schema = schema_without_weight();

        let events =
            (start..start + len).map(|i| OwnedEvent::new(vec![v(i as f64)], vec![i as f64]));

        EventBatch::from_events(schema, events).unwrap()
    }

    fn error_source(error_after: Option<EventBatch>) -> ErrorSource {
        let schema = schema_with_weight();
        let mut items = Vec::new();
        if let Some(batch) = error_after {
            items.push(Ok(batch));
        }
        items.push(Err(LadduDataError::Unsupported("source")));
        ErrorSource {
            schema,
            items: items.into(),
        }
    }

    fn scalar_values(batch: &EventBatch) -> Vec<f64> {
        batch.scalar_column(0).to_vec()
    }

    fn stats_dataset(weights: &[f64]) -> Dataset {
        let schema = schema_with_weight();
        let events = weights.iter().enumerate().map(|(index, &weight)| {
            OwnedEvent::weighted(vec![v(index as f64)], vec![index as f64], weight)
        });
        Dataset::from_batch(EventBatch::from_events(schema, events).unwrap())
    }

    #[test]
    fn dataset_statistics_are_shared_per_view_and_invalidated_by_selection() {
        let reads = Arc::new(AtomicUsize::new(0));
        let dataset = Dataset::new(CountingSource {
            batch: weighted_batch(0, 5),
            reads: Arc::clone(&reads),
        });
        let clone = dataset.clone();

        assert_eq!(dataset.num_events().unwrap(), None);
        assert_eq!(dataset.stats().unwrap().events(), 5);
        assert_eq!(clone.sum_weights().unwrap(), 60.0);
        let stats = clone.stats().unwrap();
        assert_eq!(stats.sum_squared_weights(), 730.0);
        assert_eq!(stats.positive_weights(), 60.0);
        assert_eq!(stats.negative_weights(), 0.0);
        assert_eq!(stats.effective_entries(), Some(3600.0 / 730.0));
        assert_eq!(clone.num_events().unwrap(), Some(5));
        assert_eq!(reads.load(Ordering::Relaxed), 1);

        let bootstrapped = dataset.clone().bootstrap(7);
        assert_eq!(bootstrapped.num_events().unwrap(), Some(5));
        assert_eq!(reads.load(Ordering::Relaxed), 1);

        let filtered = dataset.filter(|event| event.scalar(0) >= 2.0);
        assert_eq!(filtered.num_events().unwrap(), None);
        assert_eq!(
            filtered.map_events(|event| event.scalar(0)).unwrap(),
            [2.0, 3.0, 4.0]
        );
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        assert_eq!(filtered.stats().unwrap().events(), 3);
        assert_eq!(reads.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn dataset_statistics_preserve_signed_and_squared_weight_diagnostics() {
        let stats = stats_dataset(&[2.0, -1.0, 3.0, -4.0]).stats().unwrap();

        assert_eq!(stats.events(), 4);
        assert_eq!(stats.sum_weights(), 0.0);
        assert_eq!(stats.sum_squared_weights(), 30.0);
        assert_eq!(stats.positive_weights(), 5.0);
        assert_eq!(stats.negative_weights(), -5.0);
        assert_eq!(stats.effective_entries(), Some(0.0));
    }

    #[test]
    fn dataset_statistics_make_effective_entries_unavailable_without_squared_weight() {
        let zero = stats_dataset(&[0.0, 0.0]).stats().unwrap();
        assert_eq!(zero.events(), 2);
        assert_eq!(zero.sum_weights(), 0.0);
        assert_eq!(zero.sum_squared_weights(), 0.0);
        assert_eq!(zero.positive_weights(), 0.0);
        assert_eq!(zero.negative_weights(), 0.0);
        assert_eq!(zero.effective_entries(), None);

        let empty = stats_dataset(&[1.0])
            .empty_derived()
            .unwrap()
            .stats()
            .unwrap();
        assert_eq!(empty.events(), 0);
        assert_eq!(empty.sum_weights(), 0.0);
        assert_eq!(empty.sum_squared_weights(), 0.0);
        assert_eq!(empty.effective_entries(), None);
    }

    #[test]
    fn dataset_statistics_match_across_resident_streaming_and_chunked_views() {
        let resident = Dataset::from_batch(weighted_batch(0, 10));
        let streaming = Dataset::new(CountingSource {
            batch: weighted_batch(0, 10),
            reads: Arc::new(AtomicUsize::new(0)),
        });
        let chunked = Dataset::from_batches(
            (0..10)
                .map(|index| weighted_batch(index, 1))
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .chunked(3)
        .unwrap();

        let expected = resident.stats().unwrap();
        assert_eq!(streaming.stats().unwrap(), expected);
        assert_eq!(chunked.stats().unwrap(), expected);
    }

    #[test]
    fn transformed_fragments_are_coalesced_to_the_read_chunk_size() {
        let fragments = (0..10)
            .map(|index| weighted_batch(index, 1))
            .collect::<Vec<_>>();
        let dataset = Dataset::from_batches(fragments)
            .unwrap()
            .filter(|_| true)
            .chunked(4)
            .unwrap();

        let batches = dataset
            .batches()
            .unwrap()
            .collect::<LadduDataResult<Vec<_>>>()
            .unwrap();
        assert_eq!(
            batches.iter().map(EventBatch::len).collect::<Vec<_>>(),
            [4, 4, 2]
        );
        assert_eq!(
            batches
                .iter()
                .flat_map(|batch| batch.scalar_column(0).iter().copied())
                .collect::<Vec<_>>(),
            (0..10).map(|value| value as f64).collect::<Vec<_>>()
        );
    }

    #[test]
    fn shared_stream_preserves_pending_batches_before_source_errors() {
        let dataset = Dataset::new(error_source(Some(weighted_batch(0, 2))))
            .chunked(4)
            .unwrap();
        let mut batches = dataset.batches().unwrap();

        assert_eq!(batches.next().unwrap().unwrap().len(), 2);
        assert!(matches!(
            batches.next().unwrap(),
            Err(LadduDataError::Unsupported("source"))
        ));
        assert!(batches.next().is_none());

        assert!(matches!(
            dataset.stats(),
            Err(LadduDataError::Unsupported("source"))
        ));
        assert_eq!(dataset.source_traversals(), 2);
    }

    #[test]
    fn event_visitors_share_the_execution_plan_without_changing_source_rows() {
        let dataset = Dataset::new(error_source(Some(weighted_batch(0, 2))))
            .chunked(4)
            .unwrap()
            .filter(|event| event.scalar(0) >= 0.0);
        let mut rows = Vec::new();

        let error = dataset
            .try_for_each_event(|event| {
                rows.push(event.row());
                Ok(())
            })
            .unwrap_err();

        assert!(matches!(error, LadduDataError::Unsupported("source")));
        assert_eq!(rows, [0, 1]);
    }

    #[test]
    fn dataset_map_fold_accumulate_complex_sum_and_error_paths_use_transformed_events() {
        let dataset =
            Dataset::from_batch(weighted_batch(0, 5)).filter(|ev| ev.scalar(0) % 2.0 == 0.0);

        let rows = dataset
            .map_events(|ev| (ev.row(), ev.scalar(0), ev.weight()))
            .unwrap();

        assert_eq!(rows, vec![(0, 0.0, 10.0), (2, 2.0, 12.0), (4, 4.0, 14.0)]);

        let folded = dataset
            .fold_events(String::new(), |mut out, ev| {
                out.push_str(&format!("{};", ev.scalar(0)));
                out
            })
            .unwrap();

        assert_eq!(folded, "0;2;4;");

        let accumulated = dataset
            .accumulate_events(Vec::<f64>::new(), |values, ev| values.push(ev.weight()))
            .unwrap();

        assert_eq!(accumulated, vec![10.0, 12.0, 14.0]);

        let weighted_sum = dataset.weighted_sum(|ev| ev.scalar(0)).unwrap();
        assert_eq!(weighted_sum, 0.0 * 10.0 + 2.0 * 12.0 + 4.0 * 14.0);

        let complex_sum = dataset
            .weighted_complex_sum(|ev| Complex64::new(ev.scalar(0), 1.0))
            .unwrap();

        assert_eq!(complex_sum.re, weighted_sum);
        assert_eq!(complex_sum.im, 10.0 + 12.0 + 14.0);

        let err = dataset
            .try_map_events(|ev| {
                if ev.scalar(0) == 2.0 {
                    Err(LadduDataError::Unsupported("stop"))
                } else {
                    Ok(ev.scalar(0))
                }
            })
            .unwrap_err();

        assert!(matches!(err, LadduDataError::Unsupported("stop")));
    }

    #[test]
    fn batch_folds_and_empty_derived_sources_preserve_schema_and_errors() {
        let dataset = Dataset::from_batches(vec![weighted_batch(0, 2), weighted_batch(2, 2)])
            .unwrap()
            .chunked(2)
            .unwrap();
        let event_count = dataset
            .try_fold_batches(0usize, |count, batch| Ok(count + batch.len()))
            .unwrap();
        assert_eq!(event_count, 4);
        let rows = dataset
            .try_fold_batches(Vec::new(), |mut rows, batch| {
                rows.extend((0..batch.len()).map(|row| batch.scalar_at(0, row)));
                Ok(rows)
            })
            .unwrap();
        assert_eq!(rows, [0.0, 1.0, 2.0, 3.0]);

        let error = dataset
            .try_fold_batches(0usize, |_count, _batch| {
                Err(LadduDataError::Unsupported("stop"))
            })
            .unwrap_err();
        assert!(matches!(error, LadduDataError::Unsupported("stop")));

        let empty = dataset.empty_derived().unwrap();
        assert_eq!(
            empty.schema().unwrap().as_ref(),
            dataset.schema().unwrap().as_ref()
        );
        assert_eq!(empty.num_events().unwrap(), Some(0));
        assert!(empty.batches().unwrap().next().is_none());
    }

    #[test]
    fn deterministic_subsample_and_bootstrap_use_global_event_ids_across_batches() {
        let seed = 0x0BAD_5EED;
        let bootstrap_seed = 0xB007_57A9;

        let dataset = Dataset::from_batches(vec![weighted_batch(0, 3), weighted_batch(3, 3)])
            .unwrap()
            .subsample(0.5, seed)
            .unwrap()
            .bootstrap(bootstrap_seed);

        let observed = dataset
            .map_events(|ev| (ev.scalar(0) as u64, ev.weight()))
            .unwrap();

        let expected: Vec<(u64, f64)> = (0_u64..6)
            .filter(|&event_id| uniform_hash_01(seed, event_id) < 0.5)
            .map(|event_id| {
                let original_weight = 10.0 + event_id as f64;
                let bootstrap_weight =
                    poisson1_from_hash(bootstrap_seed, event_id) as f64 * original_weight;
                (event_id, bootstrap_weight)
            })
            .collect();

        assert_eq!(observed, expected);
    }

    #[test]
    fn materialized_batches_store_weights_only_when_needed() {
        let unweighted = unweighted_batch(0, 4);

        let filtered = Dataset::from_batch(unweighted.clone())
            .filter(|ev| ev.scalar(0) >= 1.0)
            .subsample(1.0, 123)
            .unwrap();

        let filtered_batch = filtered.batches().unwrap().next().unwrap().unwrap();

        assert_eq!(scalar_values(&filtered_batch), vec![1.0, 2.0, 3.0]);
        assert!(filtered_batch.weights_column().is_none());

        let bootstrapped = Dataset::from_batch(unweighted).bootstrap(999);
        let bootstrapped_batch = bootstrapped.batches().unwrap().next().unwrap().unwrap();

        assert!(bootstrapped_batch.weights_column().is_some());

        let source = weighted_batch(0, 2);
        let empty_weighted =
            materialize_batch(&source, &[DatasetOp::Filter(Arc::new(|_| false))], 0).unwrap();
        assert!(empty_weighted.is_empty());
        assert_eq!(empty_weighted.weights_column(), Some([].as_slice()));
    }

    #[test]
    fn write_to_memory_sink_captures_transformed_dataset() {
        let dataset = Dataset::from_batch(weighted_batch(0, 5)).filter(|ev| ev.scalar(0) >= 2.0);

        let mut sink = MemorySink::new();
        dataset.write_to(&mut sink).unwrap();

        let captured = sink.into_batch().unwrap();

        assert_eq!(scalar_values(&captured), vec![2.0, 3.0, 4.0]);
        assert_eq!(captured.weights_column().unwrap(), &[12.0, 13.0, 14.0]);
    }

    #[test]
    fn immutable_dataset_identity_tracks_semantic_views() {
        let dataset = Dataset::from_batch(weighted_batch(0, 3));
        assert_eq!(dataset.identity(), dataset.clone().identity());
        assert_eq!(dataset.identity(), dataset.clone().streaming().identity());
        assert_ne!(
            dataset.identity(),
            dataset.clone().subsample(1.0, 7).unwrap().identity()
        );
        assert_ne!(dataset.identity(), dataset.clone().bootstrap(7).identity());
        assert_ne!(
            dataset.identity(),
            dataset.clone().filter(|_| true).identity()
        );
    }

    trait TestWeights {
        fn test_weights(&self) -> LadduDataResult<Vec<f64>>;
    }
    impl TestWeights for Dataset {
        fn test_weights(&self) -> LadduDataResult<Vec<f64>> {
            let mut weights = Vec::new();
            self.for_each_event(|event| weights.push(event.weight()))?;
            Ok(weights)
        }
    }

    fn grouped_batch(runs: &[u32], events: &[u64], weights: &[f64]) -> EventBatch {
        use crate::columns::{Column, ColumnDType};
        let schema = Arc::new(
            Schema::new(Vec::<&str>::new(), Vec::<&str>::new(), true)
                .unwrap()
                .with_columns([("run", ColumnDType::U32), ("event", ColumnDType::U64)])
                .unwrap(),
        );
        EventBatch::new_with_columns(
            schema,
            vec![],
            vec![],
            vec![Column::U32(Arc::from(runs)), Column::U64(Arc::from(events))],
            Some(Arc::from(weights)),
        )
        .unwrap()
    }

    #[test]
    fn grouped_bootstrap_pairs_hypotheses_across_batches_filters_and_row_order() {
        let big = 1_u64 << 54;
        let first = grouped_batch(&[1, 1, 2], &[big, big, big], &[1.0, -0.25, 1.0]);
        let second = grouped_batch(&[1, 2, 1], &[big, big + 1, big + 1], &[2.0, 1.0, 1.0]);
        let source = Dataset::new(MemorySource::from_batches(vec![first, second]).unwrap());
        let grouped = source
            .clone()
            .with_bootstrap_groups(vec!["run".into(), "event".into()], "sample".into())
            .unwrap();
        assert_ne!(source.identity(), grouped.identity());
        assert_eq!(
            source.stats().unwrap().sum_weights(),
            grouped.stats().unwrap().sum_weights()
        );
        let resampled = grouped.clone().bootstrap(42).test_weights().unwrap();
        assert_eq!(resampled[0], resampled[1] / -0.25);
        assert_eq!(resampled[0], resampled[3] / 2.0);
        let filtered = grouped
            .filter(|ev| {
                matches!(
                    ev.column_named("run"),
                    Some(crate::columns::ColumnValue::U32(1))
                )
            })
            .bootstrap(42)
            .test_weights()
            .unwrap();
        assert_eq!(
            filtered,
            vec![resampled[0], resampled[1], resampled[3], resampled[5]]
        );
        let reverse = Dataset::from_batch(grouped_batch(
            &[1, 2, 1, 2, 1, 1],
            &[big + 1, big + 1, big, big, big, big],
            &[1.0, 1.0, 2.0, 1.0, -0.25, 1.0],
        ))
        .with_bootstrap_groups(vec!["run".into(), "event".into()], "sample".into())
        .unwrap()
        .bootstrap(42)
        .test_weights()
        .unwrap();
        assert_eq!(reverse, resampled.into_iter().rev().collect::<Vec<_>>());
    }

    #[test]
    fn grouped_bootstrap_validates_keys_and_separates_namespaces_and_exact_ids() {
        let events: Vec<_> = (0..1024).map(|i| (1_u64 << 54) + i).collect();
        let data = Dataset::from_batch(grouped_batch(&vec![1; 1024], &events, &vec![1.0; 1024]));
        assert!(
            data.clone()
                .with_bootstrap_groups(vec![], "".into())
                .is_err()
        );
        assert!(
            data.clone()
                .with_bootstrap_groups(vec!["event".into(), "event".into()], "".into())
                .is_err()
        );
        assert!(
            data.clone()
                .with_bootstrap_groups(vec!["missing".into()], "".into())
                .is_err()
        );
        let first = data
            .clone()
            .with_bootstrap_groups(vec!["event".into()], "first".into())
            .unwrap()
            .bootstrap(7)
            .test_weights()
            .unwrap();
        let second = data
            .with_bootstrap_groups(vec!["event".into()], "second".into())
            .unwrap()
            .bootstrap(7)
            .test_weights()
            .unwrap();
        assert_ne!(first, second);
        assert!(first.windows(2).any(|w| w[0] != w[1]));
        let mean = first.iter().sum::<f64>() / 1024.0;
        assert!((mean - 1.0).abs() < 0.15);
    }
}
