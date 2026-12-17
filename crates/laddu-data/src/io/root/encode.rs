use std::{path::Path, sync::mpsc::Receiver};

use froot::{
    PathWriteOptions, PathWriter, PrimitiveSlice, PrimitiveType, ReplacePolicy, WriteOptions,
};

use super::{
    Column, ColumnDType, EventBatch, LadduDataResult, PhysicalColumnRole, PhysicalSchemaPlan,
    Precision, RootWriteOptions, Schema, sink_error,
};

pub(super) enum WriteMessage {
    Batch(EventBatch),
    Finish,
}

fn primitive(role: PhysicalColumnRole, precision: Precision) -> PrimitiveType {
    if let PhysicalColumnRole::Column { dtype, .. } = role {
        return match dtype {
            ColumnDType::I8 => PrimitiveType::I8,
            ColumnDType::U8 => PrimitiveType::U8,
            ColumnDType::I16 => PrimitiveType::I16,
            ColumnDType::U16 => PrimitiveType::U16,
            ColumnDType::I32 => PrimitiveType::I32,
            ColumnDType::U32 => PrimitiveType::U32,
            ColumnDType::I64 => PrimitiveType::I64,
            ColumnDType::U64 => PrimitiveType::U64,
        };
    }
    match precision {
        Precision::F32 => PrimitiveType::F32,
        Precision::F64 => PrimitiveType::F64,
    }
}

// Only four-vector components, implicit weights and downcasts need temporary storage.
enum Encoded<'a> {
    Borrowed(PrimitiveSlice<'a>),
    Float(Vec<f32>),
    Double(Vec<f64>),
}

impl<'a> Encoded<'a> {
    fn new(batch: &'a EventBatch, role: PhysicalColumnRole, precision: Precision) -> Self {
        let floats = match role {
            PhysicalColumnRole::Column { index, .. } => {
                return Self::Borrowed(match batch.column(index) {
                    Column::I8(v) => PrimitiveSlice::I8(v),
                    Column::U8(v) => PrimitiveSlice::U8(v),
                    Column::I16(v) => PrimitiveSlice::I16(v),
                    Column::U16(v) => PrimitiveSlice::U16(v),
                    Column::I32(v) => PrimitiveSlice::I32(v),
                    Column::U32(v) => PrimitiveSlice::U32(v),
                    Column::I64(v) => PrimitiveSlice::I64(v),
                    Column::U64(v) => PrimitiveSlice::U64(v),
                });
            }
            PhysicalColumnRole::P4 { index, component } => {
                let values = batch
                    .vec4_column(index)
                    .iter()
                    .map(|p| p.components()[component]);
                return match precision {
                    Precision::F32 => Self::Float(values.map(|v| v as f32).collect()),
                    Precision::F64 => Self::Double(values.collect()),
                };
            }
            PhysicalColumnRole::Scalar { index } => batch.scalar_column(index),
            PhysicalColumnRole::Weight => {
                let Some(values) = batch.weights_column() else {
                    return match precision {
                        Precision::F32 => Self::Float(vec![1.; batch.len()]),
                        Precision::F64 => Self::Double(vec![1.; batch.len()]),
                    };
                };
                values
            }
        };
        match precision {
            Precision::F32 => Self::Float(floats.iter().map(|&v| v as f32).collect()),
            Precision::F64 => Self::Borrowed(PrimitiveSlice::F64(floats)),
        }
    }

    fn values(&self) -> PrimitiveSlice<'_> {
        match self {
            Self::Borrowed(values) => *values,
            Self::Float(v) => PrimitiveSlice::F32(v),
            Self::Double(v) => PrimitiveSlice::F64(v),
        }
    }
}

pub(super) fn write_root_tree(
    path: &Path,
    options: &RootWriteOptions,
    schema: &Schema,
    receiver: Receiver<WriteMessage>,
) -> LadduDataResult<()> {
    let settings = &options.schema_write;
    let plan = PhysicalSchemaPlan::for_write(schema, settings, settings.write_weight_column);
    let branches = plan
        .columns()
        .iter()
        .map(|column| {
            (
                column.name().as_bytes(),
                primitive(column.role(), settings.precision),
            )
        })
        .collect::<Vec<_>>();
    let write = WriteOptions::automatic(8192)
        .map_err(|e| sink_error("configure ROOT writer", path.display(), e))?;
    let mut file = PathWriter::create(
        path,
        PathWriteOptions::new(write).with_replace_policy(ReplacePolicy::ReplaceExisting),
    )
    .map_err(|e| sink_error("create ROOT file", path.display(), e))?;
    let mut tree = file
        .create_scalar_tree(options.tree_name.as_bytes(), &branches)
        .map_err(|e| sink_error("create ROOT tree", path.display(), e))?;
    for message in receiver {
        let WriteMessage::Batch(batch) = message else {
            return file
                .finish()
                .map(|_| ())
                .map_err(|e| sink_error("finish ROOT file", path.display(), e));
        };
        if batch.is_empty() {
            continue;
        }
        let encoded = plan
            .columns()
            .iter()
            .map(|column| Encoded::new(&batch, column.role(), settings.precision))
            .collect::<Vec<_>>();
        tree.append_columns(&encoded.iter().map(Encoded::values).collect::<Vec<_>>())
            .map_err(|e| sink_error("write ROOT batch", path.display(), e))?;
    }
    file.abort()
        .map(|_| ())
        .map_err(|e| sink_error("abort ROOT file", path.display(), e))
}
