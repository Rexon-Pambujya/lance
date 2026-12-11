// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, FixedSizeBinaryArray, RecordBatch, UInt64Array};
use arrow_schema::SchemaRef;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, ROW_ID, Result};
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::DistanceType;

use super::codec::{Codec, PreparedQuery, row_scales};
use super::{TURBOQUANT_CODE_COLUMN, TurboQuantMetadata, TurboQuantizer};
use crate::frag_reuse::{FragReuseIndex, FragReuseIndexHandle};
use crate::scalar::RowIdRemapper;
use crate::vector::quantizer::{Quantization, Quantizer, QuantizerStorage};
use crate::vector::storage::{DistCalculator, VectorStore};

/// The packed codes and row IDs for a TurboQuant partition.
#[derive(Clone, Debug)]
pub struct TurboQuantStorage {
    batch: RecordBatch,
    codes: FixedSizeBinaryArray,
    row_ids: UInt64Array,
    metadata: TurboQuantMetadata,
    codec: Arc<Codec>,
    distance_type: DistanceType,
}

impl TurboQuantStorage {
    fn open(
        mut batch: RecordBatch,
        metadata: &TurboQuantMetadata,
        codec: Arc<Codec>,
        distance_type: DistanceType,
        remapper: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let row_id_index = batch.schema().index_of(ROW_ID)?;
        if let Some(remapper) = remapper {
            batch = remapper.remap_row_ids_record_batch(batch, row_id_index)?;
        }
        let codes = batch
            .column_by_name(TURBOQUANT_CODE_COLUMN)
            .and_then(|column| column.as_any().downcast_ref::<FixedSizeBinaryArray>())
            .ok_or_else(|| Error::index("TurboQuant partition is missing its packed codes"))?
            .clone();
        let row_ids = batch
            .column(row_id_index)
            .as_primitive_opt::<UInt64Type>()
            .ok_or_else(|| Error::index("TurboQuant partition row IDs must be UInt64"))?
            .clone();
        if codes.value_length() as usize != codec.row_bytes()
            || codes.null_count() > 0
            || row_ids.null_count() > 0
        {
            return Err(Error::index(format!(
                "TurboQuant requires non-null row IDs and {}-byte codes, got {}-byte codes",
                codec.row_bytes(),
                codes.value_length()
            )));
        }
        for index in 0..codes.len() {
            let (norm, residual_norm) = row_scales(codes.value(index));
            if !norm.is_finite() || norm < 0.0 || !residual_norm.is_finite() || residual_norm < 0.0
            {
                return Err(Error::index(format!(
                    "Invalid TurboQuant scale in packed row {index}"
                )));
            }
        }
        Ok(Self {
            batch,
            codes,
            row_ids,
            metadata: metadata.clone(),
            codec,
            distance_type,
        })
    }
}

impl DeepSizeOf for TurboQuantStorage {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.batch.get_array_memory_size() + self.metadata.deep_size_of_children(context)
    }
}

#[lance_derive::async_trait]
impl QuantizerStorage for TurboQuantStorage {
    type Metadata = TurboQuantMetadata;

    fn try_from_batch(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        frag_reuse_index: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        Self::try_from_batch_with_remapper(
            batch,
            metadata,
            distance_type,
            frag_reuse_index
                .map(|index| Arc::new(FragReuseIndexHandle(index)) as Arc<dyn RowIdRemapper>),
        )
    }

    fn try_from_batch_with_remapper(
        batch: RecordBatch,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        remapper: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        Self::open(
            batch,
            metadata,
            metadata.codec()?.clone(),
            distance_type,
            remapper,
        )
    }

    fn try_from_batch_with_quantizer(
        batch: RecordBatch,
        quantizer: &Quantizer,
        metadata: &Self::Metadata,
        distance_type: DistanceType,
        remapper: Option<Arc<dyn RowIdRemapper>>,
    ) -> Result<Self> {
        let Quantizer::TurboQuant(quantizer) = quantizer else {
            return Err(Error::index(
                "TurboQuant partition received an incompatible quantizer",
            ));
        };
        Self::open(
            batch,
            metadata,
            quantizer.codec.clone(),
            distance_type,
            remapper,
        )
    }

    fn metadata(&self) -> &Self::Metadata {
        &self.metadata
    }

    async fn load_partition(
        _: &V1FileReader,
        _: Range<usize>,
        _: DistanceType,
        _: &Self::Metadata,
        _: Option<Arc<FragReuseIndex>>,
    ) -> Result<Self> {
        Err(Error::not_supported(
            "TurboQuant is only available in the current vector index format",
        ))
    }
}

impl VectorStore for TurboQuantStorage {
    type DistanceCalculator<'a> = TurboQuantDistance<'a>;

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn to_batches(&self) -> Result<impl Iterator<Item = RecordBatch> + Send> {
        Ok(std::iter::once(self.batch.clone()))
    }

    fn len(&self) -> usize {
        self.batch.num_rows()
    }

    fn distance_type(&self) -> DistanceType {
        self.distance_type
    }

    fn row_id(&self, id: u32) -> u64 {
        self.row_ids.value(id as usize)
    }

    fn row_ids(&self) -> impl Iterator<Item = &u64> {
        self.row_ids.values().iter()
    }

    fn row_ids_slice(&self) -> Option<&[u64]> {
        Some(self.row_ids.values())
    }

    fn append_batch(&self, batch: RecordBatch, vector_column: &str) -> Result<Self> {
        let vectors = batch.column_by_name(vector_column).ok_or_else(|| {
            Error::invalid_input(format!(
                "TurboQuant vector column {vector_column} is missing"
            ))
        })?;
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::index("TurboQuant input batch is missing row IDs"))?;
        let quantizer = TurboQuantizer {
            metadata: self.metadata.clone(),
            codec: self.codec.clone(),
        };
        let codes = quantizer.quantize(vectors.as_ref())?;
        let columns = self
            .schema()
            .fields()
            .iter()
            .map(|field| match field.name().as_str() {
                TURBOQUANT_CODE_COLUMN => Ok(codes.clone()),
                ROW_ID => Ok(row_ids.clone()),
                name => Err(Error::index(format!(
                    "Unexpected TurboQuant storage column {name}"
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        let appended = RecordBatch::try_new(self.schema().clone(), columns)?;
        let merged = arrow_select::concat::concat_batches(self.schema(), [&self.batch, &appended])?;
        Self::open(
            merged,
            &self.metadata,
            self.codec.clone(),
            self.distance_type,
            None,
        )
    }

    fn dist_calculator(&self, query: ArrayRef, _: f32) -> Self::DistanceCalculator<'_> {
        let prepared = if let Some(weights) = query.as_fixed_size_list_opt() {
            weights
                .values()
                .as_primitive_opt::<Float32Type>()
                .and_then(|weights| self.codec.prepared_from_weights(weights.values()))
        } else {
            query
                .as_primitive_opt::<Float32Type>()
                .filter(|query| query.null_count() == 0)
                .and_then(|query| self.codec.prepare(query.values()).ok())
        };
        TurboQuantDistance {
            prepared,
            storage: self,
        }
    }

    fn dist_calculator_from_id(&self, id: u32) -> Self::DistanceCalculator<'_> {
        TurboQuantDistance {
            prepared: Some(self.codec.prepare_from_code(self.codes.value(id as usize))),
            storage: self,
        }
    }
}

/// Prepared distance calculation over the packed rows of a partition.
pub struct TurboQuantDistance<'a> {
    prepared: Option<PreparedQuery>,
    storage: &'a TurboQuantStorage,
}

impl DistCalculator for TurboQuantDistance<'_> {
    fn distance(&self, id: u32) -> f32 {
        self.prepared.as_ref().map_or(f32::INFINITY, |query| {
            1.0 - query.score(self.storage.codes.value(id as usize))
        })
    }

    fn distance_all(&self, _: usize) -> Vec<f32> {
        (0..self.storage.len())
            .map(|id| self.distance(id as u32))
            .collect()
    }

    fn distance_all_with_scratch(
        &self,
        _: usize,
        distances: &mut Vec<f32>,
        _: &mut Vec<u16>,
        _: &mut Vec<u8>,
        _: &mut Vec<u32>,
    ) {
        distances.clear();
        distances.extend((0..self.storage.len()).map(|id| self.distance(id as u32)));
    }
}
