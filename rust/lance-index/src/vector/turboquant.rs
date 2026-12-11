// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! TurboQuant inner-product quantization for flat IVF partitions.
//!
//! The packed scorer follows Algorithm 2 of [TurboQuant](https://arxiv.org/abs/2504.19874).

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::builder::FixedSizeBinaryBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array};
use arrow_schema::{DataType, Field};
use bytes::{Buf, BufMut, Bytes, BytesMut};
use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_file::versions::v1::reader::FileReader as V1FileReader;
use lance_linalg::distance::DistanceType;
use serde::{Deserialize, Serialize};

use self::codec::Codec;
pub use self::storage::{TurboQuantDistance, TurboQuantStorage};
use super::quantizer::{
    Quantization, QuantizationMetadata, QuantizationType, Quantizer, QuantizerBuildParams,
    QuantizerMetadata,
};
use super::transform::Transformer;

mod codec;
mod storage;

pub(crate) const TURBOQUANT_CODE_COLUMN: &str = "__turboquant_code";
const TURBOQUANT_METADATA_KEY: &str = "turboquant";
const METADATA_VERSION: u8 = 1;

/// Bit width for an IVF TurboQuant index, including the one-bit correction.
#[derive(Clone, Debug)]
pub struct TurboQuantBuildParams {
    /// Total bits per coordinate. Supported values are 3 and 4.
    pub num_bits: u8,
}

impl TurboQuantBuildParams {
    /// Validate the bit width and distance metric.
    pub fn validate(&self, distance_type: DistanceType) -> Result<()> {
        if !matches!(self.num_bits, 3 | 4) {
            return Err(Error::invalid_input(format!(
                "TurboQuant num_bits must be 3 or 4, got {}",
                self.num_bits
            )));
        }
        if !matches!(distance_type, DistanceType::Cosine | DistanceType::Dot) {
            return Err(Error::invalid_input(format!(
                "IVF_TURBOQUANT supports cosine and dot distance, got {distance_type}"
            )));
        }
        Ok(())
    }
}

impl Default for TurboQuantBuildParams {
    fn default() -> Self {
        Self { num_bits: 4 }
    }
}

impl QuantizerBuildParams for TurboQuantBuildParams {
    fn sample_size(&self) -> usize {
        // The codec depends on the dimension and bit width, not the dataset.
        0
    }
}

#[derive(Clone, Debug, DeepSizeOf, Serialize, Deserialize)]
pub struct TurboQuantMetadata {
    version: u8,
    dimension: usize,
    num_bits: u8,
    buffer_index: Option<u32>,
    #[serde(skip)]
    codec: Option<Arc<Codec>>,
}

impl TurboQuantMetadata {
    /// Total bits per coordinate, including the residual correction.
    pub fn num_bits(&self) -> u8 {
        self.num_bits
    }

    fn codec(&self) -> Result<&Arc<Codec>> {
        self.codec
            .as_ref()
            .ok_or_else(|| Error::index("TurboQuant index is missing its transform buffer"))
    }
}

#[lance_derive::async_trait]
impl QuantizerMetadata for TurboQuantMetadata {
    fn buffer_index(&self) -> Option<u32> {
        self.buffer_index
    }

    fn set_buffer_index(&mut self, index: u32) {
        self.buffer_index = Some(index);
    }

    fn parse_buffer(&mut self, mut bytes: Bytes) -> Result<()> {
        if self.version != METADATA_VERSION {
            return Err(Error::index(format!(
                "Unsupported TurboQuant metadata version {}",
                self.version
            )));
        }
        Codec::validate_options(self.dimension, self.num_bits)?;
        let levels = 1 << (self.num_bits - 1);
        let matrix_size = self.dimension * self.dimension;
        let expected = (levels + 2 * matrix_size) * size_of::<f32>();
        if bytes.len() != expected {
            return Err(Error::index(format!(
                "TurboQuant transform buffer is {} bytes, expected {expected}",
                bytes.len()
            )));
        }
        let codebook = (0..levels).map(|_| bytes.get_f32_le()).collect();
        let rotation = (0..matrix_size).map(|_| bytes.get_f32_le()).collect();
        let projection = (0..matrix_size).map(|_| bytes.get_f32_le()).collect();
        self.codec = Some(Arc::new(Codec::from_parts(
            self.dimension,
            self.num_bits,
            codebook,
            rotation,
            projection,
        )?));
        Ok(())
    }

    fn extra_metadata(&self) -> Result<Option<Bytes>> {
        let codec = self.codec()?;
        let count = codec.codebook.len() + codec.rotation.len() + codec.projection.len();
        let mut bytes = BytesMut::with_capacity(count * size_of::<f32>());
        for &value in codec
            .codebook
            .iter()
            .chain(&codec.rotation)
            .chain(&codec.projection)
        {
            bytes.put_f32_le(value);
        }
        Ok(Some(bytes.freeze()))
    }

    async fn load(_: &V1FileReader) -> Result<Self> {
        Err(Error::not_supported(
            "TurboQuant is only available in the current vector index format",
        ))
    }
}

/// Internal, data-independent quantizer used by the IVF TurboQuant index.
#[derive(Clone, Debug, DeepSizeOf)]
pub struct TurboQuantizer {
    metadata: TurboQuantMetadata,
    codec: Arc<Codec>,
}

impl TurboQuantizer {
    /// Width originally used to build this index, including the correction bit.
    pub fn num_bits(&self) -> u8 {
        self.codec.num_bits
    }

    /// Dimension of the original Float32 vectors.
    pub fn dimension(&self) -> usize {
        self.codec.dimension
    }

    /// Validate the original query before routing it to IVF partitions.
    pub fn validate_query(&self, query: &dyn Array) -> Result<()> {
        self.codec
            .validate_vector(Self::float32_query(query)?.values())
    }

    /// Prepare the lookup weights shared by all partition scans for one query.
    ///
    /// The caller must use the original Float32 query for partition routing and
    /// exact refinement.
    #[doc(hidden)]
    pub fn prepare_query_key(&self, query: &dyn Array) -> Result<ArrayRef> {
        let prepared = self.codec.prepare(Self::float32_query(query)?.values())?;
        let weights = Float32Array::new(prepared.weights, None);
        let width = weights.len() as i32;
        Ok(Arc::new(FixedSizeListArray::try_new_from_values(
            weights, width,
        )?))
    }

    fn float32_query(query: &dyn Array) -> Result<&Float32Array> {
        query
            .as_primitive_opt::<Float32Type>()
            .filter(|query| query.null_count() == 0)
            .ok_or_else(|| Error::invalid_input("TurboQuant requires a non-null Float32 query"))
    }

    /// Whether both quantizers use identical packed-code semantics.
    pub fn same_model(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.codec, &other.codec)
            || (self.codec.dimension == other.codec.dimension
                && self.codec.num_bits == other.codec.num_bits
                && self.codec.rotation == other.codec.rotation
                && self.codec.projection == other.codec.projection
                && self.codec.codebook == other.codec.codebook)
    }

    /// Check the initial IVF index options against the indexed vector shape.
    pub fn validate_options(
        dimension: usize,
        num_bits: u8,
        distance_type: DistanceType,
    ) -> Result<()> {
        Codec::validate_options(dimension, num_bits)?;
        TurboQuantBuildParams { num_bits }.validate(distance_type)
    }
}

#[derive(Debug)]
pub(crate) struct TurboQuantTransform {
    pub(crate) quantizer: TurboQuantizer,
    pub(crate) input_column: String,
}

impl Transformer for TurboQuantTransform {
    fn transform(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let vectors = batch.column_by_name(&self.input_column).ok_or_else(|| {
            Error::index(format!(
                "Missing TurboQuant vector column {}",
                self.input_column
            ))
        })?;
        let codes = self.quantizer.quantize(vectors.as_ref())?;
        Ok(batch
            .try_with_column(self.quantizer.field(), codes)?
            .drop_column(&self.input_column)?)
    }
}

impl From<TurboQuantizer> for Quantizer {
    fn from(value: TurboQuantizer) -> Self {
        Self::TurboQuant(value)
    }
}

impl TryFrom<Quantizer> for TurboQuantizer {
    type Error = Error;

    fn try_from(value: Quantizer) -> Result<Self> {
        match value {
            Quantizer::TurboQuant(quantizer) => Ok(quantizer),
            _ => Err(Error::index("Expected a TurboQuant quantizer")),
        }
    }
}

impl Quantization for TurboQuantizer {
    type BuildParams = TurboQuantBuildParams;
    type Metadata = TurboQuantMetadata;
    type Storage = TurboQuantStorage;

    fn build(data: &dyn Array, _: DistanceType, params: &Self::BuildParams) -> Result<Self> {
        let vectors = data.as_fixed_size_list_opt().ok_or_else(|| {
            Error::invalid_input(format!(
                "TurboQuant requires a fixed-size list of Float32 vectors, got {}",
                data.data_type()
            ))
        })?;
        if vectors.value_type() != DataType::Float32 {
            return Err(Error::invalid_input(format!(
                "TurboQuant requires Float32 vectors, got {}",
                vectors.value_type()
            )));
        }
        let dimension = vectors.value_length() as usize;
        let codec = Arc::new(Codec::new(dimension, params.num_bits, &mut rand::rng())?);
        Ok(Self {
            metadata: TurboQuantMetadata {
                version: METADATA_VERSION,
                dimension,
                num_bits: params.num_bits,
                buffer_index: None,
                codec: Some(codec.clone()),
            },
            codec,
        })
    }

    fn retrain(&mut self, _: &dyn Array) -> Result<()> {
        // Existing packed rows must remain compatible with the original transforms.
        Ok(())
    }

    fn code_dim(&self) -> usize {
        self.codec.dimension
    }

    fn column(&self) -> &'static str {
        TURBOQUANT_CODE_COLUMN
    }

    fn quantize(&self, vectors: &dyn Array) -> Result<ArrayRef> {
        let vectors = vectors.as_fixed_size_list_opt().ok_or_else(|| {
            Error::invalid_input("TurboQuant requires a fixed-size list of Float32 vectors")
        })?;
        let values = vectors
            .values()
            .as_primitive_opt::<Float32Type>()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "TurboQuant requires Float32 vectors, got {}",
                    vectors.value_type()
                ))
            })?;
        let width = vectors.value_length() as usize;
        if width != self.codec.dimension {
            return Err(Error::invalid_input(format!(
                "TurboQuant vector dimension is {width}, expected {}",
                self.codec.dimension
            )));
        }
        let mut codes =
            FixedSizeBinaryBuilder::with_capacity(vectors.len(), self.codec.row_bytes() as i32);
        for (index, row) in values.values().chunks_exact(width).enumerate() {
            if vectors.is_null(index) {
                codes.append_null();
            } else if values.null_count() > 0
                && (0..width).any(|i| values.is_null(index * width + i))
            {
                return Err(Error::invalid_input(
                    "TurboQuant vector contains null coordinates",
                ));
            } else {
                codes.append_value(self.codec.encode(row)?)?;
            }
        }
        Ok(Arc::new(codes.finish()))
    }

    fn metadata_key() -> &'static str {
        TURBOQUANT_METADATA_KEY
    }

    fn quantization_type() -> QuantizationType {
        QuantizationType::TurboQuant
    }

    fn metadata(&self, _: Option<QuantizationMetadata>) -> Self::Metadata {
        self.metadata.clone()
    }

    fn from_metadata(metadata: &Self::Metadata, distance_type: DistanceType) -> Result<Quantizer> {
        Self::validate_options(metadata.dimension, metadata.num_bits, distance_type)?;
        Ok(Self {
            metadata: metadata.clone(),
            codec: metadata.codec()?.clone(),
        }
        .into())
    }

    fn retain_quantizer_for_partition_storage() -> bool {
        true
    }

    fn field(&self) -> Field {
        Field::new(
            self.column(),
            DataType::FixedSizeBinary(self.codec.row_bytes() as i32),
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::storage::{DistCalculator, VectorStore};
    use arrow_array::UInt64Array;
    use lance_core::ROW_ID;

    #[test]
    fn turboquant_prepared_query_matches_raw_query() {
        let query = Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0]));
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, -1.0, 2.0, -3.0]),
            3,
        )
        .unwrap();
        let quantizer = TurboQuantizer::build(
            &vectors,
            DistanceType::Dot,
            &TurboQuantBuildParams::default(),
        )
        .unwrap();
        let codes = quantizer.quantize(&vectors).unwrap();
        let batch = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(vec![0_u64, 1])) as ArrayRef,
            ),
            (TURBOQUANT_CODE_COLUMN, codes),
        ])
        .unwrap();
        let storage = TurboQuantStorage::try_from_batch(
            batch,
            &quantizer.metadata(None),
            DistanceType::Dot,
            None,
        )
        .unwrap();

        let prepared = quantizer.prepare_query_key(query.as_ref()).unwrap();
        assert_eq!(
            storage.dist_calculator(query, 0.0).distance_all(2),
            storage.dist_calculator(prepared, 0.0).distance_all(2),
        );
    }

    #[test]
    fn turboquant_metadata_round_trip() {
        let vectors = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![1.0, 2.0, 3.0, 0.0, 1.0, 2.0]),
            3,
        )
        .unwrap();
        let quantizer = TurboQuantizer::build(
            &vectors,
            DistanceType::Dot,
            &TurboQuantBuildParams { num_bits: 3 },
        )
        .unwrap();
        let original_codes = quantizer.quantize(&vectors).unwrap();
        let mut metadata = quantizer.metadata(None);
        let buffer = metadata.extra_metadata().unwrap().unwrap();
        metadata.set_buffer_index(2);
        let mut metadata: TurboQuantMetadata =
            serde_json::from_str(&serde_json::to_string(&metadata).unwrap()).unwrap();

        assert_eq!(metadata.buffer_index(), Some(2));
        assert!(metadata.parse_buffer(buffer.slice(1..)).is_err());
        metadata.parse_buffer(buffer).unwrap();
        let restored: TurboQuantizer = TurboQuantizer::from_metadata(&metadata, DistanceType::Dot)
            .unwrap()
            .try_into()
            .unwrap();
        assert!(restored.same_model(&quantizer));
        assert_eq!(
            original_codes.to_data(),
            restored.quantize(&vectors).unwrap().to_data()
        );
    }
}
