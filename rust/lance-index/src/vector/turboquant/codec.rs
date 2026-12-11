// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow::buffer::ScalarBuffer;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_linalg::distance::dot::dot_f32;
use nalgebra::DMatrix;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

const SCALE_BYTES: usize = 2 * size_of::<f32>();
const MAX_DIMENSION: usize = 4096;

/// The two transforms operate in the same rotated basis. The independent
/// Gaussian projection is invariant to that change of basis.
#[derive(Clone, Debug, DeepSizeOf)]
pub(super) struct Codec {
    pub(super) dimension: usize,
    pub(super) num_bits: u8,
    pub(super) codebook: Vec<f32>,
    pub(super) rotation: Vec<f32>,
    pub(super) projection: Vec<f32>,
    boundaries: Vec<f32>,
}

impl Codec {
    pub(super) fn validate_options(dimension: usize, num_bits: u8) -> Result<()> {
        // The paper's dense transforms require quadratic memory and work.
        if !(2..=MAX_DIMENSION).contains(&dimension) {
            return Err(Error::invalid_input(format!(
                "TurboQuant dimension must be between 2 and {MAX_DIMENSION}, got {dimension}"
            )));
        }
        if !matches!(num_bits, 3 | 4) {
            return Err(Error::invalid_input(format!(
                "TurboQuant num_bits must be 3 or 4, got {num_bits}"
            )));
        }
        Ok(())
    }

    pub(super) fn new(dimension: usize, num_bits: u8, rng: &mut impl Rng) -> Result<Self> {
        Self::validate_options(dimension, num_bits)?;
        let gaussian =
            DMatrix::<f32>::from_fn(dimension, dimension, |_, _| StandardNormal.sample(rng));
        let (mut rotation, triangular) = gaussian.qr().unpack();
        // Correct the QR sign convention to obtain a Haar-distributed rotation.
        for col in 0..dimension {
            if triangular[(col, col)].is_sign_negative() {
                rotation.column_mut(col).scale_mut(-1.0);
            }
        }
        let rotation = rotation.transpose().as_slice().to_vec();
        let projection = (0..dimension * dimension)
            .map(|_| StandardNormal.sample(rng))
            .collect();
        let codebook = scalar_codebook(dimension, 1 << (num_bits - 1));
        Self::from_parts(dimension, num_bits, codebook, rotation, projection)
    }

    pub(super) fn from_parts(
        dimension: usize,
        num_bits: u8,
        codebook: Vec<f32>,
        rotation: Vec<f32>,
        projection: Vec<f32>,
    ) -> Result<Self> {
        Self::validate_options(dimension, num_bits)?;
        let matrix_size = dimension * dimension;
        if rotation.len() != matrix_size || projection.len() != matrix_size {
            return Err(Error::index(format!(
                "Invalid TurboQuant transforms for dimension {dimension}: rotation has {} values and projection has {} values",
                rotation.len(),
                projection.len()
            )));
        }
        if codebook.len() != 1 << (num_bits - 1)
            || codebook.windows(2).any(|pair| pair[0] >= pair[1])
            || codebook
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 1.0)
            || rotation
                .iter()
                .chain(&projection)
                .any(|value| !value.is_finite())
        {
            return Err(Error::index(format!(
                "Invalid TurboQuant codebook or transforms for dimension {dimension} and {num_bits} bits"
            )));
        }
        let boundaries = codebook
            .windows(2)
            .map(|pair| (pair[0] + pair[1]) * 0.5)
            .collect();
        Ok(Self {
            dimension,
            num_bits,
            codebook,
            rotation,
            projection,
            boundaries,
        })
    }

    pub(super) fn row_bytes(&self) -> usize {
        SCALE_BYTES + (self.dimension * usize::from(self.num_bits)).div_ceil(8)
    }

    pub(super) fn encode(&self, vector: &[f32]) -> Result<Vec<u8>> {
        self.validate_vector(vector)?;
        let mut row = vec![0; self.row_bytes()];
        let norm = norm(vector);
        if norm > f64::from(f32::MAX) {
            return Err(Error::invalid_input(
                "TurboQuant vector norm exceeds Float32 range",
            ));
        }
        if norm == 0.0 {
            return Ok(row);
        }

        let unit: Vec<_> = vector
            .iter()
            .map(|value| (f64::from(*value) / norm) as f32)
            .collect();
        let mut residual = self.transform(&self.rotation, &unit);
        let bits = usize::from(self.num_bits);
        for (coordinate, value) in residual.iter_mut().enumerate() {
            let code = self
                .boundaries
                .partition_point(|boundary| *value > *boundary);
            *value -= self.codebook[code];
            write_code(&mut row[SCALE_BYTES..], coordinate * bits, code as u8);
        }
        for (coordinate, projection_row) in self.projection.chunks_exact(self.dimension).enumerate()
        {
            let sign = u8::from(dot_f32(projection_row, &residual) >= 0.0);
            write_code(&mut row[SCALE_BYTES..], coordinate * bits + bits - 1, sign);
        }
        row[..4].copy_from_slice(&(norm as f32).to_le_bytes());
        row[4..SCALE_BYTES].copy_from_slice(&(self::norm(&residual) as f32).to_le_bytes());
        Ok(row)
    }

    pub(super) fn prepare(&self, query: &[f32]) -> Result<PreparedQuery> {
        self.validate_vector(query)?;
        Ok(self.prepare_rotated(&self.transform(&self.rotation, query)))
    }

    pub(super) fn prepare_from_code(&self, row: &[u8]) -> PreparedQuery {
        let (vector_norm, residual_norm) = row_scales(row);
        let bits = usize::from(self.num_bits);
        let levels = self.codebook.len();
        let mut reconstructed = Vec::with_capacity(self.dimension);
        let mut signs = Vec::with_capacity(self.dimension);
        for coordinate in 0..self.dimension {
            let code = read_code(&row[SCALE_BYTES..], coordinate * bits, bits);
            reconstructed.push(self.codebook[code & (levels - 1)]);
            signs.push(if code & levels == 0 { -1.0 } else { 1.0 });
        }
        let scale = residual_norm * self.residual_scale();
        for (projection_row, sign) in self.projection.chunks_exact(self.dimension).zip(signs) {
            for (value, weight) in reconstructed.iter_mut().zip(projection_row) {
                *value += scale * sign * weight;
            }
        }
        for value in &mut reconstructed {
            *value *= vector_norm;
        }
        self.prepare_rotated(&reconstructed)
    }

    fn residual_scale(&self) -> f32 {
        (std::f32::consts::PI / 2.0).sqrt() / self.dimension as f32
    }

    fn prepare_rotated(&self, rotated: &[f32]) -> PreparedQuery {
        let residual_scale = self.residual_scale();
        let mut weights = self.transform(&self.projection, rotated);
        for weight in &mut weights {
            *weight *= residual_scale;
        }
        weights.extend(
            rotated
                .iter()
                .flat_map(|query_value| self.codebook.iter().map(move |value| query_value * value)),
        );
        PreparedQuery {
            num_bits: self.num_bits,
            dimension: self.dimension,
            weights: weights.into(),
        }
    }

    pub(super) fn prepared_from_weights(
        &self,
        weights: &ScalarBuffer<f32>,
    ) -> Option<PreparedQuery> {
        (weights.len() == self.dimension * (1 + self.codebook.len())).then(|| PreparedQuery {
            num_bits: self.num_bits,
            dimension: self.dimension,
            weights: weights.clone(),
        })
    }

    fn transform(&self, matrix: &[f32], vector: &[f32]) -> Vec<f32> {
        matrix
            .chunks_exact(self.dimension)
            .map(|row| dot_f32(row, vector))
            .collect()
    }

    pub(super) fn validate_vector(&self, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimension || vector.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid_input(format!(
                "TurboQuant requires {} finite Float32 coordinates, got a vector of length {}",
                self.dimension,
                vector.len()
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct PreparedQuery {
    num_bits: u8,
    dimension: usize,
    pub(super) weights: ScalarBuffer<f32>,
}

impl PreparedQuery {
    /// The caller verifies the fixed row width when it opens the partition.
    pub(super) fn score(&self, row: &[u8]) -> f32 {
        let (vector_norm, residual_norm) = row_scales(row);
        if vector_norm == 0.0 {
            return 0.0;
        }
        let bits = usize::from(self.num_bits);
        let levels = 1 << (bits - 1);
        let mut scalar_score = 0.0;
        let mut residual_score = 0.0;
        let (signs, scalar) = self.weights.split_at(self.dimension);
        for (coordinate, (lookup, sign_score)) in scalar.chunks_exact(levels).zip(signs).enumerate()
        {
            let code = read_code(&row[SCALE_BYTES..], coordinate * bits, bits);
            scalar_score += lookup[code & (levels - 1)];
            residual_score += if code & levels == 0 {
                -*sign_score
            } else {
                *sign_score
            };
        }
        vector_norm * (scalar_score + residual_norm * residual_score)
    }
}

pub(super) fn row_scales(row: &[u8]) -> (f32, f32) {
    (
        f32::from_le_bytes([row[0], row[1], row[2], row[3]]),
        f32::from_le_bytes([row[4], row[5], row[6], row[7]]),
    )
}

fn norm(vector: &[f32]) -> f64 {
    vector
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn write_code(bytes: &mut [u8], offset: usize, value: u8) {
    let start = offset / 8;
    let shift = offset % 8;
    let [low, high] = (u16::from(value) << shift).to_le_bytes();
    bytes[start] |= low;
    if high != 0 {
        bytes[start + 1] |= high;
    }
}

fn read_code(bytes: &[u8], offset: usize, bits: usize) -> usize {
    let start = offset / 8;
    let shift = offset % 8;
    let high = if shift + bits > 8 {
        bytes[start + 1]
    } else {
        0
    };
    usize::from(u16::from_le_bytes([bytes[start], high]) >> shift) & ((1 << bits) - 1)
}

/// Lloyd–Max quantization of a coordinate of a uniform unit vector.
///
/// Integrate via x = cos(theta), where the weight is proportional to
/// sin(theta)^(dimension - 2). This also handles the endpoint singularity
/// of the coordinate density in dimension two.
fn scalar_codebook(dimension: usize, levels: usize) -> Vec<f32> {
    const SAMPLES: usize = 4096;
    let scale = (dimension as f64).sqrt();
    let samples: Vec<_> = (0..SAMPLES)
        .map(|i| {
            let theta = (i as f64 + 0.5) * std::f64::consts::PI / SAMPLES as f64;
            (-theta.cos() * scale, theta.sin().powi(dimension as i32 - 2))
        })
        .collect();
    // Start inside the coordinate support so the endpoints of a
    // low-dimensional codebook have observations on the first iteration.
    let radius = scale.min(2.0);
    let mut centers: Vec<_> = (0..levels)
        .map(|i| ((i as f64 + 0.5) / levels as f64 * 2.0 - 1.0) * radius)
        .collect();
    for _ in 0..128 {
        let mut sums = [0.0; 8];
        let mut weights = [0.0; 8];
        let mut cell = 0;
        for &(value, weight) in &samples {
            while cell + 1 < levels && value > (centers[cell] + centers[cell + 1]) * 0.5 {
                cell += 1;
            }
            sums[cell] += value * weight;
            weights[cell] += weight;
        }
        let mut max_change: f64 = 0.0;
        for (i, center) in centers.iter_mut().enumerate() {
            if weights[i] > 0.0 {
                let next = sums[i] / weights[i];
                max_change = max_change.max((next - *center).abs());
                *center = next;
            }
        }
        if max_change < 1e-8 {
            break;
        }
    }
    centers
        .into_iter()
        .map(|center| (center / scale) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::SmallRng};

    #[test]
    fn packed_codes_cross_byte_boundaries() {
        for bits in [3, 4] {
            let count: usize = 19;
            let mut encoded = vec![0; (count * bits).div_ceil(8)];
            for i in 0..count {
                let code = i % (1 << bits);
                write_code(
                    &mut encoded,
                    i * bits,
                    (code & ((1 << (bits - 1)) - 1)) as u8,
                );
                write_code(
                    &mut encoded,
                    i * bits + bits - 1,
                    (code >> (bits - 1)) as u8,
                );
            }
            for i in 0..count {
                assert_eq!(read_code(&encoded, i * bits, bits), i % (1 << bits));
            }
        }
    }

    #[test]
    fn score_matches_explicit_reconstruction_in_rotated_basis() {
        let mut rng = SmallRng::seed_from_u64(27);
        for bits in [3, 4] {
            let codec = Codec::new(9, bits, &mut rng).unwrap();
            let vector = [0.2, -0.3, 0.1, 0.8, 8.0, -3.0, 0.12, 0.7, -0.3];
            let query = [-0.5, 0.3, 0.7, 0.8, -0.34, -2.3, 0.0, 0.3, 0.4];
            let unit: Vec<_> = vector
                .iter()
                .map(|v| (f64::from(*v) / norm(&vector)) as f32)
                .collect();
            let rotated = codec.transform(&codec.rotation, &unit);
            let mut reconstruction: Vec<_> = rotated
                .iter()
                .map(|value| {
                    codec.codebook[codec
                        .boundaries
                        .partition_point(|boundary| *value > *boundary)]
                })
                .collect();
            let residual: Vec<_> = rotated
                .iter()
                .zip(&reconstruction)
                .map(|(x, c)| x - c)
                .collect();
            let signs: Vec<_> = codec
                .transform(&codec.projection, &residual)
                .into_iter()
                .map(|value| if value < 0.0 { -1.0 } else { 1.0 })
                .collect();
            let scale =
                (std::f64::consts::PI / 2.0).sqrt() * norm(&residual) / codec.dimension as f64;
            for (i, value) in reconstruction.iter_mut().enumerate() {
                let correction: f32 = (0..codec.dimension)
                    .map(|j| codec.projection[j * codec.dimension + i] * signs[j])
                    .sum();
                *value += correction * scale as f32;
            }
            let expected = dot_f32(&codec.transform(&codec.rotation, &query), &reconstruction)
                * norm(&vector) as f32;
            let encoded = codec.encode(&vector).unwrap();
            assert_eq!(
                encoded.len(),
                SCALE_BYTES + (9 * usize::from(bits)).div_ceil(8)
            );
            let prepared = codec.prepare(&query).unwrap();
            assert!((prepared.score(&encoded) - expected).abs() < 1e-5);
            assert_eq!(prepared.score(&codec.encode(&[0.0; 9]).unwrap()), 0.0);
        }
    }

    #[test]
    fn magnitude_affects_dot_score() {
        let codec = Codec::new(2, 4, &mut SmallRng::seed_from_u64(12)).unwrap();
        let query = codec.prepare(&[1.0, 0.0]).unwrap();
        let near = query.score(&codec.encode(&[1.0, 0.0]).unwrap());
        let scaled = query.score(&codec.encode(&[5.0, 0.0]).unwrap());
        assert!(near > 0.0);
        assert!((scaled - 5.0 * near).abs() < 1e-6);
        let error = codec.prepare(&[f32::NAN, 0.0]).unwrap_err();
        assert!(error.to_string().contains("finite Float32 coordinates"));
    }
}
