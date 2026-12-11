// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::turboquant::TurboQuantBuildParams;
use lance_index::{IndexType, optimize::OptimizeOptions};
use lance_linalg::distance::DistanceType;
use rand::{Rng, SeedableRng, rngs::SmallRng};

use crate::Dataset;
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::{DatasetIndexExt, vector::VectorIndexParams};

const DIMENSION: i32 = 48;

fn reader(ids: Vec<i64>, values: Vec<f32>) -> impl arrow_array::RecordBatchReader {
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIMENSION).unwrap();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int64Array::from(ids)) as _),
        ("vector", Arc::new(vectors) as _),
    ])
    .unwrap();
    let schema = batch.schema();
    RecordBatchIterator::new([Ok(batch)], schema)
}

async fn ids(
    dataset: &Dataset,
    query: &Float32Array,
    metric: DistanceType,
    use_index: bool,
    refine: Option<u32>,
) -> Vec<i64> {
    let mut scan = dataset.scan();
    scan.nearest("vector", query, 10)
        .unwrap()
        .distance_metric(metric)
        .use_index(use_index)
        .minimum_nprobes(2)
        .maximum_nprobes(2)
        .project(&["id"])
        .unwrap();
    if let Some(refine) = refine {
        scan.refine(refine);
    }
    if use_index {
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfPartition"), "{plan}");
    }
    let batch = scan.try_into_batch().await.unwrap();
    batch["id"]
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[rstest::rstest]
#[case::cosine_3(DistanceType::Cosine, 3)]
#[case::cosine_4(DistanceType::Cosine, 4)]
#[case::dot_3(DistanceType::Dot, 3)]
#[case::dot_4(DistanceType::Dot, 4)]
#[tokio::test]
async fn turboquant_index_lifecycle(#[case] metric: DistanceType, #[case] num_bits: u8) {
    let directory = TempStrDir::default();
    let uri = directory.as_str();
    let mut rng = SmallRng::seed_from_u64(3762);
    let values: Vec<f32> = (0..256 * DIMENSION)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let query = Float32Array::from(values[..DIMENSION as usize].to_vec());
    let mut dataset = Dataset::write(reader((0..256).collect(), values), uri, None)
        .await
        .unwrap();
    let params = VectorIndexParams::with_ivf_turboquant_params(
        metric,
        IvfBuildParams::new(2),
        TurboQuantBuildParams { num_bits },
    );
    dataset
        .create_index(&["vector"], IndexType::IvfTurboQuant, None, &params, false)
        .await
        .unwrap();
    drop(dataset);
    let mut dataset = Dataset::open(uri).await.unwrap();
    let exact = ids(&dataset, &query, metric, false, None).await;
    assert_eq!(ids(&dataset, &query, metric, true, None).await[0], 0);
    let ann = ids(&dataset, &query, metric, true, Some(8)).await;
    assert_eq!(ann[0], 0);
    assert!(ann.iter().filter(|id| exact.contains(id)).count() >= 5);
    let stats = dataset.index_statistics("vector_idx").await.unwrap();
    let stats: serde_json::Value = serde_json::from_str(&stats).unwrap();
    assert_eq!(stats["index_type"], "IVF_TURBOQUANT");

    // A vector parallel to the query stays near the top for both metrics.
    let appended = query.values().iter().map(|value| value * 4.0).collect();
    dataset
        .append(reader(vec![256], appended), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    assert!(
        dataset
            .unindexed_fragments("vector_idx")
            .await
            .unwrap()
            .is_empty()
    );
    let ann = ids(&dataset, &query, metric, true, Some(8)).await;
    assert!(ann.contains(&256));
    if metric == DistanceType::Dot {
        assert_eq!(ann[0], 256);
    }
    dataset.delete("id = 256").await.unwrap();
    let ann = ids(&dataset, &query, metric, true, Some(8)).await;
    assert!(!ann.contains(&256));
    assert_eq!(ann[0], 0);
}

#[tokio::test]
async fn turboquant_rejects_invalid_options() {
    let directory = TempStrDir::default();
    let mut dataset = Dataset::write(
        reader(vec![0], vec![1.0; DIMENSION as usize]),
        directory.as_str(),
        None,
    )
    .await
    .unwrap();
    for (metric, num_bits, expected) in [
        (DistanceType::L2, 4, "supports cosine and dot"),
        (DistanceType::Cosine, 2, "num_bits must be 3 or 4"),
    ] {
        let params = VectorIndexParams::with_ivf_turboquant_params(
            metric,
            IvfBuildParams::new(1),
            TurboQuantBuildParams { num_bits },
        );
        let error = dataset
            .create_index(&["vector"], IndexType::IvfTurboQuant, None, &params, false)
            .await
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}
