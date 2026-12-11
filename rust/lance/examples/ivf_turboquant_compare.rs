// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compare single-query recall, latency, build time and index bytes.
//!
//! Supply two Arrow IPC files, each with a Float32 FixedSizeList column
//! called "vector". Use held-out queries and the same corpus for all runs.
//! Usage: cargo run -p lance --example ivf_turboquant_compare --profile release-with-debug --
//!        corpus.arrow queries.arrow <cosine|dot> <partitions> <query_count>

#![allow(clippy::print_stdout)]

use std::error::Error;
use std::fs::File;
use std::time::Instant;

use arrow_array::{Array, FixedSizeListArray, Float32Array, UInt64Array};
use arrow_ipc::reader::FileReader;
use lance::Dataset;
use lance::index::{DatasetIndexExt, vector::VectorIndexParams};
use lance_index::IndexType;
use lance_index::vector::{
    bq::RQBuildParams, ivf::IvfBuildParams, pq::PQBuildParams, turboquant::TurboQuantBuildParams,
};
use lance_linalg::distance::DistanceType;

const K: usize = 10;

async fn nearest(
    dataset: &Dataset,
    query: &Float32Array,
    metric: DistanceType,
    probes: Option<usize>,
    refine: u32,
) -> Result<Vec<u64>, Box<dyn Error>> {
    let mut scan = dataset.scan();
    scan.nearest("vector", query, K)?
        .distance_metric(metric)
        .use_index(probes.is_some())
        .project::<&str>(&[])?
        .with_row_id();
    if let Some(probes) = probes {
        scan.minimum_nprobes(probes).maximum_nprobes(probes);
    }
    if refine > 0 {
        scan.refine(refine);
    }
    let batch = scan.try_into_batch().await?;
    let rows = batch
        .column_by_name("_rowid")
        .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
        .ok_or("nearest-neighbor result lacks UInt64 row IDs")?;
    Ok(rows.values().to_vec())
}

fn read_queries(path: &str, limit: usize) -> Result<Vec<Float32Array>, Box<dyn Error>> {
    let mut queries = Vec::new();
    for batch in FileReader::try_new(File::open(path)?, None)? {
        let batch = batch?;
        let vectors = batch
            .column_by_name("vector")
            .and_then(|column| column.as_any().downcast_ref::<FixedSizeListArray>())
            .ok_or("query file requires a FixedSizeList vector column")?;
        for value in vectors.iter().take(limit - queries.len()) {
            let value = value.ok_or("null query vector")?;
            let query = value
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or("query vectors must be Float32")?;
            queries.push(query.clone());
        }
        if queries.len() == limit {
            break;
        }
    }
    if queries.is_empty() {
        return Err("no query vectors".into());
    }
    Ok(queries)
}

fn latency_summary(times: &mut [f64]) -> (f64, f64) {
    times.sort_unstable_by(f64::total_cmp);
    let rank = |percentile: usize| (times.len() * percentile).div_ceil(100) - 1;
    (times[rank(50)], times[rank(95)])
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [corpus, queries, metric, partitions, query_count] = args.as_slice() else {
        return Err(
            "expected corpus.arrow queries.arrow <cosine|dot> <partitions> <query_count>".into(),
        );
    };
    let metric: DistanceType = metric.as_str().try_into()?;
    if !matches!(metric, DistanceType::Cosine | DistanceType::Dot) {
        return Err("metric must be cosine or dot".into());
    }
    let partitions = partitions.parse::<usize>()?;
    let queries = read_queries(queries, query_count.parse()?)?;
    if partitions == 0 {
        return Err("partition count must be positive".into());
    }
    let dim = queries[0].len();
    let pq_subvectors = (1..=(dim / 4).max(1))
        .rev()
        .find(|count| dim.is_multiple_of(*count))
        .ok_or("could not choose PQ subvectors")?;

    let directory = tempfile::tempdir()?;
    let uri = directory
        .path()
        .to_str()
        .ok_or("scratch path must be UTF-8")?;
    let reader = FileReader::try_new(File::open(corpus)?, None)?;
    let mut dataset = Dataset::write(reader, uri, None).await?;
    if dataset.count_rows(None).await? < K {
        return Err("benchmark requires at least 10 corpus rows".into());
    }
    let mut truth = Vec::with_capacity(queries.len());
    let mut elapsed = Vec::with_capacity(queries.len());
    nearest(&dataset, &queries[0], metric, None, 0).await?;
    for query in &queries {
        let start = Instant::now();
        truth.push(nearest(&dataset, query, metric, None, 0).await?);
        elapsed.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let (p50, p95) = latency_summary(&mut elapsed);
    println!("index,bits,probes,refine,recall_at_10,p50_ms,p95_ms,build_seconds,index_bytes");
    println!("exact,0,0,0,1,{p50:.3},{p95:.3},0,0");

    let ivf = || IvfBuildParams::new(partitions);
    let configs = [
        (
            IndexType::IvfFlat,
            32,
            VectorIndexParams::with_ivf_flat_params(metric, ivf()),
        ),
        (
            IndexType::IvfPq,
            8,
            VectorIndexParams::with_ivf_pq_params(
                metric,
                ivf(),
                PQBuildParams {
                    num_bits: 8,
                    num_sub_vectors: pq_subvectors,
                    ..Default::default()
                },
            ),
        ),
        (
            IndexType::IvfRq,
            3,
            VectorIndexParams::with_ivf_rq_params(metric, ivf(), RQBuildParams::new(3)),
        ),
        (
            IndexType::IvfRq,
            4,
            VectorIndexParams::with_ivf_rq_params(metric, ivf(), RQBuildParams::new(4)),
        ),
        (
            IndexType::IvfTurboQuant,
            3,
            VectorIndexParams::with_ivf_turboquant_params(
                metric,
                ivf(),
                TurboQuantBuildParams { num_bits: 3 },
            ),
        ),
        (
            IndexType::IvfTurboQuant,
            4,
            VectorIndexParams::with_ivf_turboquant_params(
                metric,
                ivf(),
                TurboQuantBuildParams { num_bits: 4 },
            ),
        ),
    ];
    let mut probe_grid = vec![1, 4, 16, 64, partitions];
    probe_grid.retain(|value| *value <= partitions);
    probe_grid.sort_unstable();
    probe_grid.dedup();
    const NAME: &str = "benchmark_vector";
    for (kind, bits, params) in configs {
        let start = Instant::now();
        dataset
            .create_index(&["vector"], kind, Some(NAME.to_owned()), &params, false)
            .await?;
        let build_seconds = start.elapsed().as_secs_f64();
        let files = dataset.load_indices_by_name(NAME).await?;
        let bytes: u64 = files
            .iter()
            .map(|index| index.files.as_ref().ok_or("index file sizes unavailable"))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flat_map(|files| files.iter().map(|file| file.size_bytes))
            .sum();
        for &probes in &probe_grid {
            for refine in [0, 4, 8] {
                nearest(&dataset, &queries[0], metric, Some(probes), refine).await?;
                let mut matches = 0;
                elapsed.clear();
                for (query, expected) in queries.iter().zip(&truth) {
                    let start = Instant::now();
                    let neighbors = nearest(&dataset, query, metric, Some(probes), refine).await?;
                    elapsed.push(start.elapsed().as_secs_f64() * 1000.0);
                    matches += neighbors.iter().filter(|id| expected.contains(id)).count();
                }
                let recall = matches as f64 / (K * truth.len()) as f64;
                let (p50, p95) = latency_summary(&mut elapsed);
                println!(
                    "{kind},{bits},{probes},{refine},{recall:.4},{p50:.3},{p95:.3},{build_seconds:.3},{bytes}"
                );
            }
        }
        dataset.drop_index(NAME).await?;
    }
    Ok(())
}
