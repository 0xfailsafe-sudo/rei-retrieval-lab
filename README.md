# REI Retrieval Lab

A small, reproducible comparison of filtered cosine-similarity search using an
in-memory exact NumPy matrix, ChromaDB and Qdrant. It grew out of **REI
(Research & Engineering Intelligence)**, an experimental local AI system.

**Question:** for a modest, frequently searched collection of vectors, is a
vector database necessarily faster than a simple, exact in-memory search?
Can we preserve the results while reducing retrieval latency?

This repository is standalone and uses **only generated synthetic data**. No
conversation logs, real embeddings, model weights, credentials, private
configuration or REI installation are required or included.

## Quick start

Python 3.12 is recommended. From the repository directory, create and activate
an isolated environment (PowerShell on Windows: `.venv\Scripts\Activate.ps1`;
Linux/macOS: `source .venv/bin/activate`).

```sh
python -m venv .venv
python -m pip install -r requirements.txt
python benchmark.py
```

The default run compares exact float32 matrix search and a deliberately simple
JSON-decoding/scalar cosine baseline. It generates 6,144 normalized vectors
with 1,024 dimensions, 32 filtered queries, and 8 paired scalar measurements.
The scalar baseline includes per-vector JSON decoding and checksum validation;
it is not a tuned vector database competitor.

For a quick smoke test:

```sh
python benchmark.py --records 768 --dimensions 64 --queries 8 --scalar-queries 2
python -m unittest -v
```

## Compare all four search modes

Install the optional ChromaDB dependency.

```sh
python -m pip install -r requirements-chroma.txt
```

For Qdrant, run your own dedicated local test server. One option is the
[official Qdrant Docker image](https://hub.docker.com/r/qdrant/qdrant):

```sh
docker run --rm --name rei-retrieval-lab -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.18.3
```

With the server running, execute the benchmark in a second terminal:

```sh
python benchmark.py --chroma --qdrant --output results.json
```

Replace the Docker tag with a locally supported version if needed and record
the actual version in your report. The original measurements used Qdrant
1.18.3, ChromaDB 1.5.9 and NumPy 2.5.5. The dependency files provide supported
major-version ranges rather than claiming reproducibility across every
combination. To reproduce a historical environment, pin these versions where
available.

Qdrant requests are sent only to `127.0.0.1` on a configurable port, with
redirects and proxies disabled. The benchmark creates a unique synthetic
collection and deletes it when finished; it never uses an existing collection
name. Do not use a production server. The ChromaDB instance uses a new
temporary directory with anonymized telemetry disabled and does not request
an embedding model. No prebuilt binaries or datasets are distributed.
Stop the dedicated Qdrant container with Ctrl+C when finished.

## Method

- Deterministic clustered synthetic vectors: seed 32790, 64 cluster anchors,
  Gaussian noise, normalized float32 vectors.
- Queries are small perturbations of existing vectors, filtered by a synthetic
  owner and sometimes by role, file or revision. This is a deliberately
  controlled workload, not a representative sample of all semantic searches.
- Ground truth is computed independently using normalized float64 cosine
  similarity. The exact float32 matrix scores every eligible candidate.
- ChromaDB performs local persistent cosine search; Qdrant uses its HTTP
  server interface in both exact and approximate modes. Qdrant indexing and
  payload fields are configured explicitly. The report records whether
  indexing reached the readiness threshold; an approximate-mode request can
  still use a scan depending on the filter and planner.
- Every stored vector and payload is read back before timing. Timed database
  calls include filtering, transport and payload checks; matrix timings include
  filter construction and ranking. Building indexes, deserializing and
  validating a matrix, and readback are outside the query timers.
- Backend order rotates per query. The first query is measured separately but
  remains in the all-query p50/p95 table. These are first queries *after*
  setup/readback, not disk-cold measurements.
- Recall@k is the fraction of oracle top-k IDs returned, not a measurement of
  language-model quality. We also check filter boundaries, duplicates,
  top-1 correctness and normalized score error. Exact arms fail if recall,
  top-1 correctness or score tolerance fails. p95 uses the nearest-rank
  percentile; p50 is the median.
- The scalar baseline is paired with the first eight queries (the number is
  configurable); comparisons use the median of per-query latency ratios.

The code is a standalone adaptation of the original synthetic experiment
with renamed synthetic identifiers and English document labels; it preserves
the vector-generation distribution, seed, filters and ranking method.
It is not a copy of the full internal retrieval implementation.

## Historical measurements

These are the observed results from the original native Windows synthetic
experiment on a Ryzen 9 5950X, with two CPU threads requested, 6,144 vectors,
1,024 dimensions and 32 queries (8 for the scalar baseline).

| Method | Median | p95 | Mean top-10 recall |
|---|---:|---:|---:|
| JSON decode + scalar cosine (8 queries) | 590.71 ms | 1,684.22 ms | 100% |
| Exact float32 RAM matrix | 6.60 ms | 9.06 ms | 100% |
| ChromaDB | 11.48 ms | 14.01 ms | 100% |
| Qdrant server (exact) | 4.83 ms | 27.56 ms | 100% |
| Qdrant server (approximate enabled) | 4.18 ms | 27.41 ms | 100% |

Qdrant had the fastest median, but the exact matrix had the lowest p95 in
this particular run. The matrix's median paired speedup over the scalar JSON
baseline was **84.30×**. The float32 vector matrix itself occupied exactly
24 MiB. This is the matrix storage, not peak process memory.

One separate, private real-data experiment in REI tested an optimized
retrieval path against its existing JSON-based search using 6,057 vectors
and eight paired queries:

- Initial prototype: 11.51 s → 1.84 s (6.25×), with eight of eight paired
  results identical in ranking, citations and coverage.
- Later bounded-cache design: 10.41 s → 2.37 s (4.41×) on eight paired queries,
  retaining identical results and reducing accounted cache memory from
  approximately 339 MiB to 29.6 MiB.

These real-data figures are aggregate historical observations, **not results
reproduced by this repository**. They measure a different, larger retrieval
path than the synthetic vector-only table, and neither its data nor the
production implementation is included. No claim is made that the benchmark
reproduces the bounded-cache memory result. No migration to Qdrant or
replacement of a production database is implied.

## Limitations

This is a local benchmark, not a general database ranking. Results depend on
hardware, BLAS implementation, database version, indexing settings, data
distribution, filter selectivity, concurrency and caching. The generated
queries favor a controlled set of known neighbors; 100% recall in this run
does not establish 100% recall on other workloads or a general quality
advantage. The benchmark is sequential and does not measure concurrent
throughput, durable update semantics, operational costs or end-to-end
retrieval-augmented generation. A matrix is attractive for small working sets
that fit comfortably in RAM; databases provide features that this benchmark
does not measure.

A fresh validation of this standalone adaptation on Linux with NumPy 2.3.5
recovered all 32 top-1 matches and achieved 100% top-10 recall with the
6,144 × 1,024 matrix; median 7.40 ms and p95 9.02 ms. The median paired
speedup over the scalar JSON baseline was 69.86×. All seven unit tests
passed. The optional database arms were not re-run in this validation
(their original Windows measurements appear above).

See [historical-results.json](historical-results.json) for the sanitized
historical synthetic measurements. Fresh measurements are generated locally
by the CLI and should be reported with their environment details.

## Dependencies and license

Project code: Apache License 2.0; see [LICENSE](LICENSE).

The project uses separately installed dependencies, which retain their
respective licenses:

- [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), BSD 3-Clause.
- [ChromaDB](https://github.com/chroma-core/chroma/blob/main/LICENSE),
  Apache 2.0.
- [Qdrant](https://github.com/qdrant/qdrant/blob/master/LICENSE),
  Apache 2.0.

No external source trees or executables are bundled here. Optional ChromaDB
and Qdrant clients are not required for the pure matrix/scalar benchmark.
