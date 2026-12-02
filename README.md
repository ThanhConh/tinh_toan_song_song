# pWord2Vec — Parallel Word2Vec (HogBatch)

C++ implementation of word2vec (Skip-gram + Negative Sampling) optimized for
multi-core CPUs, implementing the **HogBatch** parallel SGD described in
"[Parallelizing Word2Vec in Multi-Core and Many-Core Architectures](https://arxiv.org/abs/1611.06172)"
(NIPS 2016 workshop, Ji et al.). Developed based on the
[original word2vec](https://code.google.com/archive/p/word2vec/) from Google.

## License

All source code files are under [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).

## Repository structure

```
pWord2Vec.cpp                 # Main implementation (OpenMP, HogBatch)
pWord2Vec_mpi.cpp             # MPI distributed version
baselines/google-word2vec/    # Google word2vec baseline (word2vec.c)
data/                         # Dataset download scripts + evaluation data
  getText8.sh                 #   text8 (96 MB)
  getBillion.sh               #   1-billion-word benchmark
  evaluation/                 #   WordSim-353 + Google analogy questions
draw/                         # Plotting scripts (matplotlib)
  plot_throughput_speedup.py  #   Throughput + speedup bar charts
  plot_training_time.py       #   Training time line chart
  plot_embedding_quality.py   #   WordSim/Analogy quality charts
  plot_sensitivity.py         #   batch_size / negative sensitivity
results/                      # Experiment outputs (CSV summaries kept)
  sensitivity/                #   batch_size & negative CSV results
  throughput/                 #   Summary logs per thread count
  evaluation/                 #   summary.csv, analogy_by_category.csv
results.md                    # Full experiment log (tables + analysis)
evaluate_word2vec_embeddings.py  # WordSim-353 + Google Analogy evaluation
run_experiments.sh            # pWord2Vec benchmark: threads 1..16
run_google_v2.sh              # Google word2vec benchmark (3 runs, median)
run_sensitivity.sh            # batch_size/negative sweep 1..11
```

## Prerequisites

- **GCC 9+** (tested with GCC 13.3 on Ubuntu 24.04) with OpenMP
- **OpenBLAS** (optional, for BLAS build): `sudo apt-get install libopenblas-dev`
- **AOCL-BLIS** (optional, AMD-optimized): `conda install -c conda-forge aocl-blas blis`
- **Python 3.8+** with `numpy`, `scipy`, `matplotlib` (evaluation & plotting)
- `numactl` (multi-socket NUMA systems)

## Build

```bash
make                # builds: pWord2Vec (BLIS), pWord2Vec_openblas, pWord2Vec_noBLAS
make pWord2Vec      # AOCL-BLIS backend only (requires conda env with blis)
make pWord2Vec_noBLAS   # plain SIMD, no external BLAS
make clean
```

> **Note on backends:** The makefile defaults to AOCL-BLIS paths under
> `~/miniconda3/envs/myenv`. Edit `BLIS_INC`/`BLIS_LIB` in the makefile if
> your conda env is elsewhere. If you have neither OpenBLAS nor BLIS,
> build only `pWord2Vec_noBLAS`.

## Download data

```bash
cd data
./getText8.sh       # text8 corpus (~96 MB) — used in all benchmarks here
```

## Running pWord2Vec (single machine)

```bash
./pWord2Vec_noBLAS \
    -train data/text8 \
    -output results/embeddings/vectors.txt \
    -size 300 -window 5 -negative 5 -sample 1e-4 \
    -threads 8 -binary 0 -iter 5 -min-count 5 \
    -batch-size 11
```

Key parameters (defaults in parentheses):

| Flag | Meaning | Default |
|---|---|---|
| `-train` | Training corpus file | — |
| `-output` | Output embedding file (text format) | — |
| `-size` | Embedding dimension | 100 |
| `-window` | Context window radius | 5 |
| `-negative` | Negative samples per target | 5 |
| `-sample` | Frequent-word subsampling threshold | 1e-3 |
| `-threads` | OpenMP threads | 12 |
| `-iter` | Epochs over corpus | 5 |
| `-min-count` | Discard words below this count | 5 |
| `-batch-size` | HogBatch mini-batch size | 11 (= 2×window+1) |
| `-save-vocab` / `-read-vocab` | Persist/reuse vocabulary | — |

Tips:
- First run: add `-save-vocab vocab.txt`; later runs: `-read-vocab vocab.txt`
  to skip vocabulary reconstruction.
- On multi-socket machines, prefix with `numactl --interleave=all`.

## Running Google word2vec (baseline)

```bash
cd baselines/google-word2vec
make word2vec

./word2vec \
    -train ../../data/text8 \
    -output /tmp/google_vectors.txt \
    -size 300 -window 5 -negative 5 -sample 1e-4 \
    -threads 8 -cbow 0 -binary 0 -iter 5 -min-count 5
```

| Flag | Meaning | Default |
|---|---|---|
| `-train` / `-output` | Same as pWord2Vec | — |
| `-cbow` | 1 = CBOW, **0 = Skip-gram** (matches pWord2Vec) | 1 |
| `-hs` | Hierarchical softmax (0 = use negative sampling) | 0 |
| `-size`, `-window`, `-negative`, `-sample`, `-threads`, `-iter`, `-min-count` | Same meanings | — |

> **Important for fair comparison:** always pass `-cbow 0` (Skip-gram) so the
> baseline matches pWord2Vec's algorithm.

## Benchmark pipeline (reproduce results.md)

```bash
# 1. pWord2Vec throughput, threads 1..16
./run_experiments.sh

# 2. Google baseline, threads 1..16 (3 runs each, median)
./run_google_v2.sh

# 3. Sensitivity: batch_size 1..11, negative 1..11
./run_sensitivity.sh

# 4. Embedding quality (WordSim-353 + Google Analogy)
python3 evaluate_word2vec_embeddings.py \
    --google results/embeddings/google/text8_t8.txt \
    --hogbatch results/embeddings/text8_t8.txt

# 5. Plots
cd draw
python3 plot_throughput_speedup.py
python3 plot_training_time.py
python3 plot_embedding_quality.py
python3 plot_sensitivity.py
```

## Throughput computation

All numbers in `results.md` use **wall time** (never the in-log counter):

```
throughput = corpus_words × epochs / elapsed_seconds
           = 16,718,843 × 5 / elapsed        # for text8, 5 epochs
```

> Google word2vec's in-log `Words/thread/sec` uses `clock()` (summed CPU time
> of all threads), so it **shrinks** as threads grow and cannot be compared
> across thread counts. Always use the `Elapsed time` from `/usr/bin/time`.

## Results summary (AMD Ryzen 7 8845H, 16 threads)

| Threads | Google (M w/s) | pWord2Vec (M w/s) | Google speedup | pWord2Vec speedup |
|---:|---:|---:|---:|---:|
| 1  | 0.5313 | 0.1073 | 1.00x | 1.00x |
| 2  | 0.2244 | 0.2084 | 0.42x  | 1.94x |
| 4  | 0.4489 | 0.3483 | 0.84x  | 3.24x |
| 8  | 0.7545 | 0.4634 | 1.42x  | 4.32x |
| 16 | 1.0886 | 0.7035 | 2.05x  | 6.55x |

Key finding: pWord2Vec scales far better than Google word2vec (6.55x vs 2.05x
speedup at 16 threads), while embedding quality is on par (WordSim-353
ρ = 0.672 vs 0.674; Analogy 25.76% vs 25.42%). Full details in `results.md`.

