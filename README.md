# HPC Data Pipeline — PyTorch DataLoader Benchmarking & Optimization

A benchmarking and profiling suite for measuring and eliminating data-loading bottlenecks in PyTorch image-classification training pipelines (CIFAR-10 → ResNet-18).

The project quantifies how **parallel DataLoader workers**, **prefetching**, **persistent workers**, **decoded-image caching** (`memory` / `mmap`), and **CUDA GPU optimizations** (`bf16`/`fp16` autocast and `channels_last`) affect epoch time, throughput, CPU/RAM usage, and Amdahl's Law scaling across CPU, Apple Silicon (MPS), and NVIDIA CUDA environments.

---

## Repository Structure

```text
hpc-data-pipeline/
├── data/
│   ├── raw/                     # Raw CIFAR-10 Python batches
│   └── processed/               # Class-folder JPGs (e.g. data/processed/cifar10/train)
├── src/
│   ├── real_dataset.py          # Uncached JPG Dataset (PIL decode + 224x224 resize per epoch)
│   ├── cached_dataset.py        # Decoded uint8 .npy cache Dataset (memory & mmap modes)
│   ├── dataset.py               # Synthetic dataset for dataloader microbenchmarks
│   ├── model.py                 # ResNet-18 model definition
│   ├── train.py                 # Minimal ResNet-18 training & validation script
│   ├── check_environment.py     # Verify PyTorch, Torchvision, and CPU/MPS/CUDA device
│   ├── capture_environment.py   # Save hardware/software metadata to results/environment.json
│   ├── convert_cifar10.py       # Convert a CIFAR-10 subset to JPGs
│   ├── convert_full_cifar10.py  # Convert all 50,000 CIFAR-10 training images to JPGs
│   ├── verify_full_dataset.py   # Verify converted dataset structure and counts
│   ├── profile_pipeline.py      # Pipeline timing breakdown
│   ├── profile_pipeline_cmd.py  # CLI pipeline profiler (startup, data wait, compute)
│   ├── profile_torch.py         # PyTorch Profiler (CPU operators & named training regions)
│   ├── benchmark_experiment.py  # Standardized benchmark runner (CPU / MPS / CUDA)
│   ├── benchmark_experiment_gpu.py # GPU runner adding --precision and --channels-last
│   ├── analyze_results.py       # Generate summary tables, Amdahl analysis, and PNG charts
│   ├── consolidate_results.py   # Combine team results / Colab zips into one comparison
│   ├── colab_benchmark.ipynb    # Google Colab CPU/MPS-style benchmark notebook
│   └── colab_benchmark_gpu.ipynb# Google Colab GPU benchmark notebook
├── run_benchmark_final.sh       # Resumable matrix runner -> results/benchmark_final.csv
└── requirements.txt             # Core Python dependencies
```

---

## Setup & Installation

1. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** Analysis and plotting scripts (`src/analyze_results.py`, `src/consolidate_results.py`, and `run_benchmark_final.sh`) also require `pandas` and `matplotlib`:
   > ```bash
   > pip install pandas matplotlib
   > ```

3. **Verify your PyTorch environment:**

   ```bash
   python src/check_environment.py
   ```

---

## Dataset Preparation

Place the CIFAR-10 Python batches under `data/raw/cifar10/cifar-10-batches-py/`, then convert the full 50,000-image training set into class-organized JPGs under `data/processed/cifar10/train/`:

```bash
python src/convert_full_cifar10.py
python src/verify_full_dataset.py
```

---

## Usage

### 1. Profile the Pipeline

Measure time spent in iterator startup, data waiting, and model computation:

```bash
python src/profile_pipeline_cmd.py --max-steps 50 --epochs 3 --batch 32 --workers 0
```

Record CPU-side PyTorch operator traces and named training regions (`02_device_transfer`, `03_forward`, `04_loss`, `05_backward`, `06_optimizer_step`):

```bash
python src/profile_torch.py --batch-size 32 --workers 0 --steps 20 --warmup-steps 3
```

### 2. Run Individual Benchmarks

**Standard runner (`CPU` / `MPS` / `CUDA`):**

```bash
# Baseline (single-process loading)
python src/benchmark_experiment.py --workers 0 --epochs 1 --batch-size 32

# Parallel workers
python src/benchmark_experiment.py --workers 4 --epochs 1 --batch-size 32
```

**CUDA GPU runner with mixed precision and NHWC layout:**

```bash
python src/benchmark_experiment_gpu.py \
    --batch-size 128 --workers 6 --prefetch-factor 2 \
    --precision bf16 --channels-last \
    --output results/exp_bf16_cl.csv
```

### 3. Run the Full Benchmark Matrix

`run_benchmark_final.sh` runs a standardized matrix (worker sweep `0/1/2/4/8`, `mmap` decoded-image cache, `persistent_workers`, and `prefetch_factor`) and writes all results to `results/benchmark_final.csv`. It is resumable and skips configurations that already have enough completed full-epoch rows.

```bash
./run_benchmark_final.sh --dry-run   # Preview what will run or be skipped
./run_benchmark_final.sh             # Run missing configurations
REPEATS=3 ./run_benchmark_final.sh   # Run 3 repeats per configuration
```

Optionally record your machine's hardware/software metadata alongside the CSV:

```bash
python src/capture_environment.py --participant "<Name>" --machine "Apple M1 8 GB (MPS)"
```

### 4. Analyze & Consolidate Results

**Single-machine report & charts** (outputs to `results/final_report/`):

```bash
python src/analyze_results.py --input results/benchmark_final.csv
```

Generates `summary_table.csv`, `summary.md`, and four charts:
- `01_worker_scaling.png` — throughput vs. DataLoader workers + Amdahl ceiling
- `02_time_breakdown.png` — epoch time breakdown per configuration
- `03_technique_comparison.png` — techniques and combinations vs. baseline
- `04_resource_usage.png` — process CPU and peak RAM per configuration

**Multi-machine team comparison** (outputs to `results/consolidated/`):

```bash
python src/consolidate_results.py results/ team/hpc_results_member1.zip team/hpc_results_member2.zip
```

---

## Optimization Techniques Evaluated

- **Parallel Data Loading (`--workers`)**: Offloads JPEG decoding and `224x224` resizing/normalization to background worker processes.
- **Prefetching (`--prefetch-factor`)**: Controls how many batches each worker queues ahead of training.
- **Persistent Workers (`--persistent-workers`)**: Keeps worker processes alive across epochs to avoid respawn overhead.
- **Decoded-Image Caching (`src/cached_dataset.py`)**: Decodes all 50,000 CIFAR-10 JPGs once into a `uint8` `.npy` array (`~147 MiB` at `32x32x3`) under `data/cache/`. Supports `memory` (in-RAM per process) and `mmap` (OS page-cache shared across workers).
- **CUDA Optimizations (`src/benchmark_experiment_gpu.py`)**: Evaluates `torch.autocast` (`fp16` / `bf16`) and `channels_last` (NHWC) memory layout.
