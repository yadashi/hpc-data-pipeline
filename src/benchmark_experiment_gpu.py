"""Standardised benchmark runner for the HPC data-pipeline project.

Examples (run from the repository root):

  # Import existing full-epoch rows and add the concurrently captured GPU log
  python src/benchmark_experiment.py \
      --import-legacy results/baseline_benchmark.csv \
      --gpu-log results/gpu_powermetrics_baseline.txt

  # Run a baseline (workers=0)
  python src/benchmark_experiment.py --workers 0 --epochs 1 --batch-size 32

  # Later, compare a worker configuration with the imported workers=0 baseline
  python src/benchmark_experiment.py --workers 2 --epochs 1 --batch-size 32

A worker-count speedup is calculated only when a matching full-epoch workers=0
run exists in results/experiment_metrics.csv. Matching uses dataset path/size,
epochs, images processed, batch size, seed, and device. The baseline run itself
is recorded as 1.0x.

GPU options added in this version (benchmark_experiment_gpu.py):

  --precision {fp32,bf16,fp16}   fp32 is the original behaviour (default).
                                 bf16/fp16 use torch.autocast on CUDA only.
  --channels-last                Use the channels_last memory layout (NHWC).

  # Example: the A100 setting found best so far, with bf16 and channels_last
  python src/benchmark_experiment_gpu.py --batch-size 128 --workers 6 \
      --prefetch-factor 2 --precision bf16 --channels-last \
      --output results/exp_bf16_cl.csv

Use a separate --output file per precision/layout setting. The CSV has two
extra columns (precision, channels_last), so it cannot be appended to a file
written by the original script. Speedup is matched on precision and
channels_last as well, so a workers=0 baseline with the same options is needed.

GPU telemetry is collected separately with macOS powermetrics because it
requires elevated permissions and reports system-level GPU activity. During
legacy import, --gpu-log attaches the selected log's samples above the supplied
active-residency threshold to the newest imported full-epoch baseline row.
"""

import argparse
import csv
import math
import os
import platform
import random
import re
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from real_dataset import RealImageDataset


DEFAULT_DATASET = "data/processed/cifar10/train"
DEFAULT_OUTPUT = "results/experiment_metrics.csv"

# Stable schema: one row represents one complete experiment invocation.
FIELDNAMES = [
    "run_id",
    "experiment_group",
    "dataset_path",
    "dataset_images",
    "images_processed",
    "full_epoch",
    "batch_size",
    "epochs",
    "steps_iterations",
    "workers",
    "prefetch_factor",
    "persistent_workers",
    "device",
    "precision",
    "channels_last",
    "seed",
    "total_time_sec",
    "mean_epoch_time_sec",
    "throughput_images_sec",
    "iterator_startup_sec",
    "data_waiting_sec",
    "model_computation_sec",
    "other_overhead_sec",
    "iterator_startup_percent",
    "data_waiting_percent",
    "compute_percent",
    "other_overhead_percent",
    "data_cost_per_image_ms",
    "compute_cost_per_image_ms",
    "iteration_time_all_inclusive_sec",
    "iteration_time_excluding_startup_sec",
    "average_training_loss",
    "speedup_vs_workers0",
    "speedup_reference_runs",
    "speedup_reference_time_sec",
    "system_cpu_avg_percent",
    "process_cpu_avg_percent",
    "process_rss_avg_mb",
    "process_rss_peak_mb",
    "system_ram_used_avg_percent",
    "system_ram_available_min_mb",
    "resource_samples",
    "gpu_log_path",
    "gpu_active_threshold_percent",
    "gpu_active_residency_avg_percent",
    "gpu_active_residency_median_percent",
    "gpu_active_residency_min_percent",
    "gpu_active_residency_max_percent",
    "gpu_frequency_avg_mhz",
    "gpu_power_avg_mw",
    "gpu_samples_used",
]

MATCH_FIELDS = (
    "dataset_path",
    "dataset_images",
    "images_processed",
    "batch_size",
    "epochs",
    "seed",
    "device",
    "precision",
    "channels_last",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a standardised ResNet-18 data-pipeline experiment."
    )
    parser.add_argument("--data", default=DEFAULT_DATASET)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2,
                        help="Used only when workers > 0 (default: 2)")
    parser.add_argument("--persistent-workers", action="store_true",
                        help="Keep DataLoader worker processes alive between epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="Compute precision; bf16/fp16 apply on CUDA only (default: fp32)")
    parser.add_argument("--channels-last", action="store_true",
                        help="Use the channels_last memory layout for model and inputs")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Smoke-test limit per epoch; 0 means a full epoch")
    parser.add_argument("--expected-images", type=int, default=50000,
                        help="Expected dataset size; use 0 to disable the check")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=50)

    # Import support prevents having to rerun already completed baseline epochs
    # just to obtain the expanded CSV schema.
    parser.add_argument("--import-legacy", metavar="CSV_PATH",
                        help="Import full-epoch rows from the previous baseline CSV")
    parser.add_argument("--gpu-log", metavar="LOG_PATH",
                        help="Optional powermetrics log to attach while importing legacy baseline rows")
    parser.add_argument("--attach-gpu-log", metavar="LOG_PATH",
                        help="Attach a powermetrics log to an existing experiment row (latest by default)")
    parser.add_argument("--attach-run-id", metavar="RUN_ID",
                        help="Optional exact run_id for --attach-gpu-log; otherwise the latest row is used")
    parser.add_argument("--gpu-active-threshold", type=float, default=50.0,
                        help="Use GPU samples above this active-residency threshold (default: 50%%)")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class GpuOptions:
    """Mixed precision (autocast) and channels_last, applied only where valid."""

    def __init__(self, precision, channels_last, device):
        self.device = device
        self.requested_precision = precision
        self.use_amp = precision != "fp32" and device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        self.precision = precision if self.use_amp else "fp32"
        # GradScaler is needed only for fp16; bf16 has the range of fp32.
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=(self.use_amp and precision == "fp16"))
        self.channels_last = bool(channels_last)
        if precision != "fp32" and not self.use_amp:
            print(f"WARNING: --precision {precision} ignored on {device.type}; using fp32.")
        if self.use_amp and precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bf16; use --precision fp16 or fp32.")

    def describe(self):
        return f"{self.precision}, channels_last={self.channels_last}"

    def prepare_model(self, model):
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)
        return model

    def move_batch(self, images, labels):
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        if self.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        return images, labels

    def step(self, model, criterion, optimizer, images, labels):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)
        self.scaler.update()
        return loss, outputs


class ResourceMonitor:
    """Periodically sample system CPU/RAM and this Python process's CPU/RSS."""

    def __init__(self, interval_seconds=1.0):
        self.interval = interval_seconds
        self.process = psutil.Process(os.getpid())
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def _sample_once(self):
        vm = psutil.virtual_memory()
        try:
            with self.process.oneshot():
                rss_mb = self.process.memory_info().rss / (1024 * 1024)
                process_cpu = self.process.cpu_percent(interval=None)
        except psutil.Error:
            rss_mb = float("nan")
            process_cpu = float("nan")
        self.samples.append({
            "system_cpu_percent": psutil.cpu_percent(interval=None),
            "process_cpu_percent": process_cpu,
            "process_rss_mb": rss_mb,
            "system_ram_used_percent": vm.percent,
            "system_ram_available_mb": vm.available / (1024 * 1024),
        })

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self._sample_once()

    def start(self):
        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)
        self._sample_once()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self._sample_once()
        return self.summary()

    def summary(self):
        def finite_values(key):
            return [s[key] for s in self.samples if np.isfinite(s[key])]

        def avg(items):
            return float(np.mean(items)) if items else ""

        def maximum(items):
            return float(np.max(items)) if items else ""

        def minimum(items):
            return float(np.min(items)) if items else ""

        system_cpu = finite_values("system_cpu_percent")
        process_cpu = finite_values("process_cpu_percent")
        rss = finite_values("process_rss_mb")
        ram_used = finite_values("system_ram_used_percent")
        ram_available = finite_values("system_ram_available_mb")
        return {
            "system_cpu_avg_percent": avg(system_cpu),
            "process_cpu_avg_percent": avg(process_cpu),
            "process_rss_avg_mb": avg(rss),
            "process_rss_peak_mb": maximum(rss),
            "system_ram_used_avg_percent": avg(ram_used),
            "system_ram_available_min_mb": minimum(ram_available),
            "resource_samples": len(self.samples),
        }


def append_rows(path, rows):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    is_new = not output.exists() or output.stat().st_size == 0

    if not is_new:
        with output.open("r", newline="") as handle:
            existing_header = next(csv.reader(handle), [])
        if existing_header != FIELDNAMES:
            raise ValueError(
                f"{output} already exists with a different CSV schema. "
                "Choose a new --output path rather than mixing schemas."
            )

    with output.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    file_path = Path(path)
    if not file_path.exists():
        return []
    with file_path.open("r", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def legacy_row_to_standard(old, dataset_path):
    """Convert one old per-epoch row to the new standard metric schema."""
    images = int(old["images_processed"])
    dataset_images = int(old["dataset_images"])
    batch_size = int(old["batch_size"])
    steps = math.ceil(images / batch_size)
    total = float(old["epoch_wall_time_sec"])
    startup = float(old["iterator_startup_sec"])
    data_wait = float(old["data_wait_sec"])
    compute = float(old["compute_sec"])
    other = float(old.get("other_overhead_sec") or max(0.0, total - startup - data_wait - compute))
    full = str(old.get("full_epoch", "")).strip().lower() in {"true", "1", "yes"}
    run_id = old.get("run_id") or datetime.now().astimezone().isoformat(timespec="seconds")
    workers = int(old.get("workers", 0))

    row = {field: "" for field in FIELDNAMES}
    row.update({
        "run_id": run_id,
        "experiment_group": "imported_legacy_baseline",
        "dataset_path": str(Path(dataset_path).resolve()),
        "dataset_images": dataset_images,
        "images_processed": images,
        "full_epoch": full,
        "batch_size": batch_size,
        # The existing shared results were one measured epoch per run.
        "epochs": 1,
        "steps_iterations": steps,
        "workers": workers,
        "prefetch_factor": "",
        "persistent_workers": False,
        "device": old.get("device", ""),
        "precision": "fp32",
        "channels_last": False,
        "seed": old.get("seed", ""),
        "total_time_sec": round(total, 4),
        "mean_epoch_time_sec": round(total, 4),
        "throughput_images_sec": round(images / total, 4) if total else "",
        "iterator_startup_sec": round(startup, 4),
        "data_waiting_sec": round(data_wait, 4),
        "model_computation_sec": round(compute, 4),
        "other_overhead_sec": round(other, 4),
        "iterator_startup_percent": round(startup / total * 100, 6) if total else "",
        "data_waiting_percent": round(data_wait / total * 100, 4) if total else "",
        "compute_percent": round(compute / total * 100, 4) if total else "",
        "other_overhead_percent": round(other / total * 100, 4) if total else "",
        "data_cost_per_image_ms": round(data_wait / images * 1000, 4) if images else "",
        "compute_cost_per_image_ms": round(compute / images * 1000, 4) if images else "",
        "iteration_time_all_inclusive_sec": round(total / steps, 6) if steps else "",
        "iteration_time_excluding_startup_sec": round((total - startup) / steps, 6) if steps else "",
        "average_training_loss": old.get("average_training_loss", ""),
        "speedup_vs_workers0": 1.0 if workers == 0 and full else "",
        "speedup_reference_runs": 1 if workers == 0 and full else 0,
        "speedup_reference_time_sec": round(total, 4) if workers == 0 and full else "",
        "system_cpu_avg_percent": old.get("system_cpu_avg_percent", ""),
        "process_cpu_avg_percent": old.get("process_cpu_avg_percent", ""),
        "process_rss_avg_mb": old.get("process_rss_avg_mb", ""),
        "process_rss_peak_mb": old.get("process_rss_peak_mb", ""),
        "system_ram_used_avg_percent": old.get("system_ram_used_avg_percent", ""),
        "system_ram_available_min_mb": old.get("system_ram_available_min_mb", ""),
        "resource_samples": old.get("resource_samples", ""),
    })
    return row


def parse_powermetrics_log(log_path, threshold_percent=50.0):
    """Summarise samples above a threshold to isolate the active training window.

    This is a threshold-based system GPU activity estimate, not per-process use.
    """
    text = Path(log_path).read_text(errors="replace")
    active = [float(x) for x in re.findall(
        r"GPU HW active residency:\s*([0-9.]+)%", text
    )]
    frequencies = [float(x) for x in re.findall(
        r"GPU HW active frequency:\s*([0-9.]+)\s*MHz", text
    )]
    powers = [float(x) for x in re.findall(
        r"GPU Power:\s*([0-9.]+)\s*mW", text
    )]
    if not active:
        raise ValueError(f"No GPU active-residency samples found in {log_path}")
    chosen_indices = [i for i, value in enumerate(active) if value > threshold_percent]
    if not chosen_indices:
        raise ValueError(
            f"No GPU samples exceeded {threshold_percent:.1f}%. "
            "Review the log or choose a lower --gpu-active-threshold."
        )
    chosen_active = [active[i] for i in chosen_indices]
    chosen_freq = [frequencies[i] for i in chosen_indices if i < len(frequencies)]
    chosen_power = [powers[i] for i in chosen_indices if i < len(powers)]
    return {
        "gpu_active_threshold_percent": threshold_percent,
        "gpu_active_residency_avg_percent": round(statistics.mean(chosen_active), 4),
        "gpu_active_residency_median_percent": round(statistics.median(chosen_active), 4),
        "gpu_active_residency_min_percent": round(min(chosen_active), 4),
        "gpu_active_residency_max_percent": round(max(chosen_active), 4),
        "gpu_frequency_avg_mhz": round(statistics.mean(chosen_freq), 2) if chosen_freq else "",
        "gpu_power_avg_mw": round(statistics.mean(chosen_power), 2) if chosen_power else "",
        "gpu_samples_used": len(chosen_active),
    }


def import_legacy(args):
    legacy_path = Path(args.import_legacy)
    if not legacy_path.exists():
        raise FileNotFoundError(f"Legacy CSV not found: {legacy_path}")

    existing = read_rows(args.output)
    known_ids = {row.get("run_id") for row in existing}
    imported = []
    with legacy_path.open("r", newline="") as handle:
        for old in csv.DictReader(handle):
            full = str(old.get("full_epoch", "")).strip().lower() in {"true", "1", "yes"}
            if not full:
                continue
            converted = legacy_row_to_standard(old, args.data)
            if converted["run_id"] not in known_ids:
                imported.append(converted)
                known_ids.add(converted["run_id"])

    if not imported:
        print("No new full-epoch legacy rows to import (partial smoke tests are skipped).")
        return

    if args.gpu_log:
        gpu_summary = parse_powermetrics_log(args.gpu_log, args.gpu_active_threshold)
        # The supplied GPU log belongs to the latest complete baseline run being
        # imported, so attach it only to the newest imported full-epoch row.
        newest = imported[-1]
        newest["gpu_log_path"] = str(Path(args.gpu_log))
        newest.update(gpu_summary)

    # Workers=0 rows are baselines. Imported worker rows, if any, are compared
    # against the mean of matching workers=0 measurements in this import batch.
    for row in imported:
        if int(row["workers"]) == 0 and row["full_epoch"]:
            row["speedup_vs_workers0"] = 1.0
            row["speedup_reference_runs"] = 1
            row["speedup_reference_time_sec"] = row["total_time_sec"]

    append_rows(args.output, imported)
    print(f"Imported {len(imported)} full-epoch row(s) into {args.output}.")
    print("Partial smoke-test rows were intentionally excluded.")
    if args.gpu_log:
        print("GPU log summary attached to the newest imported full-epoch row:")
        for key, value in gpu_summary.items():
            print(f"  {key}: {value}")


def find_matching_baselines(output_path, current):
    baselines = []
    for row in read_rows(output_path):
        try:
            is_baseline = int(row.get("workers", -1)) == 0
            is_full = str(row.get("full_epoch", "")).lower() == "true"
            match = all(str(row.get(key, "")) == str(current.get(key, ""))
                        for key in MATCH_FIELDS)
            if is_baseline and is_full and match:
                baselines.append(float(row["total_time_sec"]))
        except (TypeError, ValueError, KeyError):
            continue
    return baselines


def attach_gpu_log(args):
    output_path = Path(args.output)
    rows = read_rows(output_path)
    if not rows:
        raise FileNotFoundError(
            f"No experiment rows found in {output_path}. Run or import an experiment first."
        )

    if args.attach_run_id:
        matches = [row for row in rows if row.get("run_id") == args.attach_run_id]
        if not matches:
            raise ValueError(f"run_id not found in {output_path}: {args.attach_run_id}")
        target = matches[-1]
    else:
        target = rows[-1]

    gpu_summary = parse_powermetrics_log(args.attach_gpu_log, args.gpu_active_threshold)
    target["gpu_log_path"] = str(Path(args.attach_gpu_log))
    target.update({key: str(value) for key, value in gpu_summary.items()})

    # Write to a temporary file first so the existing results file is not left
    # partially written if the process is interrupted.
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_path)

    print(f"GPU telemetry attached to run: {target['run_id']}")
    print(f"Updated results: {output_path}")
    for key, value in gpu_summary.items():
        print(f"  {key}: {value}")


def run_experiment(args):
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative")
    if args.max_steps < 0 or args.log_interval < 1 or args.sample_interval <= 0:
        raise ValueError("max-steps must be >= 0; log-interval and sample-interval must be > 0")
    if args.prefetch_factor < 1:
        raise ValueError("prefetch-factor must be at least 1")
    if args.persistent_workers and args.workers == 0:
        raise ValueError("persistent-workers requires workers > 0")

    set_seed(args.seed)
    device = select_device()
    data_path = Path(args.data)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_path}")

    print("\n===== EXPERIMENT CONFIGURATION =====")
    print(f"Dataset: {data_path}")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Python platform: {platform.platform()}")
    print(f"Workers: {args.workers}")
    print(f"Prefetch factor: {args.prefetch_factor if args.workers else 'not applicable (workers=0)'}")
    print(f"Persistent workers: {args.persistent_workers if args.workers else False}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Seed: {args.seed}")
    gpu = GpuOptions(args.precision, args.channels_last, device)
    print(f"Precision / layout: {gpu.describe()}")

    print("\nIndexing dataset files...", flush=True)
    dataset = RealImageDataset(str(data_path))
    if len(dataset) == 0:
        raise RuntimeError("Dataset contains no readable JPG samples")
    if args.expected_images and len(dataset) != args.expected_images:
        raise ValueError(
            f"Expected {args.expected_images} images but found {len(dataset)}. "
            "Verify the dataset or pass --expected-images 0 intentionally."
        )

    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.workers,
        "pin_memory": (device.type == "cuda"),
        "generator": generator,
        "drop_last": False,
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
        loader_kwargs["persistent_workers"] = args.persistent_workers
    loader = DataLoader(**loader_kwargs)

    print("Initialising ResNet-18 model...", flush=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    model = gpu.prepare_model(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    # One synthetic training step warms up the model/device without consuming
    # a real dataset batch or changing the measured number of dataset images.
    model.train()
    print("\nWarming up model/device (excluded from measured run)...", flush=True)
    warm_images = torch.randn(args.batch_size, 3, 224, 224, device=device)
    warm_labels = torch.randint(0, 10, (args.batch_size,), device=device)
    warm_images, warm_labels = gpu.move_batch(warm_images, warm_labels)
    warm_loss, warm_outputs = gpu.step(model, criterion, optimizer, warm_images, warm_labels)
    synchronize(device)
    del warm_images, warm_labels, warm_outputs, warm_loss
    generator.manual_seed(args.seed)

    dataset_path_key = str(data_path.resolve())
    run_id = datetime.now().astimezone().isoformat(timespec="microseconds")
    experiment_group = (f"{data_path.name}_{args.batch_size}_seed{args.seed}"
                        f"_{gpu.precision}{'_cl' if gpu.channels_last else ''}")
    monitor = ResourceMonitor(args.sample_interval)
    monitor.start()

    total_images = 0
    total_steps = 0
    total_loss = 0.0
    startup_total = 0.0
    data_wait_total = 0.0
    compute_total = 0.0
    epoch_wall_times = []
    planned_batches_per_epoch = min(args.max_steps, len(loader)) if args.max_steps else len(loader)
    planned_steps = planned_batches_per_epoch * args.epochs

    print(f"\nStarting experiment: {planned_steps:,} batches planned.", flush=True)
    run_start = time.perf_counter()
    model.train()

    for epoch_index in range(args.epochs):
        epoch_start = time.perf_counter()
        iterator_start = time.perf_counter()
        iterator = iter(loader)
        startup = time.perf_counter() - iterator_start
        startup_total += startup

        batches_this_epoch = 0
        while args.max_steps == 0 or batches_this_epoch < args.max_steps:
            data_start = time.perf_counter()
            try:
                images, labels = next(iterator)
            except StopIteration:
                break
            data_wait_total += time.perf_counter() - data_start

            compute_start = time.perf_counter()
            images, labels = gpu.move_batch(images, labels)
            loss, outputs = gpu.step(model, criterion, optimizer, images, labels)
            synchronize(device)
            batch_loss = float(loss.detach().item())
            compute_total += time.perf_counter() - compute_start

            batch_images = int(images.size(0))
            total_images += batch_images
            total_steps += 1
            batches_this_epoch += 1
            total_loss += batch_loss

            if (total_steps == 1 or total_steps % args.log_interval == 0
                    or total_steps == planned_steps):
                elapsed = time.perf_counter() - run_start
                rate = total_images / elapsed if elapsed > 0 else 0.0
                print(
                    f"Progress: epoch {epoch_index + 1}/{args.epochs}, "
                    f"batch {batches_this_epoch:,}/{planned_batches_per_epoch:,} | "
                    f"images {total_images:,} | elapsed {elapsed:.1f}s | "
                    f"throughput {rate:.2f} images/s | loss {batch_loss:.4f}",
                    flush=True,
                )
            del images, labels, outputs, loss

        synchronize(device)
        epoch_wall_times.append(time.perf_counter() - epoch_start)
        print(
            f"Epoch {epoch_index + 1} complete: "
            f"{batches_this_epoch:,} batches, {sum(epoch_wall_times):.2f}s cumulative.",
            flush=True,
        )

    resources = monitor.stop()
    total_time = sum(epoch_wall_times)
    run_wall_time = time.perf_counter() - run_start
    if total_steps == 0 or total_images == 0:
        raise RuntimeError("No batches were processed")

    other = max(0.0, total_time - startup_total - data_wait_total - compute_total)
    average_loss = total_loss / total_steps
    throughput = total_images / total_time if total_time > 0 else 0.0
    full_epoch = (
        args.max_steps == 0 and total_images == len(dataset) * args.epochs
    )

    percentages = {
        "startup": startup_total / total_time * 100 if total_time else 0.0,
        "data": data_wait_total / total_time * 100 if total_time else 0.0,
        "compute": compute_total / total_time * 100 if total_time else 0.0,
        "other": other / total_time * 100 if total_time else 0.0,
    }

    current_match = {
        "dataset_path": dataset_path_key,
        "dataset_images": len(dataset),
        "images_processed": total_images,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "device": str(device),
        "precision": gpu.precision,
        "channels_last": gpu.channels_last,
    }
    speedup = 1.0 if args.workers == 0 and full_epoch else ""
    reference_runs = 1 if args.workers == 0 and full_epoch else 0
    reference_time = total_time if args.workers == 0 and full_epoch else ""
    if args.workers > 0 and full_epoch:
        reference_times = find_matching_baselines(args.output, current_match)
        if reference_times:
            reference_time = statistics.mean(reference_times)
            speedup = reference_time / total_time if total_time else ""
            reference_runs = len(reference_times)

    row = {field: "" for field in FIELDNAMES}
    row.update({
        "run_id": run_id,
        "experiment_group": experiment_group,
        "dataset_path": dataset_path_key,
        "dataset_images": len(dataset),
        "images_processed": total_images,
        "full_epoch": full_epoch,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "steps_iterations": total_steps,
        "workers": args.workers,
        "prefetch_factor": args.prefetch_factor if args.workers else "",
        "persistent_workers": args.persistent_workers if args.workers else False,
        "device": str(device),
        "precision": gpu.precision,
        "channels_last": gpu.channels_last,
        "seed": args.seed,
        "total_time_sec": round(total_time, 4),
        "mean_epoch_time_sec": round(statistics.mean(epoch_wall_times), 4),
        "throughput_images_sec": round(throughput, 4),
        "iterator_startup_sec": round(startup_total, 4),
        "data_waiting_sec": round(data_wait_total, 4),
        "model_computation_sec": round(compute_total, 4),
        "other_overhead_sec": round(other, 4),
        "iterator_startup_percent": round(percentages["startup"], 6),
        "data_waiting_percent": round(percentages["data"], 4),
        "compute_percent": round(percentages["compute"], 4),
        "other_overhead_percent": round(percentages["other"], 4),
        "data_cost_per_image_ms": round(data_wait_total / total_images * 1000, 4),
        "compute_cost_per_image_ms": round(compute_total / total_images * 1000, 4),
        "iteration_time_all_inclusive_sec": round(total_time / total_steps, 6),
        "iteration_time_excluding_startup_sec": round((total_time - startup_total) / total_steps, 6),
        "average_training_loss": round(average_loss, 6),
        "speedup_vs_workers0": round(speedup, 4) if speedup != "" else "",
        "speedup_reference_runs": reference_runs,
        "speedup_reference_time_sec": round(reference_time, 4) if reference_time != "" else "",
        "system_cpu_avg_percent": round(resources["system_cpu_avg_percent"], 2) if resources["system_cpu_avg_percent"] != "" else "",
        "process_cpu_avg_percent": round(resources["process_cpu_avg_percent"], 2) if resources["process_cpu_avg_percent"] != "" else "",
        "process_rss_avg_mb": round(resources["process_rss_avg_mb"], 2) if resources["process_rss_avg_mb"] != "" else "",
        "process_rss_peak_mb": round(resources["process_rss_peak_mb"], 2) if resources["process_rss_peak_mb"] != "" else "",
        "system_ram_used_avg_percent": round(resources["system_ram_used_avg_percent"], 2) if resources["system_ram_used_avg_percent"] != "" else "",
        "system_ram_available_min_mb": round(resources["system_ram_available_min_mb"], 2) if resources["system_ram_available_min_mb"] != "" else "",
        "resource_samples": resources["resource_samples"],
    })

    append_rows(args.output, [row])
    print("\n===== STANDARDISED EXPERIMENT RESULTS =====")
    print(f"Images processed: {total_images}")
    print(f"Precision / layout: {gpu.describe()}")
    print(f"Batch size / epochs / steps: {args.batch_size} / {args.epochs} / {total_steps}")
    print(f"Full epoch(s): {full_epoch}")
    print(f"Total measured time: {total_time:.2f} sec")
    print(f"Mean epoch time: {statistics.mean(epoch_wall_times):.2f} sec")
    print(f"Throughput: {throughput:.2f} images/sec")
    print(f"Iterator startup: {startup_total:.4f} sec ({percentages['startup']:.4f}%)")
    print(f"Data waiting: {data_wait_total:.2f} sec ({percentages['data']:.2f}%)")
    print(f"Model computation: {compute_total:.2f} sec ({percentages['compute']:.2f}%)")
    print(f"Other overhead: {other:.2f} sec ({percentages['other']:.2f}%)")
    print(f"Data cost/image: {data_wait_total / total_images * 1000:.4f} ms")
    print(f"Compute cost/image: {compute_total / total_images * 1000:.4f} ms")
    print(f"Iteration time, all-inclusive: {total_time / total_steps:.6f} sec")
    print(f"Iteration time, excluding startup: {(total_time - startup_total) / total_steps:.6f} sec")
    print(f"Average training loss (batch mean): {average_loss:.6f}")
    print(f"Speedup vs workers=0: {speedup if speedup != '' else 'not available (matching baseline missing)'}")
    print(f"Python resource samples: {resources['resource_samples']}")
    print(f"CSV appended: {args.output}")
    if args.max_steps > 0:
        print("NOTE: Partial-epoch smoke test. Do not use this row for final speedup comparisons.")
    if args.workers > 0 and not reference_runs:
        print("NOTE: Run/import a matching full-epoch workers=0 baseline first to calculate speedup.")
    print(f"Run wall time (including between-epoch overhead): {run_wall_time:.2f} sec")


def main():
    args = parse_args()
    if args.import_legacy and args.attach_gpu_log:
        raise ValueError("Use --gpu-log with --import-legacy, or --attach-gpu-log separately.")
    if args.attach_run_id and not args.attach_gpu_log:
        raise ValueError("--attach-run-id requires --attach-gpu-log.")
    if args.import_legacy:
        import_legacy(args)
    elif args.attach_gpu_log:
        attach_gpu_log(args)
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
