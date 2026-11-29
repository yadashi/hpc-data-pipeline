"""Reliable single-epoch training baseline for the HPC data-pipeline project.

Run from the repository root:
    python src/baseline_benchmark.py --workers 0 --epochs 1 --batch-size 32

Use --max-steps 2 only for a short smoke test. Do not use smoke-test results
in the final performance comparison.
"""

import argparse
import csv
import os
import platform
import random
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
DEFAULT_RESULTS = "results/baseline_benchmark.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure a reproducible ResNet-18 training baseline."
    )
    parser.add_argument("--data", default=DEFAULT_DATASET,
                        help=f"Processed CIFAR-10 folder (default: {DEFAULT_DATASET})")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Number of complete epochs to measure (default: 1)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0,
                        help="Keep at 0 for the baseline phase")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Maximum batches per epoch; 0 means a full epoch")
    parser.add_argument("--expected-images", type=int, default=50000,
                        help="Expected full training-set size; use 0 to disable the check")
    parser.add_argument("--output", default=DEFAULT_RESULTS)
    parser.add_argument("--sample-interval", type=float, default=1.0,
                        help="CPU/RAM sampling interval in seconds")
    parser.add_argument("--log-interval", type=int, default=50,
                        help="Print training progress every N batches (default: 50)")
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
    """Wait for queued accelerator work so timings reflect completed work."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class ResourceMonitor:
    """Sample system CPU and RAM plus this Python process's CPU/RSS usage."""

    def __init__(self, interval_seconds=1.0):
        self.interval = interval_seconds
        self.process = psutil.Process(os.getpid())
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def _sample_once(self):
        virtual_memory = psutil.virtual_memory()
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
            "system_ram_used_percent": virtual_memory.percent,
            "system_ram_available_mb": virtual_memory.available / (1024 * 1024),
        })

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self._sample_once()

    def start(self):
        # Prime psutil's interval-based CPU counters before background sampling.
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
        if not self.samples:
            return {
                "system_cpu_avg_percent": float("nan"),
                "process_cpu_avg_percent": float("nan"),
                "process_rss_avg_mb": float("nan"),
                "process_rss_peak_mb": float("nan"),
                "system_ram_used_avg_percent": float("nan"),
                "system_ram_available_min_mb": float("nan"),
                "resource_samples": 0,
            }

        def values(key):
            return [s[key] for s in self.samples if np.isfinite(s[key])]

        system_cpu = values("system_cpu_percent")
        process_cpu = values("process_cpu_percent")
        rss = values("process_rss_mb")
        ram_used = values("system_ram_used_percent")
        ram_available = values("system_ram_available_mb")

        mean = lambda items: float(np.mean(items)) if items else float("nan")
        maximum = lambda items: float(np.max(items)) if items else float("nan")
        minimum = lambda items: float(np.min(items)) if items else float("nan")

        return {
            "system_cpu_avg_percent": mean(system_cpu),
            "process_cpu_avg_percent": mean(process_cpu),
            "process_rss_avg_mb": mean(rss),
            "process_rss_peak_mb": maximum(rss),
            "system_ram_used_avg_percent": mean(ram_used),
            "system_ram_available_min_mb": minimum(ram_available),
            "resource_samples": len(self.samples),
        }


def warm_up(model, optimizer, criterion, device, batch_size):
    """Warm up the model/device without consuming a real dataset batch."""
    model.train()
    print("Warm-up: allocating a synthetic batch...", flush=True)
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 10, (batch_size,), device=device)

    print("Warm-up: running forward pass...", flush=True)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(images)
    loss = criterion(outputs, labels)

    print("Warm-up: running backward pass...", flush=True)
    loss.backward()

    print("Warm-up: applying optimizer update and synchronising device...", flush=True)
    optimizer.step()
    synchronize(device)
    del images, labels, outputs, loss
    print("Warm-up complete.", flush=True)


def append_csv(path, rows):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    write_header = not output_path.exists() or output_path.stat().st_size == 0

    with output_path.open("a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative")
    if args.max_steps < 0:
        raise ValueError("max-steps must be 0 or greater")
    if args.sample_interval <= 0:
        raise ValueError("sample-interval must be greater than zero")
    if args.log_interval < 1:
        raise ValueError("log-interval must be at least 1")
    if args.workers != 0:
        raise ValueError("Phase 1 baseline must use --workers 0")

    set_seed(args.seed)
    device = select_device()
    data_path = Path(args.data)
    if not data_path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_path}. Run the CIFAR-10 conversion "
            "and verification steps first."
        )

    print("\n===== BASELINE CONFIGURATION =====")
    print(f"Dataset: {data_path}")
    print(f"Device: {device}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Python platform: {platform.platform()}")
    print(f"Workers: {args.workers}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Seed: {args.seed}")
    print(f"Max steps per epoch: {args.max_steps or 'full epoch'}")

    print("\nIndexing dataset files...", flush=True)
    dataset = RealImageDataset(str(data_path))
    if len(dataset) == 0:
        raise RuntimeError("The dataset contains no readable JPG samples.")
    if args.expected_images and len(dataset) != args.expected_images:
        raise ValueError(
            f"Expected {args.expected_images} images but found {len(dataset)}. "
            "Verify the dataset before running the baseline, or explicitly set "
            "--expected-images 0 if a different dataset size is intentional."
        )

    print("Preparing DataLoader...", flush=True)
    loader_generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=loader_generator,
        drop_last=False,
    )

    print("Initialising ResNet-18 model...", flush=True)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    print(f"Dataset images: {len(dataset)}")
    print(f"Batches per full epoch: {len(loader)}")
    print("\nWarming up model/device (not included in benchmark)...", flush=True)
    warm_up(model, optimizer, criterion, device, args.batch_size)

    # Reset the DataLoader generator so the measured data order is reproducible.
    loader_generator.manual_seed(args.seed)
    model.train()

    run_id = datetime.now().astimezone().isoformat(timespec="seconds")
    rows = []

    for epoch_index in range(args.epochs):
        monitor = ResourceMonitor(args.sample_interval)
        monitor.start()

        total_images = 0
        total_batches = 0
        total_loss = 0.0
        data_wait_seconds = 0.0
        compute_seconds = 0.0

        epoch_start = time.perf_counter()
        iterator_start = time.perf_counter()
        iterator = iter(loader)
        iterator_startup_seconds = time.perf_counter() - iterator_start

        planned_batches = min(args.max_steps, len(loader)) if args.max_steps else len(loader)

        print(
            f"\nStarting epoch {epoch_index + 1}/{args.epochs}: "
            f"{planned_batches} batches planned. "
            f"Progress will be printed every {args.log_interval} batches.",
            flush=True,
        )

        while args.max_steps == 0 or total_batches < args.max_steps:
            data_start = time.perf_counter()
            try:
                images, labels = next(iterator)
            except StopIteration:
                break
            data_wait_seconds += time.perf_counter() - data_start

            compute_start = time.perf_counter()
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            synchronize(device)

            batch_loss = loss.detach().item()
            compute_seconds += time.perf_counter() - compute_start

            total_images += images.size(0)
            total_batches += 1
            total_loss += batch_loss

            # Print the first batch, then periodic updates, and always the final batch.
            if (
                total_batches == 1
                or total_batches % args.log_interval == 0
                or total_batches == planned_batches
            ):
                elapsed = time.perf_counter() - epoch_start
                progress_percent = total_batches / planned_batches * 100
                current_throughput = total_images / elapsed if elapsed > 0 else 0.0
                print(
                    f"Progress: batch {total_batches:,}/{planned_batches:,} "
                    f"({progress_percent:.1f}%) | "
                    f"images {total_images:,}/{len(dataset):,} | "
                    f"elapsed {elapsed:.1f}s | "
                    f"avg throughput {current_throughput:.1f} images/s | "
                    f"loss {batch_loss:.4f} | "
                    f"data wait {data_wait_seconds:.1f}s | "
                    f"compute {compute_seconds:.1f}s",
                    flush=True,
                )

            del images, labels, outputs, loss

        synchronize(device)
        epoch_wall_seconds = time.perf_counter() - epoch_start
        resources = monitor.stop()

        if total_images == 0:
            raise RuntimeError("No batches were processed in this epoch.")

        other_seconds = max(
            0.0,
            epoch_wall_seconds - data_wait_seconds - compute_seconds,
        )
        average_loss = total_loss / total_batches
        throughput = total_images / epoch_wall_seconds
        is_full_epoch = args.max_steps == 0 and total_images == len(dataset)

        row = {
            "run_id": run_id,
            "epoch": epoch_index + 1,
            "dataset_images": len(dataset),
            "images_processed": total_images,
            "full_epoch": is_full_epoch,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "device": str(device),
            "seed": args.seed,
            "epoch_wall_time_sec": round(epoch_wall_seconds, 4),
            "iterator_startup_sec": round(iterator_startup_seconds, 4),
            "data_wait_sec": round(data_wait_seconds, 4),
            "compute_sec": round(compute_seconds, 4),
            "other_overhead_sec": round(other_seconds, 4),
            "throughput_images_sec": round(throughput, 4),
            "average_training_loss": round(average_loss, 6),
            "system_cpu_avg_percent": round(resources["system_cpu_avg_percent"], 2),
            "process_cpu_avg_percent": round(resources["process_cpu_avg_percent"], 2),
            "process_rss_avg_mb": round(resources["process_rss_avg_mb"], 2),
            "process_rss_peak_mb": round(resources["process_rss_peak_mb"], 2),
            "system_ram_used_avg_percent": round(resources["system_ram_used_avg_percent"], 2),
            "system_ram_available_min_mb": round(resources["system_ram_available_min_mb"], 2),
            "resource_samples": resources["resource_samples"],
        }
        rows.append(row)

        print(f"\n===== EPOCH {epoch_index + 1} RESULTS =====")
        print(f"Images processed: {total_images} / {len(dataset)}")
        print(f"Full epoch: {is_full_epoch}")
        print(f"Epoch wall time: {epoch_wall_seconds:.2f} sec")
        print(f"Iterator startup: {iterator_startup_seconds:.4f} sec")
        print(f"Data waiting: {data_wait_seconds:.2f} sec")
        print(f"Model computation: {compute_seconds:.2f} sec")
        print(f"Other measured overhead: {other_seconds:.2f} sec")
        print(f"Throughput: {throughput:.2f} images/sec")
        print(f"Average training loss: {average_loss:.4f}")
        print(f"System CPU average: {resources['system_cpu_avg_percent']:.1f}%")
        print(f"Process CPU average: {resources['process_cpu_avg_percent']:.1f}%")
        print(f"Process RAM average / peak: {resources['process_rss_avg_mb']:.1f} / "
              f"{resources['process_rss_peak_mb']:.1f} MB")
        print(f"System RAM used average: {resources['system_ram_used_avg_percent']:.1f}%")
        print(f"Minimum available system RAM: {resources['system_ram_available_min_mb']:.1f} MB")

    append_csv(args.output, rows)
    print(f"\nResults appended to: {args.output}", flush=True)
    if args.max_steps > 0:
        print("NOTE: This was a partial-epoch smoke test; do not compare it with full-epoch results.")


if __name__ == "__main__":
    main()
