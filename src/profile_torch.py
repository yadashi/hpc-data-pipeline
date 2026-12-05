#!/usr/bin/env python3
"""Profile the CIFAR-10 -> ResNet-18 training pipeline with PyTorch Profiler.

This first profiling pass records CPU-side PyTorch operators and named regions.
On Apple MPS, it does not claim to provide per-kernel GPU timings. Use
powermetrics separately for system-level GPU active residency and power.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader
from torchvision import models

from real_dataset import RealImageDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile CPU-side operations in the CIFAR-10 ResNet-18 training pipeline."
    )
    parser.add_argument(
        "--dataset",
        default="data/processed/cifar10/train",
        help="Directory containing class subfolders of JPG images.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of measured training batches to profile (default: 20).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=3,
        help="Training batches executed before profiling starts (default: 3).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="results/profiler_trace",
        help="Directory for trace, operation CSV and text summary.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Wait for queued accelerator work to finish before ending the run."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()


def train_one_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> torch.Tensor:
    """Run one training batch and return detached loss without a device sync."""
    with record_function("02_device_transfer"):
        images = images.to(device)
        labels = labels.to(device)

    with record_function("03_forward"):
        outputs = model(images)

    with record_function("04_loss"):
        loss = criterion(outputs, labels)

    with record_function("05_backward"):
        loss.backward()

    with record_function("06_optimizer_step"):
        optimizer.step()

    return loss.detach()


def write_operator_csv(prof: Any, output_path: Path) -> int:
    """Save operator-level CPU time and memory statistics to CSV."""
    averages = prof.key_averages(group_by_input_shape=True)
    rows = []
    for event in averages:
        rows.append(
            {
                "operator": getattr(event, "key", ""),
                "calls": getattr(event, "count", 0),
                "self_cpu_time_us": getattr(event, "self_cpu_time_total", 0.0),
                "total_cpu_time_us": getattr(event, "cpu_time_total", 0.0),
                "self_cpu_memory_bytes": getattr(event, "self_cpu_memory_usage", 0),
                "cpu_memory_bytes": getattr(event, "cpu_memory_usage", 0),
                "input_shapes": str(getattr(event, "input_shapes", "")),
            }
        )

    rows.sort(key=lambda row: float(row["self_cpu_time_us"]), reverse=True)
    fieldnames = [
        "operator",
        "calls",
        "self_cpu_time_us",
        "total_cpu_time_us",
        "self_cpu_memory_bytes",
        "cpu_memory_bytes",
        "input_shapes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.steps < 1 or args.warmup_steps < 0:
        raise ValueError("batch-size and steps must be positive; workers and warmup-steps cannot be negative")

    dataset_path = Path(args.dataset)
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}. Run this script from the project root."
        )

    set_seed(args.seed)
    device = choose_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("===== PYTORCH PROFILER CONFIGURATION =====", flush=True)
    print(f"Dataset: {dataset_path}", flush=True)
    print(f"Dataset images: loading...", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Batch size: {args.batch_size}", flush=True)
    print(f"Warm-up batches (not profiled): {args.warmup_steps}", flush=True)
    print(f"Profiled batches: {args.steps}", flush=True)
    print("Profiler activities: CPU only", flush=True)
    print(
        "Note: MPS GPU kernel timings are not reported by this CPU-activity profile; "
        "use powermetrics for system-level GPU residency/power.",
        flush=True,
    )

    dataset = RealImageDataset(str(dataset_path))
    if len(dataset) == 0:
        raise RuntimeError(f"No images found under {dataset_path}")
    print(f"Dataset images: {len(dataset)}", flush=True)

    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.workers,
        "generator": torch.Generator().manual_seed(args.seed),
    }
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(**loader_kwargs)
    if len(loader) < args.warmup_steps + args.steps:
        raise ValueError(
            f"Need at least {args.warmup_steps + args.steps} batches, but loader has {len(loader)}."
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    iterator_start = time.perf_counter()
    iterator = iter(loader)
    iterator_startup_sec = time.perf_counter() - iterator_start
    print(f"Iterator startup: {iterator_startup_sec:.4f} sec", flush=True)

    # Warm up the model/device and DataLoader before collecting operator events.
    for warmup_index in range(args.warmup_steps):
        print(
            f"Warm-up batch {warmup_index + 1}/{args.warmup_steps}...",
            flush=True,
        )
        images, labels = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        train_one_batch(images, labels, device, model, criterion, optimizer)
    sync_device(device)
    print("Warm-up complete. Starting profiler...", flush=True)

    # Use v2 filenames so the first profiling run remains available for comparison.
    trace_path = output_dir / f"torch_profile_workers{args.workers}_v2.json"
    ops_path = output_dir / f"torch_profiler_ops_workers{args.workers}_v2.csv"
    summary_path = output_dir / f"torch_profiler_summary_workers{args.workers}_v2.txt"
    metadata_path = output_dir / f"torch_profiler_metadata_workers{args.workers}_v2.json"

    data_wait_sec = 0.0
    loss_values: list[torch.Tensor] = []
    measured_images = 0
    measured_start = time.perf_counter()

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for step in range(args.steps):
            data_start = time.perf_counter()
            with record_function("01_data_loading_and_preprocessing"):
                images, labels = next(iterator)
            batch_wait = time.perf_counter() - data_start
            data_wait_sec += batch_wait

            optimizer.zero_grad(set_to_none=True)
            loss_tensor = train_one_batch(
                images, labels, device, model, criterion, optimizer
            )
            # Keep loss on-device during profiling; calling .item() every batch
            # would synchronise MPS repeatedly and distort the CPU profile.
            loss_values.append(loss_tensor)
            measured_images += int(images.shape[0])
            prof.step()

            completed = step + 1
            if completed == 1 or completed % 5 == 0 or completed == args.steps:
                elapsed = time.perf_counter() - measured_start
                rate = measured_images / elapsed if elapsed > 0 else 0.0
                print(
                    f"Profile progress: {completed}/{args.steps} batches | "
                    f"{measured_images} images | {rate:.2f} img/sec | "
                    f"data wait {batch_wait:.3f} sec",
                    flush=True,
                )

    sync_device(device)
    profile_wall_time_sec = time.perf_counter() - measured_start

    # Convert the accumulated scalar loss to a Python value once, after profiling.
    average_loss = float(torch.stack(loss_values).mean().item())

    # Save the full trace and operator summary.
    prof.export_chrome_trace(str(trace_path))
    operator_count = write_operator_csv(prof, ops_path)
    averages = prof.key_averages()
    table = averages.table(sort_by="self_cpu_time_total", row_limit=40)

    region_names = [
        "01_data_loading_and_preprocessing",
        "02_device_transfer",
        "03_forward",
        "04_loss",
        "05_backward",
        "06_optimizer_step",
    ]
    region_summary = {}
    for event in averages:
        key = getattr(event, "key", "")
        if key in region_names:
            region_summary[key] = {
                "calls": getattr(event, "count", 0),
                "self_cpu_time_us": getattr(event, "self_cpu_time_total", 0.0),
                "total_cpu_time_us": getattr(event, "cpu_time_total", 0.0),
            }

    metadata = {
        "dataset": str(dataset_path),
        "dataset_images": len(dataset),
        "device": str(device),
        "pytorch_version": torch.__version__,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "warmup_batches_not_profiled": args.warmup_steps,
        "profiled_batches": args.steps,
        "images_profiled": measured_images,
        "average_loss_profiled_batches": average_loss,
        "iterator_startup_sec_before_warmup": iterator_startup_sec,
        "data_wait_sec_profiled_batches": data_wait_sec,
        "profile_wall_time_sec": profile_wall_time_sec,
        "profiler_activity": "CPU",
        "mps_gpu_kernel_timing_included": False,
        "operator_rows_written": operator_count,
        "named_region_summary": region_summary,
        "trace_file": str(trace_path),
        "operator_csv": str(ops_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary_text = (
        "===== PYTORCH PROFILER SUMMARY =====\n"
        f"Device: {device}\n"
        f"Profiled batches: {args.steps}\n"
        f"Images profiled: {measured_images}\n"
        f"Average loss: {average_loss:.6f}\n"
        f"Data wait during profiled batches: {data_wait_sec:.4f} sec\n"
        f"Profile wall time: {profile_wall_time_sec:.4f} sec\n\n"
        "Named regions (CPU profiler time; not MPS kernel duration):\n"
        f"{json.dumps(region_summary, indent=2)}\n\n"
        "Top CPU operators (sorted by self CPU time):\n"
        f"{table}\n\n"
        "Synchronization note: loss values were kept on-device during the measured loop "
        "and converted to a Python scalar once after profiling to avoid per-batch MPS syncs.\n"
        "Interpretation note: this trace collects CPU activity. It can identify CPU-side "
        "operator overhead and the data-loading/preprocessing call path, but it does not "
        "provide per-kernel MPS GPU timings. GPU active residency/power must be measured "
        "separately with powermetrics.\n"
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    print("\n===== PYTORCH PROFILER OUTPUTS =====", flush=True)
    print(f"Chrome trace: {trace_path}", flush=True)
    print(f"Operator CSV: {ops_path}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print(f"Metadata: {metadata_path}", flush=True)
    print("\n===== TOP CPU OPERATORS =====", flush=True)
    print(table, flush=True)
    print("\nProfiler run complete.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nProfiling interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
