#!/usr/bin/env python3
"""Isolate CPU data preparation, CPU-to-MPS placement, and model-only training.

This is a diagnostic microbenchmark, not an optimisation. It deliberately keeps
three stages separate so their costs are not conflated:
  A) DataLoader batch retrieval (with num_workers=0 this includes PIL decoding,
     torchvision transforms, and collation in the main process).
  B) Synchronous CPU-tensor -> MPS placement latency for one already-loaded batch.
  C) ResNet-18 training steps using one batch already resident on MPS.

On Apple Silicon, CPU and GPU share unified memory. The B measurement is therefore
reported as MPS placement/copy latency, not PCIe transfer bandwidth. The per-step
synchronisation in B measures completed placement latency and is intentionally
separate from normal asynchronous training execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from real_dataset import RealImageDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolate data preparation, MPS placement, and model-only training costs."
    )
    parser.add_argument(
        "--dataset",
        default="data/processed/cifar10/train",
        help="Dataset directory containing class subfolders of JPG images.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="results/transfer_diagnostics",
        help="Directory for diagnostic summary, CSV, and JSON metadata.",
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
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def percentile_nearest_rank(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return ordered[min(rank - 1, len(ordered) - 1)]


def describe_samples(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "total_sec": 0.0,
            "mean_sec": 0.0,
            "median_sec": 0.0,
            "p95_sec": 0.0,
            "min_sec": 0.0,
            "max_sec": 0.0,
        }
    return {
        "count": len(values),
        "total_sec": sum(values),
        "mean_sec": statistics.mean(values),
        "median_sec": statistics.median(values),
        "p95_sec": percentile_nearest_rank(values, 95),
        "min_sec": min(values),
        "max_sec": max(values),
    }


def run_data_preparation(
    dataset: RealImageDataset,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    print("\n===== EXPERIMENT A: CPU DATA PREPARATION =====", flush=True)
    print(
        "Measures DataLoader batch retrieval. With workers=0, this includes image "
        "open/decode, transforms, and collation in the main process.",
        flush=True,
    )

    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.workers,
        "generator": generator,
    }
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(**loader_kwargs)

    required_batches = args.warmup_steps + args.steps
    if len(loader) < required_batches:
        raise ValueError(
            f"Need {required_batches} batches (warm-up + measured), "
            f"but DataLoader has {len(loader)}."
        )

    iterator_start = time.perf_counter()
    iterator = iter(loader)
    iterator_startup_sec = time.perf_counter() - iterator_start
    print(f"DataLoader iterator startup: {iterator_startup_sec:.4f} sec", flush=True)

    last_images: torch.Tensor | None = None
    last_labels: torch.Tensor | None = None
    for index in range(args.warmup_steps):
        last_images, last_labels = next(iterator)
        print(
            f"Data preparation warm-up: {index + 1}/{args.warmup_steps}",
            flush=True,
        )

    batch_times: list[float] = []
    images_measured = 0
    for index in range(args.steps):
        start = time.perf_counter()
        images, labels = next(iterator)
        elapsed = time.perf_counter() - start
        batch_times.append(elapsed)
        images_measured += int(images.shape[0])
        last_images, last_labels = images, labels

        completed = index + 1
        if completed == 1 or completed % 5 == 0 or completed == args.steps:
            print(
                f"Data preparation: {completed}/{args.steps} batches | "
                f"last batch {elapsed * 1000:.2f} ms | "
                f"mean {statistics.mean(batch_times) * 1000:.2f} ms",
                flush=True,
            )

    assert last_images is not None and last_labels is not None
    data_summary = describe_samples(batch_times)
    data_summary.update(
        {
            "iterator_startup_sec": iterator_startup_sec,
            "images_measured": images_measured,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "mean_images_per_sec": (
                args.batch_size / data_summary["mean_sec"]
                if data_summary["mean_sec"] > 0
                else 0.0
            ),
            "measurement_description": (
                "DataLoader next(iterator) wall time; for workers=0 includes "
                "file open/decode, transforms, and collation."
            ),
        }
    )
    return data_summary, last_images, last_labels


def run_mps_placement(
    cpu_images: torch.Tensor,
    cpu_labels: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print("\n===== EXPERIMENT B: CPU TENSOR -> DEVICE PLACEMENT =====", flush=True)
    if device.type != "mps":
        print(f"Skipped: selected device is {device}, not MPS.", flush=True)
        return {
            "applicable": False,
            "reason": f"Selected device is {device}; this experiment targets MPS.",
        }

    # Use one already-loaded CPU batch repeatedly to avoid including JPEG decode
    # or transforms in the placement timing. This limits extra memory use.
    cpu_images = cpu_images.contiguous()
    cpu_labels = cpu_labels.contiguous()
    latencies: list[float] = []

    for index in range(args.warmup_steps):
        images_mps = cpu_images.to(device)
        labels_mps = cpu_labels.to(device)
        sync_device(device)
        del images_mps, labels_mps
        print(f"MPS placement warm-up: {index + 1}/{args.warmup_steps}", flush=True)

    for index in range(args.steps):
        sync_device(device)
        start = time.perf_counter()
        images_mps = cpu_images.to(device)
        labels_mps = cpu_labels.to(device)
        sync_device(device)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)
        del images_mps, labels_mps

        completed = index + 1
        if completed == 1 or completed % 5 == 0 or completed == args.steps:
            print(
                f"MPS placement: {completed}/{args.steps} repeats | "
                f"last {elapsed * 1000:.2f} ms | "
                f"mean {statistics.mean(latencies) * 1000:.2f} ms",
                flush=True,
            )

    summary: dict[str, Any] = describe_samples(latencies)
    summary.update(
        {
            "applicable": True,
            "images_per_batch": int(cpu_images.shape[0]),
            "image_tensor_shape": list(cpu_images.shape),
            "image_tensor_bytes": cpu_images.numel() * cpu_images.element_size(),
            "labels_tensor_bytes": cpu_labels.numel() * cpu_labels.element_size(),
            "mean_batches_per_sec": (
                1.0 / summary["mean_sec"] if summary["mean_sec"] > 0 else 0.0
            ),
            "measurement_description": (
                "Wall-clock time for CPU batch .to(mps) plus MPS synchronisation. "
                "This is completed placement/copy latency, not PCIe bandwidth; "
                "Apple Silicon uses unified memory."
            ),
        }
    )
    return summary


def run_model_only(
    cpu_images: torch.Tensor,
    cpu_labels: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    print("\n===== EXPERIMENT C: MODEL-ONLY TRAINING =====", flush=True)
    print(
        "The batch is moved to the device before timing. No DataLoader or input "
        "transfer is included in the measured training loop.",
        flush=True,
    )

    images_device = cpu_images.to(device)
    labels_device = cpu_labels.to(device)
    sync_device(device)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    def train_step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images_device)
        loss = criterion(outputs, labels_device)
        loss.backward()
        optimizer.step()
        return loss.detach()

    for index in range(args.warmup_steps):
        last_loss = train_step()
        sync_device(device)
        print(f"Model-only warm-up: {index + 1}/{args.warmup_steps}", flush=True)

    sync_device(device)
    start = time.perf_counter()
    last_loss = None
    for index in range(args.steps):
        last_loss = train_step()
        completed = index + 1
        if completed == 1 or completed % 5 == 0 or completed == args.steps:
            print(
                f"Model-only training: {completed}/{args.steps} steps submitted",
                flush=True,
            )
    # One synchronisation at the end measures completion of the queued work
    # without forcing a barrier after each training step.
    sync_device(device)
    elapsed = time.perf_counter() - start

    last_loss_value = float(last_loss.item()) if last_loss is not None else 0.0
    images_processed = args.steps * int(images_device.shape[0])
    return {
        "steps": args.steps,
        "images_processed": images_processed,
        "total_wall_time_sec": elapsed,
        "mean_step_wall_time_sec": elapsed / args.steps,
        "throughput_images_per_sec": (
            images_processed / elapsed if elapsed > 0 else 0.0
        ),
        "last_batch_loss": last_loss_value,
        "measurement_description": (
            "Aggregate training-loop wall time with one device synchronisation "
            "before and after the measured loop. Input batch is already resident "
            "on the selected device. This is not a full-epoch result."
        ),
    }


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.steps < 1 or args.warmup_steps < 0 or args.workers < 0:
        raise ValueError("batch-size and steps must be positive; warmup-steps and workers cannot be negative")

    dataset_path = Path(args.dataset)
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}. Run from the project root."
        )

    set_seed(args.seed)
    device = choose_device()
    dataset = RealImageDataset(str(dataset_path))
    if len(dataset) == 0:
        raise RuntimeError(f"No images found under {dataset_path}")

    print("===== TRANSFER DIAGNOSTICS CONFIGURATION =====", flush=True)
    print(f"Dataset: {dataset_path}", flush=True)
    print(f"Dataset images: {len(dataset)}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"Python: {platform.python_version()}", flush=True)
    print(f"Workers: {args.workers}", flush=True)
    print(f"Batch size: {args.batch_size}", flush=True)
    print(f"Warm-up steps per experiment: {args.warmup_steps}", flush=True)
    print(f"Measured steps/repeats: {args.steps}", flush=True)
    print("No pipeline optimisation is applied by this diagnostic.", flush=True)

    experiment_started_at = datetime.now().astimezone()
    data_stage_started_at = datetime.now().astimezone()
    data_summary, cpu_images, cpu_labels = run_data_preparation(dataset, args)
    data_stage_completed_at = datetime.now().astimezone()

    placement_stage_started_at = datetime.now().astimezone()
    placement_summary = run_mps_placement(cpu_images, cpu_labels, device, args)
    placement_stage_completed_at = datetime.now().astimezone()

    model_stage_started_at = datetime.now().astimezone()
    model_summary = run_model_only(cpu_images, cpu_labels, device, args)
    model_stage_completed_at = datetime.now().astimezone()
    experiment_finished_at = datetime.now().astimezone()

    run_id = experiment_started_at.strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"transfer_diagnostics_workers{args.workers}_{run_id}"
    summary_path = output_dir / f"{stem}_summary.txt"
    csv_path = output_dir / f"{stem}_metrics.csv"
    json_path = output_dir / f"{stem}_metadata.json"

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "experiment_started_at": experiment_started_at.isoformat(),
        "experiment_finished_at": experiment_finished_at.isoformat(),
        "stage_time_windows": {
            "cpu_data_preparation": {
                "start": data_stage_started_at.isoformat(),
                "end": data_stage_completed_at.isoformat(),
            },
            "cpu_to_device_placement": {
                "start": placement_stage_started_at.isoformat(),
                "end": placement_stage_completed_at.isoformat(),
            },
            "model_only_training": {
                "start": model_stage_started_at.isoformat(),
                "end": model_stage_completed_at.isoformat(),
            },
        },
        "dataset": str(dataset_path),
        "dataset_images": len(dataset),
        "device": str(device),
        "pytorch_version": torch.__version__,
        "python_version": platform.python_version(),
        "workers": args.workers,
        "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.steps,
        "experiment_a_cpu_data_preparation": data_summary,
        "experiment_b_cpu_to_device_placement": placement_summary,
        "experiment_c_model_only_training": model_summary,
        "interpretation_notes": [
            "The three experiments are isolated diagnostics; their times must not be added to reconstruct full epoch time.",
            "With workers=0, DataLoader retrieval includes image open/decode, transforms, and collation in the main process.",
            "MPS placement latency includes a synchronisation after each repeat and is not PCIe bandwidth.",
            "The model-only benchmark reuses one batch already resident on the device and synchronises only around the aggregate measured loop.",
            "GPU powermetrics output is system-level and must be analysed over timestamps matching this diagnostic run.",
        ],
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    csv_rows = [
        {
            "experiment": "A_cpu_data_preparation",
            "metric": key,
            "value": value,
            "unit": "sec" if key.endswith("_sec") else ("images/sec" if key.endswith("_per_sec") else "value"),
        }
        for key, value in data_summary.items()
        if isinstance(value, (int, float))
    ]
    csv_rows += [
        {
            "experiment": "B_cpu_to_device_placement",
            "metric": key,
            "value": value,
            "unit": "sec" if key.endswith("_sec") else ("batches/sec" if key.endswith("_per_sec") else "value"),
        }
        for key, value in placement_summary.items()
        if isinstance(value, (int, float))
    ]
    csv_rows += [
        {
            "experiment": "C_model_only_training",
            "metric": key,
            "value": value,
            "unit": "sec" if key.endswith("_sec") else ("images/sec" if key.endswith("_per_sec") else "value"),
        }
        for key, value in model_summary.items()
        if isinstance(value, (int, float))
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "metric", "value", "unit"])
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = [
        "===== TRANSFER DIAGNOSTICS SUMMARY =====",
        f"Run ID: {run_id}",
        f"Experiment started: {experiment_started_at.isoformat()}",
        f"Experiment finished: {experiment_finished_at.isoformat()}",
        f"Data preparation window: {data_stage_started_at.isoformat()} -> {data_stage_completed_at.isoformat()}",
        f"MPS placement window: {placement_stage_started_at.isoformat()} -> {placement_stage_completed_at.isoformat()}",
        f"Model-only training window: {model_stage_started_at.isoformat()} -> {model_stage_completed_at.isoformat()}",
        f"Dataset: {dataset_path} ({len(dataset)} images)",
        f"Device: {device}",
        f"PyTorch: {torch.__version__}",
        f"Workers: {args.workers}",
        f"Batch size: {args.batch_size}",
        f"Warm-up steps per experiment: {args.warmup_steps}",
        f"Measured steps/repeats: {args.steps}",
        "",
        "EXPERIMENT A — CPU DATA PREPARATION / DATALOADER RETRIEVAL",
        f"Iterator startup: {data_summary['iterator_startup_sec']:.6f} sec",
        f"Measured batches: {data_summary['count']}",
        f"Mean batch retrieval: {data_summary['mean_sec']:.6f} sec",
        f"Median batch retrieval: {data_summary['median_sec']:.6f} sec",
        f"P95 batch retrieval: {data_summary['p95_sec']:.6f} sec",
        f"Mean retrieval throughput: {data_summary['mean_images_per_sec']:.2f} images/sec",
        "",
        "EXPERIMENT B — CPU TENSOR TO DEVICE PLACEMENT",
    ]
    if placement_summary.get("applicable"):
        lines += [
            f"Mean synchronised placement latency: {placement_summary['mean_sec']:.6f} sec/batch",
            f"Median synchronised placement latency: {placement_summary['median_sec']:.6f} sec/batch",
            f"P95 synchronised placement latency: {placement_summary['p95_sec']:.6f} sec/batch",
            f"Image tensor shape: {placement_summary['image_tensor_shape']}",
            f"Image tensor size: {placement_summary['image_tensor_bytes'] / (1024 * 1024):.2f} MiB",
            "Note: completed placement/copy latency including MPS synchronisation; not PCIe bandwidth.",
        ]
    else:
        lines.append(f"Not applicable: {placement_summary.get('reason', 'device is not MPS')}")
    lines += [
        "",
        "EXPERIMENT C — MODEL-ONLY TRAINING (BATCH ALREADY ON DEVICE)",
        f"Measured training steps: {model_summary['steps']}",
        f"Images processed: {model_summary['images_processed']}",
        f"Aggregate wall time: {model_summary['total_wall_time_sec']:.6f} sec",
        f"Mean step wall time: {model_summary['mean_step_wall_time_sec']:.6f} sec",
        f"Throughput: {model_summary['throughput_images_per_sec']:.2f} images/sec",
        f"Last batch loss: {model_summary['last_batch_loss']:.6f}",
        "",
        "INTERPRETATION NOTES",
        "- These are three isolated diagnostics; do not add their times to reconstruct full epoch time.",
        "- With workers=0, data retrieval includes file open/decode, transforms, and collation.",
        "- Apple Silicon uses unified memory: MPS placement is not a PCIe transfer measurement.",
        "- Model-only timing excludes DataLoader and batch placement from its measured loop.",
        "- Match powermetrics timestamps to this run for system-level GPU activity.",
    ]
    summary_text = "\n".join(lines) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8")

    print("\n===== DIAGNOSTIC RESULTS SAVED =====", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print(f"Metrics CSV: {csv_path}", flush=True)
    print(f"Metadata JSON: {json_path}", flush=True)
    print("\n" + summary_text, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nDiagnostic interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
