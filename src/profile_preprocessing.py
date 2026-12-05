#!/usr/bin/env python3
"""Time each per-image preprocessing step, uncached vs decoded-image cache.

The epoch-level benchmark shows how long training waits for data; this script
shows *which step* inside the data pipeline costs that time. It runs on the CPU
only (no model, no GPU) in the main process, like the workers=0 pipeline.

    Uncached (RealImageDataset):   open file -> decode JPEG -> resize -> ToTensor -> Normalize
    Cached (CachedImageDataset):   index array             -> resize -> ToTensor -> Normalize

Run from the repository root, with nothing else running (it would distort timings):
    .venv/bin/python src/profile_preprocessing.py

Outputs (results/preprocessing_profile/):
    stage_costs.csv   mean / median / p95 milliseconds per image for every step
    summary.md        the table, the share of each step, and a check against the
                      data_cost_per_image_ms measured in results/benchmark_final.csv
"""

from __future__ import annotations

import argparse
import csv
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cached_dataset import CachedImageDataset
from real_dataset import RealImageDataset


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data/processed/cifar10/train")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--samples", type=int, default=2000,
                        help="Images timed per pipeline (default: 2000)")
    parser.add_argument("--warmup", type=int, default=200,
                        help="Images processed first and not timed (default: 200)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark-csv", default="results/benchmark_final.csv",
                        help="Used only to compare with the epoch-level measurements")
    parser.add_argument("--output-dir", default="results/preprocessing_profile")
    return parser.parse_args()


def describe(values_seconds):
    ms = sorted(v * 1000 for v in values_seconds)
    p95 = ms[min(len(ms) - 1, int(round(0.95 * len(ms))) - 1)]
    return statistics.fmean(ms), statistics.median(ms), p95


def time_uncached(dataset, indices):
    resize, to_tensor, normalize = dataset.transform.transforms
    stages = {"open_file": [], "decode_jpeg": [], "resize_224": [], "to_tensor": [], "normalize": []}
    for index in indices:
        path, _ = dataset.samples[index]
        t0 = time.perf_counter()
        image = Image.open(path)                  # reads the file header
        t1 = time.perf_counter()
        image = image.convert("RGB")              # forces the JPEG decode
        t2 = time.perf_counter()
        image = resize(image)
        t3 = time.perf_counter()
        tensor = to_tensor(image)
        t4 = time.perf_counter()
        tensor = normalize(tensor)
        t5 = time.perf_counter()
        for name, value in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
            stages[name].append(value)
    return stages


def time_cached(dataset, indices):
    resize, to_tensor, normalize = dataset.transform.transforms
    stages = {"read_cache": [], "resize_224": [], "to_tensor": [], "normalize": []}
    for index in indices:
        t0 = time.perf_counter()
        image = Image.fromarray(np.asarray(dataset._images[index]))
        t1 = time.perf_counter()
        image = resize(image)
        t2 = time.perf_counter()
        tensor = to_tensor(image)
        t3 = time.perf_counter()
        tensor = normalize(tensor)
        t4 = time.perf_counter()
        for name, value in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            stages[name].append(value)
    return stages


def measured_data_cost(path):
    """data_cost_per_image_ms of the workers=0 runs, uncached and cached."""
    result = {}
    if not Path(path).exists():
        return result
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("workers") == "0" and row.get("full_epoch") == "True":
                mode = row.get("cache_mode") or "none"
                result[mode] = float(row["data_cost_per_image_ms"])
    return result


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    uncached = RealImageDataset(args.data)
    cached = CachedImageDataset(args.data, cache_dir=args.cache_dir, mode="mmap")
    rng = random.Random(args.seed)
    picked = rng.sample(range(len(uncached)), args.warmup + args.samples)
    warmup, indices = picked[:args.warmup], picked[args.warmup:]

    print(f"Dataset: {len(uncached)} images | timing {args.samples} per pipeline "
          f"after {args.warmup} warm-up | torch CPU threads: {torch.get_num_threads()}")
    if cached.built_now:
        print(f"Built the decoded-image cache first ({cached.build_seconds:.2f} s).")

    # Warm up both paths (allocators, OS file cache), as in the benchmark's later batches.
    time_uncached(uncached, warmup)
    time_cached(cached, warmup)

    # Alternate the two pipelines in rounds so drift (thermal, background load)
    # affects both equally instead of favouring whichever runs first.
    results = {"uncached": {}, "cached": {}}
    rounds = 10
    for r in range(rounds):
        chunk = indices[r::rounds]
        order = (("uncached", time_uncached, uncached), ("cached", time_cached, cached))
        for name, timer, dataset in (order if r % 2 == 0 else order[::-1]):
            for stage, values in timer(dataset, chunk).items():
                results[name].setdefault(stage, []).extend(values)

    rows = []
    for pipeline, stages in results.items():
        total = [sum(values) for values in zip(*stages.values())]
        total_mean = statistics.fmean(total) * 1000
        for stage, values in list(stages.items()) + [("TOTAL", total)]:
            mean, median, p95 = describe(values)
            rows.append({"pipeline": pipeline, "stage": stage,
                         "mean_ms": round(mean, 4), "median_ms": round(median, 4),
                         "p95_ms": round(p95, 4),
                         "share_percent": round(mean / total_mean * 100, 1)})

    with (out / "stage_costs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    totals = {r["pipeline"]: r["mean_ms"] for r in rows if r["stage"] == "TOTAL"}
    saved = totals["uncached"] - totals["cached"]
    measured = measured_data_cost(args.benchmark_csv)

    lines = [
        "# Per-image preprocessing cost (main process, CPU)",
        "",
        f"{args.samples} random images (seed {args.seed}) after {args.warmup} warm-up images; "
        f"{platform.platform()}; torch CPU threads {torch.get_num_threads()}.",
        "",
        "| Pipeline | Step | Mean ms/image | Median | p95 | Share of pipeline |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {r['pipeline']} | {r['stage']} | {r['mean_ms']:.4f} | {r['median_ms']:.4f} | "
              f"{r['p95_ms']:.4f} | {r['share_percent']:.1f}% |" for r in rows]
    lines += [
        "",
        "## What the cache removes",
        f"- Uncached: {totals['uncached']:.3f} ms/image; cached: {totals['cached']:.3f} ms/image.",
        f"- Saving: {saved:.3f} ms/image ({saved / totals['uncached'] * 100:.1f}% of per-image preprocessing).",
        f"- Over one epoch of 50,000 images: ~{saved * 50:.1f} s less CPU work in the main process.",
    ]
    if measured:
        lines += [
            "",
            "## Check against the epoch-level benchmark (workers=0)",
            "data_cost_per_image_ms also includes DataLoader indexing and batch collation.",
        ]
        for mode, value in measured.items():
            label = "uncached" if mode == "none" else "cached"
            lines.append(f"- Benchmark {label} ({mode}): {value:.3f} ms/image measured vs "
                         f"{totals[label]:.3f} ms/image preprocessing here.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved {out / 'stage_costs.csv'} and {out / 'summary.md'}")


if __name__ == "__main__":
    main()
