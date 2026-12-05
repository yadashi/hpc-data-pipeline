#!/usr/bin/env python3
"""Turn results/benchmark_final.csv into report tables, an Amdahl analysis and charts.

Run from the repository root:
    .venv/bin/python src/analyze_results.py

Outputs (results/final_report/):
    summary_table.csv / summary.md   one row per configuration + analysis notes
    01_worker_scaling.png            throughput vs DataLoader workers + Amdahl ceiling
    02_time_breakdown.png            where the epoch time goes, per configuration
    03_technique_comparison.png      every technique and combination vs baseline
    04_resource_usage.png            process CPU and peak RAM per configuration
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Reference palette (validated categorical slots 1-4, light surface).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#9c9c9c"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

# Rough GPU-efficiency estimate (stated as an estimate in the report).
RESNET18_FORWARD_GFLOP_224 = 3.64      # ~1.82 GMACs per 224x224 image
TRAIN_TO_FORWARD_RATIO = 3.0           # forward + backward ~ 3x forward
# FP32 peak of the accelerator, for --peak-tflops. Examples: Apple M1 8-core GPU ~2.6,
# NVIDIA T4 ~8.1, L4 ~30, A100 ~19.5 (non-tensor-core FP32).


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="results/benchmark_final.csv")
    parser.add_argument("--output-dir", default="results/final_report")
    parser.add_argument("--machine", default=None,
                        help='Label for the hardware, e.g. "Apple M1 (MPS)" or "Colab T4 (CUDA)"')
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="Accelerator FP32 peak in TFLOP/s; enables the GPU-efficiency estimate")
    return parser.parse_args()


def label(row) -> str:
    if int(row.workers) == 0:
        text = "0 workers"
    else:
        w = int(row.workers)
        text = f"{w} worker{'s' if w > 1 else ''}, prefetch {int(row.prefetch_factor)}"
        if row.persistent_workers:
            text += ", persistent"
    if row.cache_mode != "none":
        text += f", cache ({row.cache_mode})"
    return text


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    if "cache_mode" not in d:
        d["cache_mode"] = "none"
    d["cache_mode"] = d["cache_mode"].fillna("none")
    if "cache_build_sec" not in d:
        d["cache_build_sec"] = float("nan")
    d["persistent_workers"] = d["persistent_workers"].astype(str).str.lower() == "true"
    d = d[d["full_epoch"].astype(str).str.lower() == "true"].copy()
    d["config"] = d.apply(label, axis=1)

    # Mean of repeats per configuration (n is reported so single runs are visible).
    keys = ["batch_size", "epochs", "workers", "prefetch_factor", "persistent_workers", "cache_mode", "config"]
    metrics = [
        "total_time_sec", "mean_epoch_time_sec", "throughput_images_sec",
        "iterator_startup_sec", "data_waiting_sec", "model_computation_sec", "other_overhead_sec",
        "iterator_startup_percent", "data_waiting_percent", "compute_percent", "other_overhead_percent",
        "data_cost_per_image_ms", "compute_cost_per_image_ms", "average_training_loss",
        "process_cpu_avg_percent", "system_cpu_avg_percent", "process_rss_peak_mb",
        "system_ram_available_min_mb", "cache_build_sec",
    ]
    grouped = d.groupby(keys, dropna=False)
    summary = grouped[metrics].mean()
    summary["throughput_std"] = grouped["throughput_images_sec"].std()
    summary["runs"] = grouped.size()
    summary = summary.reset_index()

    base = summary[(summary.workers == 0) & (summary.cache_mode == "none")]
    if base.empty:
        raise SystemExit("No uncached workers=0 baseline in the CSV.")
    base_time = float(base.total_time_sec.iloc[0])
    summary["speedup_vs_baseline"] = base_time / summary.total_time_sec
    return summary


def style(ax, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def title(fig, text, subtitle):
    fig.suptitle(text, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, subtitle, ha="left", fontsize=9, color=INK_2)


def amdahl(summary: pd.DataFrame) -> dict:
    base = summary[(summary.workers == 0) & (summary.cache_mode == "none")].iloc[0]
    fraction = base.data_waiting_percent / 100.0
    ceiling = 1.0 / (1.0 - fraction)
    best = summary.loc[summary.throughput_images_sec.idxmax()]
    return {
        "baseline_throughput": base.throughput_images_sec,
        "data_fraction": fraction,
        "speedup_ceiling": ceiling,
        "throughput_ceiling": base.throughput_images_sec * ceiling,
        "best_config": best.config,
        "best_speedup": best.speedup_vs_baseline,
        "best_throughput": best.throughput_images_sec,
        "ceiling_reached_percent": best.speedup_vs_baseline / ceiling * 100,
    }


def chart_worker_scaling(summary, a, out):
    sweep = summary[(summary.cache_mode == "none") & (~summary.persistent_workers)
                    & ((summary.workers == 0) | (summary.prefetch_factor == 2))].sort_values("workers")
    if len(sweep) < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    style(ax, "DataLoader worker processes", "Throughput (images/sec)")
    ax.axhline(a["throughput_ceiling"], color=GRAY, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(sweep.workers.max(), a["throughput_ceiling"] + 0.6,
            f"Amdahl ceiling {a['throughput_ceiling']:.1f} img/s (data wait removed entirely)",
            ha="right", va="bottom", fontsize=8.5, color=INK_2)
    ax.plot(sweep.workers, sweep.throughput_images_sec, color=BLUE, linewidth=2,
            marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=3)
    for _, r in sweep.iterrows():
        ax.annotate(f"{r.throughput_images_sec:.1f}\n{r.speedup_vs_baseline:.2f}×",
                    (r.workers, r.throughput_images_sec), textcoords="offset points",
                    xytext=(0, -30), ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(sweep.workers)
    low = min(sweep.throughput_images_sec.min(), a["baseline_throughput"]) - 8
    ax.set_ylim(low, a["throughput_ceiling"] + 5)
    title(fig, "Parallel loading: throughput vs number of workers",
          "Batch 32, prefetch 2, no cache, 2 epochs. Labels: images/sec and speedup vs 0 workers.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "01_worker_scaling.png")
    plt.close(fig)


def chart_time_breakdown(summary, out):
    s = summary.sort_values("total_time_sec", ascending=True)
    parts = [("model_computation_sec", "Model computation", BLUE),
             ("data_waiting_sec", "Data waiting", ORANGE),
             ("iterator_startup_sec", "Worker startup", AQUA),
             ("other_overhead_sec", "Other", YELLOW)]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(s) + 1.8), dpi=150)
    style(ax, "Seconds (2 epochs, 100,000 images)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    left = pd.Series(0.0, index=s.index)
    for column, name, color in parts:
        ax.barh(s.config, s[column], left=left, color=color, label=name,
                edgecolor="white", linewidth=2, height=0.62)
        left += s[column]
    for y, (_, r) in enumerate(s.iterrows()):
        ax.text(r.total_time_sec + 8, y, f"{r.total_time_sec:.0f} s  (wait {r.data_waiting_percent:.1f}%)",
                va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, s.total_time_sec.max() * 1.22)
    ax.legend(ncol=4, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0),
              labelcolor=INK_2)
    title(fig, "Where the training time goes", "Stacked time per configuration; shorter is faster.")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "02_time_breakdown.png")
    plt.close(fig)


def chart_techniques(summary, a, out):
    s = summary.sort_values("throughput_images_sec")
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(s) + 1.8), dpi=150)
    style(ax, "Throughput (images/sec)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    colors = [GRAY if (r.workers == 0 and r.cache_mode == "none") else BLUE for _, r in s.iterrows()]
    ax.barh(s.config, s.throughput_images_sec, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.axvline(a["throughput_ceiling"], color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(a["throughput_ceiling"], len(s) - 0.4, " Amdahl ceiling", fontsize=8.5, color=INK_2, va="bottom")
    for y, (_, r) in enumerate(s.iterrows()):
        ax.text(r.throughput_images_sec + 0.8, y, f"{r.throughput_images_sec:.1f}  ({r.speedup_vs_baseline:.2f}×)",
                va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(s.throughput_images_sec.max(), a["throughput_ceiling"]) * 1.2)
    title(fig, "Optimisation techniques compared",
          "Gray = baseline (0 workers, no cache). Speedup vs baseline in brackets.")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "03_technique_comparison.png")
    plt.close(fig)


def chart_resources(summary, out):
    s = summary.sort_values("throughput_images_sec")
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.5 * len(s) + 1.8), dpi=150, sharey=True)
    for ax, column, xlabel, fmt in (
        (axes[0], "process_cpu_avg_percent", "Main-process CPU (%, avg)", "{:.0f}%"),
        (axes[1], "process_rss_peak_mb", "Main-process peak RAM (MB)", "{:.0f} MB"),
    ):
        style(ax, xlabel)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.barh(s.config, s[column], color=BLUE, height=0.62, edgecolor="white", linewidth=2)
        for y, value in enumerate(s[column]):
            ax.text(value, y, " " + fmt.format(value), va="center", fontsize=8.5, color=INK)
        ax.set_xlim(0, s[column].max() * 1.25)
    title(fig, "Resource usage per configuration",
          "Measured in the training process; DataLoader worker processes are not included.")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "04_resource_usage.png")
    plt.close(fig)


def markdown_table(table: pd.DataFrame) -> str:
    rows = [list(table.columns), ["---"] * len(table.columns)]
    rows += [["" if pd.isna(v) else str(v) for v in row] for row in table.itertuples(index=False)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def write_summary(summary, a, out, machine, peak_tflops, device):
    columns = ["config", "runs", "total_time_sec", "throughput_images_sec", "speedup_vs_baseline",
               "iterator_startup_sec", "data_waiting_sec", "data_waiting_percent", "compute_percent",
               "data_cost_per_image_ms", "compute_cost_per_image_ms", "process_cpu_avg_percent",
               "process_rss_peak_mb", "system_ram_available_min_mb", "cache_build_sec",
               "average_training_loss"]
    table = summary.sort_values("throughput_images_sec", ascending=False)[columns].round(3)
    table.to_csv(out / "summary_table.csv", index=False)

    best = summary.loc[summary.throughput_images_sec.idxmax()]
    achieved_tflops = (best.throughput_images_sec * RESNET18_FORWARD_GFLOP_224
                       * TRAIN_TO_FORWARD_RATIO / 1000)
    lines = [
        "# Benchmark summary (results/benchmark_final.csv)",
        "",
        f"ResNet-18, CIFAR-10 (50,000 JPGs resized to 224x224), {machine}, batch 32, 2 epochs, seed 42.",
        "",
        markdown_table(table),
        "",
        "## Amdahl's law: ceiling for data-pipeline optimisation",
        f"- Baseline data-waiting fraction f = {a['data_fraction']*100:.2f}% of epoch time.",
        f"- Maximum speedup from removing data waiting entirely: 1 / (1 - f) = **{a['speedup_ceiling']:.3f}x** "
        f"({a['throughput_ceiling']:.1f} images/sec).",
        f"- Best measured: **{a['best_config']}** at {a['best_throughput']:.1f} images/sec, "
        f"{a['best_speedup']:.3f}x, i.e. {a['ceiling_reached_percent']:.0f}% of the Amdahl ceiling.",
        "- Beyond this point the workload is compute-bound: further data-pipeline work cannot help.",
        "",
        "## GPU efficiency estimate (utilisation trap)",
        f"- ~{RESNET18_FORWARD_GFLOP_224 * TRAIN_TO_FORWARD_RATIO:.1f} GFLOP per training image "
        f"(ResNet-18 forward {RESNET18_FORWARD_GFLOP_224} GFLOP at 224x224, x{TRAIN_TO_FORWARD_RATIO:.0f} for training).",
        (f"- At {best.throughput_images_sec:.1f} images/sec: ~{achieved_tflops:.2f} TFLOP/s achieved vs "
         f"~{peak_tflops} TFLOP/s FP32 peak = **~{achieved_tflops / peak_tflops * 100:.0f}%**."
         if peak_tflops else
         f"- At {best.throughput_images_sec:.1f} images/sec: ~{achieved_tflops:.2f} TFLOP/s achieved "
         "(pass --peak-tflops to compare with the accelerator's peak)."),
        "- High GPU utilisation/residency is not the same as high arithmetic efficiency.",
        "",
        "## Limitations",
        f"- Runs per configuration: {int(summary.runs.min())}-{int(summary.runs.max())}. "
        "Differences smaller than run-to-run variation (a few %) are not significant.",
        "- Process CPU/RAM cover the training process only; DataLoader worker processes are separate.",
        ("- Apple unified memory: pin_memory and PCIe transfer optimisations do not apply."
         if device == "mps" else
         "- CUDA: pin_memory=True is set automatically, so host-to-device copies use pinned memory."
         if device == "cuda" else "- CPU-only run: model computation and data loading share the same cores."),
        "- Cache stores decoded 32x32 images (~147 MiB); a 224x224 cache would need 7.5-30 GB.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    device = str(raw["device"].mode().iloc[0]) if "device" in raw and len(raw) else "unknown"
    machine = args.machine or {"mps": "Apple GPU (MPS)", "cuda": "NVIDIA GPU (CUDA)",
                               "cpu": "CPU only"}.get(device, device)
    summary = load(Path(args.input))
    a = amdahl(summary)
    chart_worker_scaling(summary, a, out)
    chart_time_breakdown(summary, out)
    chart_techniques(summary, a, out)
    chart_resources(summary, out)
    write_summary(summary, a, out, machine, args.peak_tflops, device)
    print(f"Configurations: {len(summary)}  ->  {out}/")
    print(f"Amdahl ceiling {a['speedup_ceiling']:.3f}x; best {a['best_config']} "
          f"{a['best_speedup']:.3f}x ({a['ceiling_reached_percent']:.0f}% of ceiling)")


if __name__ == "__main__":
    main()
