#!/usr/bin/env python3
"""Combine every team member's benchmark results into one comparison.

Each input is a results folder or the .zip downloaded from the Colab notebook,
containing benchmark_final.csv and (optionally) environment.json:

    python src/consolidate_results.py results/ team/hpc_results_Rajesh.zip team/hpc_results_Ashish.zip

Outputs (results/consolidated/):
    all_runs.csv                    every run from everyone, with participant/machine columns
    comparison.md                   machine table, Amdahl analysis, speedup & throughput pivots
    01_speedup_by_technique.png     speedup vs each machine's own baseline
    02_throughput_by_technique.png  absolute images/sec per machine
    03_baseline_breakdown.png       how data-bound each machine's baseline is
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_results import (  # noqa: E402
    AQUA, BLUE, GRID, INK, INK_2, ORANGE, YELLOW, amdahl, label, style,
)

# Reference categorical palette in fixed order (one colour per participant).
PARTICIPANT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                      "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def read_source(source: Path):
    """Return (csv text, environment dict) from a folder or a zip file."""
    if source.is_dir():
        csv_path = next(iter(sorted(source.rglob("benchmark_final.csv"))), None)
        if csv_path is None:
            raise SystemExit(f"No benchmark_final.csv found in {source}")
        env_path = csv_path.with_name("environment.json")
        env = json.loads(env_path.read_text()) if env_path.exists() else {}
        return csv_path.read_text(), env
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        csv_name = next((n for n in names if n.endswith("benchmark_final.csv")), None)
        if csv_name is None:
            raise SystemExit(f"No benchmark_final.csv inside {source}")
        env_name = next((n for n in names if n.endswith("environment.json")), None)
        env = json.loads(archive.read(env_name)) if env_name else {}
        return archive.read(csv_name).decode(), env


def per_config(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    if "cache_mode" not in d:
        d["cache_mode"] = "none"
    d["cache_mode"] = d["cache_mode"].fillna("none")
    d["persistent_workers"] = d["persistent_workers"].astype(str).str.lower() == "true"
    d = d[d["full_epoch"].astype(str).str.lower() == "true"].copy()
    d["config"] = d.apply(label, axis=1)
    keys = ["config", "workers", "prefetch_factor", "persistent_workers", "cache_mode"]
    metrics = ["total_time_sec", "throughput_images_sec", "iterator_startup_sec", "data_waiting_sec",
               "model_computation_sec", "other_overhead_sec", "data_waiting_percent", "compute_percent"]
    g = d.groupby(keys, dropna=False)
    s = g[metrics].mean()
    s["runs"] = g.size()
    s = s.reset_index()
    base = s[(s.workers == 0) & (s.cache_mode == "none")]
    if base.empty:
        raise SystemExit("A results file has no uncached workers=0 baseline.")
    s["speedup_vs_baseline"] = float(base.total_time_sec.iloc[0]) / s.total_time_sec
    return s


def markdown_table(table: pd.DataFrame) -> str:
    rows = [list(map(str, table.columns)), ["---"] * len(table.columns)]
    rows += [["" if pd.isna(v) else str(v) for v in row] for row in table.itertuples(index=False)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def grouped_bars(summary, value, xlabel, fmt, chart_title, subtitle, path, people, reference=None):
    order = (summary.groupby("config")[value].mean().sort_values().index.tolist())
    n = len(people)
    height = 0.8 / n
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(order) * max(n, 2) + 2), dpi=150)
    style(ax, xlabel)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for i, person in enumerate(people):
        part = summary[summary.participant == person].set_index("config")
        ys, xs = [], []
        for y, config in enumerate(order):
            if config in part.index:
                ys.append(y - 0.4 + height * (n - 1 - i) + height / 2)
                xs.append(float(part.loc[config, value]))
        ax.barh(ys, xs, height=height, color=PARTICIPANT_COLORS[i % len(PARTICIPANT_COLORS)],
                edgecolor="white", linewidth=1.5, label=person)
        for y, x in zip(ys, xs):
            ax.text(x, y, " " + fmt.format(x), va="center", fontsize=7.5, color=INK)
    if reference is not None:
        ax.axvline(reference, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlim(0, summary[value].max() * 1.18)
    ax.legend(frameon=False, fontsize=8.5, ncol=min(n, 4), loc="lower left", bbox_to_anchor=(0, 1.0),
              labelcolor=INK_2)
    fig.suptitle(chart_title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.915, subtitle, ha="left", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path)
    plt.close(fig)


def baseline_breakdown(summary, people, path):
    base = summary[(summary.workers == 0) & (summary.cache_mode == "none")].set_index("participant")
    parts = [("model_computation_sec", "Model computation", BLUE),
             ("data_waiting_sec", "Data waiting", ORANGE),
             ("iterator_startup_sec", "Worker startup", AQUA),
             ("other_overhead_sec", "Other", YELLOW)]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(people) + 1.8), dpi=150)
    style(ax, "Share of baseline epoch time (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    names = [p for p in people if p in base.index][::-1]
    left = pd.Series(0.0, index=names)
    totals = sum(base.loc[names, column] for column, _, _ in parts)
    for column, name, color in parts:
        share = base.loc[names, column] / totals * 100
        ax.barh(names, share, left=left, color=color, label=name, edgecolor="white", linewidth=2, height=0.6)
        left += share
    for y, person in enumerate(names):
        ax.text(101, y, f"data wait {base.loc[person, 'data_waiting_sec'] / totals[person] * 100:.1f}%",
                va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, 125)
    ax.legend(ncol=4, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.suptitle("How data-bound is each machine's baseline (0 workers, no cache)?",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.9, "A larger orange share means more to gain from parallel loading, prefetching and caching.",
             ha="left", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sources", nargs="+", type=Path,
                        help="Results folders or Colab .zip files (each with benchmark_final.csv)")
    parser.add_argument("--output-dir", default="results/consolidated", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_frames, summaries, machines = [], [], []
    for source in args.sources:
        text, env = read_source(source)
        raw = pd.read_csv(io.StringIO(text))
        person = env.get("participant") or source.stem.replace("hpc_results_", "")
        machine = env.get("machine") or str(raw["device"].mode().iloc[0])
        raw.insert(0, "participant", person)
        raw.insert(1, "machine", machine)
        raw_frames.append(raw)

        s = per_config(raw.drop(columns=["participant", "machine"]))
        a = amdahl(s)
        s.insert(0, "participant", person)
        s.insert(1, "machine", machine)
        summaries.append(s)
        base = s[(s.workers == 0) & (s.cache_mode == "none")].iloc[0]
        machines.append({
            "participant": person, "machine": machine,
            "accelerator": env.get("accelerator", ""),
            "cpu_logical_cores": env.get("cpu_logical_cores", ""),
            "ram_gb": env.get("ram_gb", ""),
            "configs_run": len(s),
            "baseline_img_per_s": round(base.throughput_images_sec, 1),
            "baseline_data_wait_%": round(base.data_waiting_percent, 2),
            "amdahl_ceiling_x": round(a["speedup_ceiling"], 3),
            "best_config": a["best_config"],
            "best_img_per_s": round(a["best_throughput"], 1),
            "best_speedup_x": round(a["best_speedup"], 3),
            "%_of_ceiling": round(a["ceiling_reached_percent"]),
        })
        print(f"{person:>12}: {len(raw)} runs, {len(s)} configurations ({machine})")

    all_runs = pd.concat(raw_frames, ignore_index=True)
    all_runs.to_csv(args.output_dir / "all_runs.csv", index=False)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output_dir / "summary_by_config.csv", index=False)
    people = [m["participant"] for m in machines]

    speedup = summary.pivot_table(index="config", columns="participant", values="speedup_vs_baseline")[people]
    throughput = summary.pivot_table(index="config", columns="participant", values="throughput_images_sec")[people]
    lines = [
        "# Consolidated team results",
        "",
        "Same workload everywhere: ResNet-18, CIFAR-10 (50,000 JPGs resized to 224x224), batch 32, 2 epochs, seed 42.",
        "Speedup is relative to each machine's own uncached 0-worker baseline.",
        "",
        "## Machines and Amdahl analysis",
        markdown_table(pd.DataFrame(machines)),
        "",
        "Amdahl ceiling = 1 / (1 - baseline data-wait fraction): the most any data-pipeline optimisation can give.",
        "",
        "## Speedup vs own baseline (x)",
        markdown_table(speedup.round(3).reset_index()),
        "",
        "## Throughput (images/sec)",
        markdown_table(throughput.round(1).reset_index()),
        "",
    ]
    (args.output_dir / "comparison.md").write_text("\n".join(lines))

    grouped_bars(summary, "speedup_vs_baseline", "Speedup vs own 0-worker baseline (x)", "{:.2f}×",
                 "Speedup from each technique, per machine",
                 "Each machine compared with its own baseline; dashed line = no change.",
                 args.output_dir / "01_speedup_by_technique.png", people, reference=1.0)
    grouped_bars(summary, "throughput_images_sec", "Throughput (images/sec)", "{:.0f}",
                 "Absolute throughput per machine",
                 "Same workload on every machine; differences reflect the hardware.",
                 args.output_dir / "02_throughput_by_technique.png", people)
    baseline_breakdown(summary, people, args.output_dir / "03_baseline_breakdown.png")
    print(f"Consolidated {len(people)} participant(s) -> {args.output_dir}/")


if __name__ == "__main__":
    main()
