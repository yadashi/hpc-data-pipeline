"""Load every team member's results and compute the numbers the report quotes.

Sources (edit or add rows when new runs arrive, then rebuild):
    results/benchmark_final.csv              Shiv, Apple M1 (read live, so new runs appear automatically)
    results/preprocessing_profile/*.csv      Shiv, per-stage preprocessing cost (optional)
    report/data/intel_xpu_ashish.csv         Ashish, Intel Core Ultra 7 + Arc 140T (XPU)
    report/data/a100_rajesh_sweep.csv        Rajesh, NVIDIA A100 (CUDA), worker/prefetch/persistent runs
    report/data/a100_progression.csv         Rajesh, step-by-step bottleneck progression
    report/data/machines.csv                 hardware of each machine
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "report" / "data"
sys.path.insert(0, str(ROOT / "src"))

from analyze_results import label  # noqa: E402

METRICS = ["total_time_sec", "throughput_images_sec", "iterator_startup_sec", "data_waiting_sec",
           "model_computation_sec", "other_overhead_sec", "data_waiting_percent", "compute_percent",
           "data_cost_per_image_ms", "compute_cost_per_image_ms", "system_cpu_avg_percent",
           "process_cpu_avg_percent", "process_rss_peak_mb", "system_ram_used_avg_percent",
           "average_training_loss"]


def per_config(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean of every metric per configuration (full-epoch runs only), with speedup vs the baseline."""
    d = raw.copy()
    d["cache_mode"] = d["cache_mode"].fillna("none")
    d["persistent_workers"] = d["persistent_workers"].astype(str).str.lower() == "true"
    d = d[d["full_epoch"].astype(str).str.lower() == "true"].copy()
    d["config"] = d.apply(label, axis=1)
    keys = ["config", "workers", "prefetch_factor", "persistent_workers", "cache_mode"]
    g = d.groupby(keys, dropna=False)
    s = g[[m for m in METRICS if m in d]].mean()
    s["runs"] = g.size()
    s = s.reset_index()
    base = s[(s.workers == 0) & (s.cache_mode == "none")]
    s["speedup_vs_baseline"] = float(base.total_time_sec.iloc[0]) / s.total_time_sec
    return s


@dataclass
class Team:
    machines: pd.DataFrame
    m1: pd.DataFrame                 # one row per M1 configuration (means over repeats)
    m1_raw: pd.DataFrame
    intel: pd.DataFrame
    a100: pd.DataFrame
    a100_steps: pd.DataFrame
    stages: pd.DataFrame | None      # preprocessing profile, None until it has been run
    facts: dict = field(default_factory=dict)


def m1_row(s: pd.DataFrame, workers, prefetch=2, persistent=False, cache="none"):
    """The M1 summary row for one configuration, or None if it has not been run yet."""
    sel = (s.workers == workers) & (s.cache_mode == cache) & (s.persistent_workers == persistent)
    if workers > 0:
        sel &= s.prefetch_factor == prefetch
    rows = s[sel]
    return None if rows.empty else rows.iloc[0]


def pick(frame: pd.DataFrame, experiment: str, workers=None):
    rows = frame[frame.experiment == experiment]
    if workers is not None:
        rows = rows[rows.workers == workers]
    return None if rows.empty else rows.iloc[0]


def pct(new, old):
    return (new / old - 1) * 100


def load(benchmark_csv: Path = ROOT / "results" / "benchmark_final.csv") -> Team:
    machines = pd.read_csv(DATA / "machines.csv")
    raw = pd.read_csv(benchmark_csv)
    if "cache_mode" not in raw:
        raw["cache_mode"] = "none"
    m1 = per_config(raw)
    intel = pd.read_csv(DATA / "intel_xpu_ashish.csv")
    a100 = pd.read_csv(DATA / "a100_rajesh_sweep.csv")
    steps = pd.read_csv(DATA / "a100_progression.csv")
    stage_csv = ROOT / "results" / "preprocessing_profile" / "stage_costs.csv"
    stages = pd.read_csv(stage_csv) if stage_csv.exists() else None
    team = Team(machines, m1, raw, intel, a100, steps, stages)
    team.facts = compute_facts(team)
    return team


def compute_facts(t: Team) -> dict:
    f: dict = {}
    s = t.m1
    base = m1_row(s, 0)
    f["m1_runs"] = int(len(t.m1_raw))
    f["m1_configs"] = int(len(s))
    f["m1_base_tp"] = base.throughput_images_sec
    f["m1_base_wait"] = base.data_waiting_percent
    raw0 = t.m1_raw[(t.m1_raw.workers == 0) & (t.m1_raw.cache_mode.fillna("none") == "none")
                    & (t.m1_raw.full_epoch.astype(str) == "True")]
    f["m1_base_data_ms"] = raw0.data_cost_per_image_ms.mean()
    f["m1_base_compute_ms"] = raw0.compute_cost_per_image_ms.mean()
    f["m1_ceiling"] = 1 / (1 - base.data_waiting_percent / 100)
    f["m1_epoch_min"] = base.total_time_sec / 2 / 60
    for w in (1, 2, 4, 8):
        r = m1_row(s, w)
        f[f"m1_w{w}"] = None if r is None else r
    best = s.loc[s.throughput_images_sec.idxmax()]
    f["m1_best"] = best
    f["m1_pers"] = m1_row(s, 4, persistent=True)
    f["m1_cache0"] = m1_row(s, 0, cache="mmap")
    f["m1_cache4"] = m1_row(s, 4, cache="mmap")
    f["m1_cache4p"] = m1_row(s, 4, persistent=True, cache="mmap")
    f["m1_pf4"] = m1_row(s, 4, prefetch=4)
    if f["m1_w4"] is not None and f["m1_pers"] is not None:
        f["m1_pers_gain"] = pct(f["m1_pers"].throughput_images_sec, f["m1_w4"].throughput_images_sec)
    if f["m1_cache0"] is not None:
        c = f["m1_cache0"]
        f["m1_cache_gain"] = pct(c.throughput_images_sec, base.throughput_images_sec)
        f["m1_cache_wait_cut"] = (1 - c.data_waiting_sec / base.data_waiting_sec) * 100
        f["m1_cache_data_ms"] = t.m1_raw.loc[
            (t.m1_raw.workers == 0) & (t.m1_raw.cache_mode.fillna("none") == "mmap"),
            "data_cost_per_image_ms"].mean()
        f["m1_cache_build"] = t.m1_raw.cache_build_sec.dropna().max() if "cache_build_sec" in t.m1_raw else None
    # Worker overhead per extra worker (startup + end-of-epoch teardown), from the sweep
    sweep = s[(s.cache_mode == "none") & (~s.persistent_workers) & ((s.workers == 0) | (s.prefetch_factor == 2))]
    sweep = sweep.sort_values("workers")
    if len(sweep) >= 3:
        w = sweep[sweep.workers > 0]
        overhead = w.iterator_startup_sec + w.other_overhead_sec
        slope = (overhead.iloc[-1] - overhead.iloc[0]) / (w.workers.iloc[-1] - w.workers.iloc[0])
        f["m1_overhead_per_worker_s"] = slope
    f["m1_sweep"] = sweep

    # Intel XPU (Ashish)
    i0 = pick(t.intel, "workers", 0)
    iw = t.intel[t.intel.experiment == "workers"].copy()
    iw["speedup"] = iw.throughput / i0.throughput
    ibest = iw.loc[iw.throughput.idxmax()]
    f.update(intel_base_tp=i0.throughput, intel_base_wait=i0.data_wait_pct,
             intel_data_ms=i0.data_ms_per_img, intel_compute_ms=i0.compute_ms_per_img,
             intel_ceiling=1 / (1 - i0.data_wait_pct / 100), intel_w1=pick(t.intel, "workers", 1),
             intel_best=ibest, intel_sweep=iw,
             intel_w1_compute_ms=pick(t.intel, "workers", 1).compute_ms_per_img)

    # A100 (Rajesh)
    a0 = pick(t.a100, "workers", 0)
    aw = t.a100[t.a100.experiment == "workers"].copy()
    aw["speedup"] = aw.throughput / a0.throughput
    abest = aw.loc[aw.throughput.idxmax()]
    f.update(a100_base_tp=a0.throughput, a100_base_wait=a0.data_wait_pct,
             a100_data_ms=a0.data_ms_per_img, a100_compute_ms=a0.compute_ms_per_img,
             a100_ceiling=1 / (1 - a0.data_wait_pct / 100), a100_best=abest, a100_sweep=aw,
             a100_final=t.a100_steps.throughput.max(),
             a100_final_x=t.a100_steps.throughput.max() / a0.throughput)
    pon, poff = pick(t.a100, "persistent_on"), pick(t.a100, "persistent_off")
    f["a100_pers_gain"] = pct(pon.throughput, poff.throughput)
    p1, p2 = pick(t.a100, "prefetch_1"), pick(t.a100, "prefetch_2")
    f["a100_pf2_vs_pf1"] = pct(p2.throughput, p1.throughput)
    p4b, p2b = pick(t.a100, "prefetch_4_b128"), pick(t.a100, "prefetch_2_b128")
    f["a100_pf4_vs_pf2"] = pct(p4b.throughput, p2b.throughput)
    ipon, ipoff = pick(t.intel, "persistent_on"), pick(t.intel, "persistent_off")
    f["intel_pers_gain"] = pct(ipon.throughput, ipoff.throughput)

    # Cross-machine model: exposed data wait ~ prep / (prep + compute) when 0 workers run them in series.
    rows = []
    for name, data_ms, compute_ms, measured, tp, best_x, best_w, ceiling in (
        ("Apple M1", f["m1_base_data_ms"], f["m1_base_compute_ms"], f["m1_base_wait"], f["m1_base_tp"],
         best_parallel_speedup(f), best_parallel_workers(f), f["m1_ceiling"]),
        ("Intel Arc 140T", f["intel_data_ms"], f["intel_compute_ms"], f["intel_base_wait"], f["intel_base_tp"],
         ibest.speedup, int(ibest.workers), f["intel_ceiling"]),
        ("NVIDIA A100", f["a100_data_ms"], f["a100_compute_ms"], f["a100_base_wait"], f["a100_base_tp"],
         abest.speedup, int(abest.workers), f["a100_ceiling"]),
    ):
        demand = 1000 / compute_ms
        supply = 1000 / data_ms
        rows.append({
            "machine": name, "baseline_tp": tp, "data_ms": data_ms, "compute_ms": compute_ms,
            "predicted_wait": data_ms / (data_ms + compute_ms) * 100, "measured_wait": measured,
            "ceiling": ceiling, "best_parallel_x": best_x, "best_parallel_workers": best_w,
            "gpu_demand": demand, "worker_supply": supply,
            "workers_needed": max(1, math.ceil(demand / supply)),
        })
    f["cross"] = pd.DataFrame(rows)

    if t.stages is not None:
        st = t.stages
        tot = st[st.stage == "TOTAL"].set_index("pipeline").mean_ms
        f["stage_uncached_ms"] = tot.get("uncached")
        f["stage_cached_ms"] = tot.get("cached")
        unc = st[(st.pipeline == "uncached") & (st.stage != "TOTAL")].set_index("stage")
        f["stage_decode_share"] = unc.loc[["open_file", "decode_jpeg"], "share_percent"].sum()
        f["stage_after_decode_share"] = unc.loc[["resize_224", "to_tensor", "normalize"], "share_percent"].sum()
    return f


def best_parallel_speedup(f):
    vals = [f[f"m1_w{w}"].speedup_vs_baseline for w in (1, 2, 4, 8) if f.get(f"m1_w{w}") is not None]
    return max(vals) if vals else float("nan")


def best_parallel_workers(f):
    best = None
    for w in (1, 2, 4, 8):
        r = f.get(f"m1_w{w}")
        if r is not None and (best is None or r.speedup_vs_baseline > best[1]):
            best = (w, r.speedup_vs_baseline)
    return best[0] if best else 0
