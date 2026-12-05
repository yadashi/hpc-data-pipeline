"""Load every team member's results and compute the numbers the report quotes.

Sources (edit or add rows when new runs arrive, then rebuild):
    results/benchmark_final.csv              Shiv, Apple M1 (read live, so new runs appear automatically)
    results/preprocessing_profile/*.csv      Shiv, per-stage preprocessing cost (optional)
    report/data/intel_xpu_ashish.csv         Ashish, Intel Core Ultra 7 + Arc 140T (XPU)
    report/data/a100_rajesh_sweep.csv        Rajesh, NVIDIA A100 (CUDA), worker/prefetch/persistent runs
    report/data/a100_progression.csv         Rajesh, step-by-step bottleneck progression
    report/data/cpu_i5_abhineet.csv          Abhineet, Intel i5-1240P laptop, CPU only (workers, persistent)
    report/data/cpu_i5_threads.csv           Abhineet, PyTorch thread sweep on the i5 (synthetic data)
    report/data/t4_abhineet.csv              Abhineet, Colab Tesla T4 progression (AMP and fp32)
    report/data/machines.csv                 hardware of each machine
    report/data/roofline_peaks.csv           peak FLOP/s and memory bandwidth per machine (datasheets/estimates)
    report/data/resnet18_workload.csv        FLOPs and modelled DRAM bytes per image (report/workload_model.py)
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
    i5: pd.DataFrame
    i5_threads: pd.DataFrame
    t4: pd.DataFrame
    peaks: pd.DataFrame
    workload: pd.DataFrame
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
    team = Team(machines, m1, raw, intel, a100, steps, pd.read_csv(DATA / "cpu_i5_abhineet.csv"),
                pd.read_csv(DATA / "cpu_i5_threads.csv"), pd.read_csv(DATA / "t4_abhineet.csv"),
                pd.read_csv(DATA / "roofline_peaks.csv"), pd.read_csv(DATA / "resnet18_workload.csv"), stages)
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

    # Intel i5-1240P laptop, CPU only (Abhineet)
    c0 = pick(t.i5, "workers", 0)
    cw = t.i5[t.i5.experiment == "workers"].copy()
    cw["speedup"] = cw.throughput / c0.throughput
    cbest = cw.loc[cw.throughput.idxmax()]
    f.update(i5_base_tp=c0.throughput, i5_base_wait=c0.data_wait_pct, i5_data_ms=c0.data_ms_per_img,
             i5_compute_ms=c0.compute_ms_per_img, i5_ceiling=1 / (1 - c0.data_wait_pct / 100),
             i5_best=cbest, i5_sweep=cw, i5_threads_best=t.i5_threads.speedup.max())
    for w in (1, 2):
        on = t.i5[(t.i5.experiment == "persistent_on") & (t.i5.workers == w)].iloc[0]
        off = t.i5[(t.i5.experiment == "persistent_off") & (t.i5.workers == w)].iloc[0]
        f[f"i5_pers_gain_w{w}"] = pct(on.throughput, off.throughput)
        f[f"i5_pers_startup_cut_w{w}"] = (1 - on.startup_sec / off.startup_sec) * 100

    # Tesla T4 on Colab (Abhineet). Per-image costs follow from the time shares and throughput.
    t4 = t.t4
    prog = t4[t4.group == "progression"].copy()
    g0 = prog.iloc[0]
    prog["speedup"] = prog.throughput / g0.throughput
    by_run = t4.set_index("run")
    f.update(t4_base_tp=g0.throughput, t4_base_wait=g0.data_wait_pct,
             t4_data_ms=g0.data_wait_pct / 100 / g0.throughput * 1000,
             t4_compute_ms=g0.compute_pct / 100 / g0.throughput * 1000,
             t4_ceiling=1 / (1 - g0.data_wait_pct / 100), t4_prog=prog,
             t4_demand=by_run.loc["G_demand_amp", "throughput"],
             t4_w2=by_run.loc["GA2_folder_w2"], t4_w2_x=by_run.loc["GA2_folder_w2", "throughput"] / g0.throughput,
             t4_gpu_transform_x=by_run.loc["GA5_batch_transform", "throughput"] / by_run.loc["GA4_w2_pin", "throughput"],
             t4_cache_x=by_run.loc["GA7_cache_w0", "throughput"] / g0.throughput,
             t4_cache_vs_transform=pct(by_run.loc["GA7_cache_w2", "throughput"], by_run.loc["GA5_batch_transform", "throughput"]),
             t4_pers_gain=pct(by_run.loc["GA3_w2_persistent", "throughput"], by_run.loc["GA2_folder_w2", "throughput"]),
             t4_pin_gain=pct(by_run.loc["GA4_w2_pin", "throughput"], by_run.loc["GA3_w2_persistent", "throughput"]),
             t4_pf8_gain=pct(by_run.loc["GP_pf8", "throughput"], by_run.loc["GP_pf2", "throughput"]),
             t4_fp32_basic=by_run.loc["GF1_basic_w0", "throughput"], t4_fp32_best=by_run.loc["GF7_cache_w0", "throughput"],
             t4_b256_basic=by_run.loc["GB256_basic", "throughput"], t4_b256_best=by_run.loc["GB256_cache", "throughput"])
    f["t4_fp32_x"] = f["t4_fp32_best"] / f["t4_fp32_basic"]
    f["t4_b256_x"] = f["t4_b256_best"] / f["t4_b256_basic"]

    # Cross-machine model: exposed data wait ~ prep / (prep + compute) when 0 workers run them in series.
    rows = []
    for name, data_ms, compute_ms, measured, tp, best_x, best_w, ceiling in (
        ("Intel i5 CPU", f["i5_data_ms"], f["i5_compute_ms"], f["i5_base_wait"], f["i5_base_tp"],
         cbest.speedup, int(cbest.workers), f["i5_ceiling"]),
        ("Apple M1", f["m1_base_data_ms"], f["m1_base_compute_ms"], f["m1_base_wait"], f["m1_base_tp"],
         best_parallel_speedup(f), best_parallel_workers(f), f["m1_ceiling"]),
        ("Intel Arc 140T", f["intel_data_ms"], f["intel_compute_ms"], f["intel_base_wait"], f["intel_base_tp"],
         ibest.speedup, int(ibest.workers), f["intel_ceiling"]),
        ("NVIDIA A100", f["a100_data_ms"], f["a100_compute_ms"], f["a100_base_wait"], f["a100_base_tp"],
         abest.speedup, int(abest.workers), f["a100_ceiling"]),
        ("Tesla T4", f["t4_data_ms"], f["t4_compute_ms"], f["t4_base_wait"], f["t4_base_tp"],
         f["t4_w2_x"], 2, f["t4_ceiling"]),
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
    order = ["Intel i5 CPU", "Apple M1", "Intel Arc 140T", "Tesla T4", "NVIDIA A100"]
    f["cross"] = pd.DataFrame(rows).set_index("machine").loc[order].reset_index()
    f["cross_max_gap"] = (f["cross"].predicted_wait - f["cross"].measured_wait).abs().max()
    f["roofline"] = roofline_points(t, f)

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


def roofline_points(t: Team, f: dict) -> pd.DataFrame:
    """Baseline and best configuration of every machine as roofline points.

    Achieved FLOP/s = training FLOPs per image x images per second. 'end_to_end' uses the full
    throughput (includes data waiting); 'compute' uses only the time spent computing.
    """
    wl = t.workload[t.workload.image_px == 224]

    def intensity(precision, batch):
        r = wl[(wl.precision == precision) & (wl.batch == batch)]
        return float(r.intensity_flop_per_byte.iloc[0])

    gflop = float(wl.train_gflop_per_image.iloc[0])
    peaks = t.peaks.set_index("machine")
    steps = t.a100_steps
    m1_best = f["m1_best"]
    pts = [
        # machine, which, label, precision, batch, img/s end to end, compute ms per image
        ("Intel i5 CPU", "baseline", "0 workers", "fp32", 32, f["i5_base_tp"], f["i5_compute_ms"]),
        ("Intel i5 CPU", "best", f"{int(f['i5_best'].workers)} workers", "fp32", 32, f["i5_best"].throughput,
         f["i5_best"].compute_ms_per_img),
        ("Apple M1", "baseline", "0 workers", "fp32", 32, f["m1_base_tp"], f["m1_base_compute_ms"]),
        ("Apple M1", "best", m1_best.config, "fp32", 32, m1_best.throughput_images_sec,
         m1_best.compute_cost_per_image_ms),
        ("Intel Arc 140T", "baseline", "0 workers", "fp32", 32, f["intel_base_tp"], f["intel_compute_ms"]),
        ("Intel Arc 140T", "best", f"{int(f['intel_best'].workers)} workers", "fp32", 32, f["intel_best"].throughput,
         f["intel_best"].compute_ms_per_img),
        ("Tesla T4", "baseline", "AMP, 0 workers", "16-bit", 32, f["t4_base_tp"], f["t4_compute_ms"]),
        ("Tesla T4", "best", "AMP, batch 256, cache + GPU transform", "16-bit", 256, f["t4_b256_best"],
         0.962 / f["t4_b256_best"] * 1000),
        ("NVIDIA A100", "baseline", "TF32, 0 workers", "fp32", 32, f["a100_base_tp"], f["a100_compute_ms"]),
        ("NVIDIA A100", "best", "bf16, batch 128, 10 workers", "16-bit", 128, f["a100_final"],
         float(steps.loc[steps.throughput.idxmax(), "compute_ms_per_img"])),
    ]
    rows = []
    for machine, which, label, precision, batch, tp, compute_ms in pts:
        pk = peaks.loc[machine]
        roof_tflops = pk.low_precision_tflops if precision == "16-bit" and pd.notna(pk.low_precision_tflops) \
            else pk.roof_tflops
        ai = intensity(precision, batch)
        attainable = min(roof_tflops, pk.bandwidth_gbs * ai / 1000)
        e2e = tp * gflop / 1000
        comp = gflop / compute_ms
        rows.append({"machine": machine, "which": which, "label": label, "precision": precision, "batch": batch,
                     "intensity": ai, "end_to_end_tflops": e2e, "compute_tflops": comp,
                     "attainable_tflops": attainable, "roof_tflops": roof_tflops,
                     "bandwidth_gbs": pk.bandwidth_gbs, "memory_bound": pk.bandwidth_gbs * ai / 1000 < roof_tflops,
                     "e2e_pct_of_roof": e2e / attainable * 100, "compute_pct_of_roof": comp / attainable * 100})
    return pd.DataFrame(rows)
