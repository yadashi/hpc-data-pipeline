"""Every figure in the report and the deck: lecture-concept diagrams (redrawn) and data charts.

Colour meaning is the same in every figure:
    blue = model computation (GPU), orange = data waiting (the bottleneck we attack),
    aqua = worker start-up, yellow = other overhead, gray = theoretical limits.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
PURPLE, GRAY, INK, INK_2, GRID = "#6a4ce2", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
NAVY = "#14213d"
PINK, CHARCOAL = "#d6336c", "#3b3f45"
TINT = {"blue": "#e3eefb", "orange": "#fde8dc", "aqua": "#d9f4ee", "yellow": "#fdf1d3",
        "gray": "#f1f1f1", "purple": "#ebe6fb"}
MACHINE_COLORS = {"Intel i5 CPU": CHARCOAL, "Apple M1": BLUE, "Intel Arc 140T": AQUA, "Tesla T4": PINK,
                  "NVIDIA A100": PURPLE}
DPI = 200

# Use Calibri when it is available (it ships with Microsoft Office), so charts match the slides.
for _dir in (Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts"),
             Path("/Library/Fonts"), Path.home() / "Library" / "Fonts", Path("C:/Windows/Fonts")):
    for _name in ("Calibri.ttf", "Calibrib.ttf", "calibri.ttf", "calibrib.ttf"):
        if (_dir / _name).exists():
            font_manager.fontManager.addfont(str(_dir / _name))

plt.rcParams.update({
    "font.family": ["Calibri", "Carlito", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
})


# ---------------------------------------------------------------- helpers
def style(ax, xlabel=None, ylabel=None, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)


def save(fig, path: Path):
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=GRAY, tc=INK, fs=11, bold=False, r=0.12, lw=1.2, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.15
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p1, p2, color=INK_2, lw=1.6, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------- lecture diagrams
def diagram_method_loop(path):
    """Lecture: the performance-engineering loop (measure, classify, change, re-measure)."""
    fig, ax = canvas(7.2, 5.6)
    cx, cy = 3.6, 2.8
    nodes = [
        ("1  Measure", "time every phase:\nstartup, data wait,\ncompute, other", 0, 1.85, BLUE, "blue"),
        ("2  Classify", "data-bound or\ncompute-bound?\nAmdahl ceiling", 2.35, 0, ORANGE, "orange"),
        ("3  Change one knob", "workers, prefetch,\npersistent, cache", 0, -1.85, AQUA, "aqua"),
        ("4  Re-measure", "same workload, seed 42;\ncompare with the\nceiling", -2.35, 0, PURPLE, "purple"),
    ]
    w, h = 2.35, 1.3
    for title, body, dx, dy, c, tint in nodes:
        x, y = cx + dx - w / 2, cy + dy - h / 2
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                    fc=TINT[tint], ec=c, lw=1.6))
        ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="center", fontsize=12.5,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + 0.5, body, ha="center", va="center", fontsize=10, color=INK_2, linespacing=1.25)
    arrow(ax, (cx + 1.2, cy + 1.75), (cx + 2.2, cy + 0.7), rad=-0.25)
    arrow(ax, (cx + 2.2, cy - 0.7), (cx + 1.2, cy - 1.75), rad=-0.25)
    arrow(ax, (cx - 1.2, cy - 1.75), (cx - 2.2, cy - 0.7), rad=-0.25)
    arrow(ax, (cx - 2.2, cy + 0.7), (cx - 1.2, cy + 1.75), rad=-0.25)
    ax.text(cx, cy + 0.12, "Repeat until the\nGPU is the limit", ha="center", va="center",
            fontsize=11, color=INK, fontweight="bold", linespacing=1.3)
    ax.text(cx, cy - 0.42, "(then the data pipeline\nis no longer worth tuning)", ha="center", va="center",
            fontsize=9, color=INK_2, linespacing=1.2)
    return save(fig, path)


def diagram_pipeline(path):
    """The training input pipeline and where each technique acts."""
    fig, ax = canvas(13.0, 4.3)
    stages = [
        ("JPG files\non SSD", TINT["gray"], GRAY),
        ("Open file +\ndecode JPEG", TINT["orange"], ORANGE),
        ("Resize\n32 → 224 px", TINT["orange"], ORANGE),
        ("ToTensor +\nNormalize", TINT["orange"], ORANGE),
        ("Collate\nbatch of 32", TINT["orange"], ORANGE),
        ("Prefetch\nqueue", TINT["yellow"], YELLOW),
        ("Copy to\nGPU memory", TINT["gray"], GRAY),
        ("Forward, loss,\nbackward, step", TINT["blue"], BLUE),
    ]
    x0, y, w, h, gap = 0.25, 1.75, 1.32, 1.05, 0.29
    xs = []
    for i, (t, fc, ec) in enumerate(stages):
        x = x0 + i * (w + gap)
        xs.append(x)
        box(ax, x, y, w, h, t, fc=fc, ec=ec, fs=10.5, bold=i in (0, 7))
        if i:
            arrow(ax, (x - gap, y + h / 2), (x, y + h / 2))
    # group brackets
    def bracket(x1, x2, yy, text, color, up=True):
        d = 0.12 if up else -0.12
        ax.plot([x1, x1, x2, x2], [yy - d, yy, yy, yy - d], color=color, lw=1.6)
        ax.text((x1 + x2) / 2, yy + (0.2 if up else -0.22), text, ha="center",
                va="bottom" if up else "top", fontsize=11, color=color, fontweight="bold")
    bracket(xs[1], xs[4] + w, y + h + 0.35, "CPU: DataLoader (main process, or N worker processes in parallel)", ORANGE)
    bracket(xs[7], xs[7] + w, y + h + 0.35, "GPU / accelerator", BLUE)
    # technique tags underneath
    tags = [
        (xs[0], xs[1] + w, "Caching: decode once into a uint8 array\n(147 MB, memory-mapped), skip open + decode", AQUA),
        (xs[1], xs[4] + w, "Parallel loading: 0, 1, 2, 4, 8 worker processes prepare batches while the GPU trains;\npersistent workers stay alive between epochs (no restart each epoch)", ORANGE),
        (xs[5], xs[5] + w, "Prefetching:\nprefetch_factor 2 or 4", YELLOW),
        (xs[6], xs[7] + w, "pin_memory (CUDA only);\nunified memory on M1", GRAY),
    ]
    rows = [0.85, 0.05, 0.85, 0.05]
    for (x1, x2, text, c), yy in zip(tags, rows):
        ax.plot([x1 + 0.05, x2 - 0.05], [yy + 0.62, yy + 0.62], color=c, lw=3, solid_capstyle="round")
        ax.text(x1 + 0.05, yy + 0.47, text, ha="left", va="top", fontsize=9.5, color=INK, linespacing=1.25)
    return save(fig, path)


def diagram_memory_hierarchy(path):
    """Lecture: memory hierarchy, and where our data lives with and without the cache."""
    fig, ax = canvas(12.0, 5.0)
    levels = [
        ("CPU caches", "KB-MB · ~1-10 ns", TINT["blue"], BLUE),
        ("RAM (unified with GPU on M1)", "8-180 GB · ~100 ns", TINT["aqua"], AQUA),
        ("SSD / disk", "100s of GB · ~50-100 µs", TINT["gray"], GRAY),
    ]
    top, base_w, h = 4.6, 5.6, 1.3
    for i, (name, spec, fc, ec) in enumerate(levels):
        y1, y0 = top - i * h - 0.05, top - (i + 1) * h + 0.05
        half_top = 0.9 + i * (base_w / 2 - 0.9) / 3
        half_bot = 0.9 + (i + 1) * (base_w / 2 - 0.9) / 3
        cx = 3.1
        ax.add_patch(Polygon([(cx - half_bot, y0), (cx + half_bot, y0), (cx + half_top, y1), (cx - half_top, y1)],
                             closed=True, fc=fc, ec=ec, lw=1.5))
        ax.text(cx, (y0 + y1) / 2 + 0.17, name, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)
        ax.text(cx, (y0 + y1) / 2 - 0.2, spec, ha="center", va="center", fontsize=9.5, color=INK_2)
    notes = [
        (3.95, "Hot loop: resize, ToTensor, Normalize run here", "still paid on every image, every epoch", BLUE),
        (2.65, "Decoded cache: 50,000 × 32×32×3 uint8 = 147 MB",
         "np.load(mmap_mode='r'): one copy in the OS page cache, shared by all workers", AQUA),
        (1.35, "50,000 JPG files (~3 KB each)", "open + decode on every access without the cache", GRAY),
    ]
    for y, head, sub, c in notes:
        arrow(ax, (6.95, y), (6.0 - (y < 2) * 0.15 - (y > 3) * 0.9, y), color=c, lw=1.8)
        ax.text(7.05, y + 0.18, head, fontsize=11, fontweight="bold", color=INK, va="center")
        ax.text(7.05, y - 0.18, sub, fontsize=9.5, color=INK_2, va="center")
    ax.text(7.05, 0.35, "Why not cache 224×224 tensors? 50,000 × 602 KB ≈ 30 GB float32\n"
            "(7.5 GB uint8): more than the M1's 8 GB, so we cache before the resize.", fontsize=9.5, color=INK_2, va="center",
            style="italic", linespacing=1.3)
    return save(fig, path)


def diagram_async_trap(path, m1_profiler_s=5.63, m1_isolated_ms=1.83):
    """Lecture: asynchronous execution makes profilers blame the wrong operation."""
    fig, ax = canvas(12.0, 4.2)
    ax.text(0.2, 3.95, "CPU (Python)", fontsize=11, fontweight="bold", color=INK, va="center")
    ax.text(0.2, 2.45, "GPU (MPS / XPU)", fontsize=11, fontweight="bold", color=INK, va="center")
    lane_cpu, lane_gpu, h = 3.35, 1.85, 0.42
    t = 1.9
    for k in ("fwd", "loss", "bwd", "step"):
        box(ax, t, lane_cpu, 0.55, h, k, fc=TINT["blue"], ec=BLUE, fs=9, r=0.06)
        t += 0.62
    box(ax, t, lane_cpu, 5.2, h, "next batch .to(device)  ->  must wait for the GPU queue to drain",
        fc=TINT["orange"], ec=ORANGE, fs=9.5, r=0.06)
    wait_end = t + 5.2
    box(ax, wait_end + 0.08, lane_cpu, 0.75, h, "copy", fc=TINT["gray"], ec=GRAY, fs=9, r=0.06)
    g = 2.2
    for k, wd in (("forward kernels", 1.9), ("backward kernels", 2.9), ("optimizer", 1.1)):
        box(ax, g, lane_gpu, wd - 0.06, h, k, fc=TINT["blue"], ec=BLUE, fs=9.5, r=0.06)
        g += wd
    for xx in (1.9, wait_end):
        ax.plot([xx, xx], [lane_gpu - 0.15, lane_cpu + h + 0.15], color=GRAY, lw=1, ls=(0, (3, 3)))
    ax.text(1.9 + 0.06, lane_gpu - 0.28, "kernels queued (returns at once)", fontsize=9, color=INK_2)
    ax.text(wait_end - 0.06, lane_gpu - 0.28, "GPU idle, sync done", fontsize=9, color=INK_2, ha="right")
    ax.text(0.2, 0.75, f"Profiler (M1, 20 batches): 'aten::copy_' / device transfer = {m1_profiler_s:.2f} s  "
            f"(about 80% of CPU time)", fontsize=11, color=ORANGE, fontweight="bold")
    ax.text(0.2, 0.3, f"Isolated, synchronised copy of one 18 MB batch = {m1_isolated_ms:.2f} ms. "
            "The wait is GPU compute, charged to the first call that has to synchronise.",
            fontsize=10.5, color=INK)
    return save(fig, path)


# ---------------------------------------------------------------- charts
def chart_baseline_breakdown(cross, path):
    """Step-time equation per machine at 0 workers: how much of the time is exposed data wait."""
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    style(ax, "Share of baseline step time (%)", grid="x")
    names = list(cross.machine)[::-1]
    data = cross.set_index("machine").loc[names]
    comp = 100 - data.measured_wait
    ax.barh(names, comp, color=BLUE, height=0.55, edgecolor="white", linewidth=2, label="Model computation")
    ax.barh(names, data.measured_wait, left=comp, color=ORANGE, height=0.55, edgecolor="white",
            linewidth=2, label="Exposed data wait")
    for i, n in enumerate(names):
        ax.text(101.5, i, f"{data.measured_wait.iloc[i]:.1f}% waiting", va="center", fontsize=10.5,
                color=INK, fontweight="bold")
        ax.text(2, i, f"{data.baseline_tp.iloc[i]:.0f} img/s", va="center", fontsize=10, color="white",
                fontweight="bold")
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_prediction(cross, path):
    """Predicted data-wait share (prep / (prep + compute)) vs measured, per machine."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    style(ax, "Predicted from per-image costs (%)", "Measured data wait (%)", grid="both")
    ax.plot([0, 80], [0, 80], color=GRAY, lw=1.2, ls=(0, (4, 3)))
    ax.text(30, 33.5, "prediction = measurement", color=INK_2, fontsize=9, rotation=39)
    spots = {"Intel i5 CPU": (12, 4, "left"), "Apple M1": (2, 25, "left"), "Intel Arc 140T": (18, 15, "left"),
             "Tesla T4": (78, 49, "right"), "NVIDIA A100": (66, 77, "right")}
    for _, r in cross.iterrows():
        c = MACHINE_COLORS.get(r.machine, INK)
        ax.scatter(r.predicted_wait, r.measured_wait, s=110, color=c, edgecolor="white", linewidth=2, zorder=3)
        tx, ty, ha = spots.get(r.machine, (r.predicted_wait + 3, r.measured_wait, "left"))
        ax.annotate(f"{r.machine}\n{r.data_ms:.2f} ms prep, {r.compute_ms:.2f} ms compute",
                    xy=(r.predicted_wait, r.measured_wait), xytext=(tx, ty), ha=ha, va="center", fontsize=8.8,
                    color=c if c != AQUA else "#00916f", fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8, shrinkA=2, shrinkB=6))
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 80)
    fig.tight_layout()
    return save(fig, path)


def chart_m1_workers(f, path):
    sweep = f["m1_sweep"]
    base_tp = f["m1_base_tp"]
    ceiling_tp = base_tp * f["m1_ceiling"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    style(ax, "DataLoader worker processes", "Throughput (images/sec)")
    ax.axhline(ceiling_tp, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(sweep.workers.max(), ceiling_tp + 0.5, f"Amdahl ceiling {ceiling_tp:.1f} img/s "
            f"({f['m1_ceiling']:.3f}×)", ha="right", va="bottom", fontsize=9.5, color=INK_2)
    ax.plot(sweep.workers, sweep.throughput_images_sec, color=BLUE, lw=2.2, marker="o", ms=9,
            mec="white", mew=2, zorder=3)
    top = sweep.throughput_images_sec.max()
    for _, r in sweep.iterrows():
        peak = r.throughput_images_sec == top
        ax.text(r.workers + (0.18 if peak else 0), r.throughput_images_sec - (0.3 if peak else 1.3),
                f"{r.throughput_images_sec:.1f}\n{r.speedup_vs_baseline:.3f}×",
                ha="left" if peak else "center", va="top", fontsize=9.5, color=INK)
    ax.set_xticks(sweep.workers)
    ax.set_ylim(base_tp - 8, ceiling_tp + 4)
    ax.set_title("Throughput: one worker reaches the ceiling", loc="left", color=INK, fontweight="bold")
    w = sweep[sweep.workers > 0]
    style(ax2, "DataLoader worker processes", "Seconds over 2 epochs")
    xs = np.arange(len(w))
    ax2.bar(xs, w.iterator_startup_sec, color=AQUA, width=0.6, label="Worker start-up", edgecolor="white")
    ax2.bar(xs, w.other_overhead_sec, bottom=w.iterator_startup_sec, color=YELLOW, width=0.6,
            label="Epoch-end teardown & other", edgecolor="white")
    for x, (a, b) in enumerate(zip(w.iterator_startup_sec, w.other_overhead_sec)):
        ax2.text(x, a + b + 1.5, f"{a + b:.0f} s", ha="center", fontsize=10, color=INK)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(int(v)) for v in w.workers])
    ax2.legend(frameon=False, loc="upper left", labelcolor=INK_2)
    ax2.set_title("Cost that grows with every extra worker", loc="left", color=INK, fontweight="bold")
    fig.tight_layout(w_pad=3)
    return save(fig, path)


def technique_family(r):
    if r.cache_mode != "none":
        return AQUA
    if r.workers == 0:
        return GRAY
    if r.persistent_workers:
        return PURPLE
    if r.prefetch_factor and r.prefetch_factor != 2:
        return YELLOW
    return BLUE


def chart_m1_techniques(f, s, path):
    d = s.sort_values("throughput_images_sec")
    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(d) + 1.6))
    style(ax, "Throughput (images/sec), Apple M1, 2 epochs", grid="x")
    colors = [technique_family(r) for _, r in d.iterrows()]
    ax.barh(d.config, d.throughput_images_sec, color=colors, height=0.62, edgecolor="white")
    ceiling = f["m1_base_tp"] * f["m1_ceiling"]
    ax.axvline(ceiling, color=INK_2, lw=1.2, ls=(0, (4, 3)))
    ax.text(ceiling + 0.4, -0.75, f"Amdahl ceiling {ceiling:.1f} img/s", fontsize=9.5, color=INK_2, va="center")
    for y, (_, r) in enumerate(d.iterrows()):
        ax.text(r.throughput_images_sec - 0.4, y, f"{r.throughput_images_sec:.1f}  ({r.speedup_vs_baseline:.3f}×)",
                va="center", ha="right", fontsize=9.5, color="white", fontweight="bold")
    ax.set_xlim(60, max(ceiling, d.throughput_images_sec.max()) + 9)
    ax.set_ylim(-1.2, len(d) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, BLUE, YELLOW, PURPLE, AQUA)]
    ax.legend(handles, ["Baseline", "Parallel loading", "Deeper prefetch", "Persistent", "Decoded cache"],
              frameon=False, ncol=3, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_m1_breakdown(s, path):
    d = s.sort_values("total_time_sec", ascending=False)
    fig, ax = plt.subplots(figsize=(12.2, 0.48 * len(d) + 1.4))
    style(ax, "Seconds over 2 epochs (100,000 images), Apple M1", grid="x")
    left = np.zeros(len(d))
    for col, name, c in (("model_computation_sec", "Model computation", BLUE),
                         ("data_waiting_sec", "Data waiting", ORANGE),
                         ("iterator_startup_sec", "Worker start-up", AQUA),
                         ("other_overhead_sec", "Other (epoch-end teardown)", YELLOW)):
        ax.barh(d.config, d[col], left=left, color=c, height=0.62, label=name, edgecolor="white", linewidth=1)
        left += d[col].to_numpy()
    for y, (_, r) in enumerate(d.iterrows()):
        ax.text(r.total_time_sec + 6, y, f"{r.total_time_sec:.0f} s · wait {r.data_waiting_percent:.1f}%",
                va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, d.total_time_sec.max() * 1.2)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_stage_costs(stages, path):
    fig, ax = plt.subplots(figsize=(12.2, 3.4))
    style(ax, "Milliseconds per image, main process, Apple M1 CPU", grid="x")
    order = ["open_file", "decode_jpeg", "read_cache", "resize_224", "to_tensor", "normalize"]
    names = {"open_file": "Open file", "decode_jpeg": "Decode JPEG", "read_cache": "Read cache",
             "resize_224": "Resize to 224", "to_tensor": "ToTensor", "normalize": "Normalize"}
    colors = {"open_file": GRAY, "decode_jpeg": ORANGE, "read_cache": AQUA, "resize_224": BLUE,
              "to_tensor": PURPLE, "normalize": YELLOW}
    seen = set()
    for y, pipe in enumerate(["cached", "uncached"]):
        part = stages[(stages.pipeline == pipe) & (stages.stage != "TOTAL")].set_index("stage")
        left = 0.0
        for st in order:
            if st not in part.index:
                continue
            v = float(part.loc[st, "mean_ms"])
            ax.barh(y, v, left=left, color=colors[st], height=0.55, edgecolor="white", linewidth=1.5,
                    label=None if st in seen else names[st])
            seen.add(st)
            if v > 0.08:
                ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white",
                        fontweight="bold")
            left += v
        ax.text(left + 0.02, y, f"{left:.2f} ms", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["With decoded cache", "Without cache"])
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.legend(frameon=False, ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_intel(f, path):
    w = f["intel_sweep"].sort_values("workers")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    style(ax, "DataLoader worker processes", "Throughput (images/sec)")
    ceiling = f["intel_base_tp"] * f["intel_ceiling"]
    ax.axhline(ceiling, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(8, ceiling - 1.2, f"Amdahl ceiling {ceiling:.0f} img/s ({f['intel_ceiling']:.2f}×)", ha="right",
            va="top", fontsize=9.5, color=INK_2)
    ax.plot(w.workers, w.throughput, color=AQUA, lw=2.2, marker="o", ms=9, mec="white", mew=2, zorder=3)
    for _, r in w.iterrows():
        below = r.workers in (0, 2)
        ax.text(r.workers + (0.15 if r.workers == 0 else 0), r.throughput + (-4.5 if below else 2),
                f"{r.throughput:.0f} ({r.speedup:.2f}×)", ha="left" if r.workers == 0 else "center",
                fontsize=9.5, color=INK)
    ax.set_xticks(w.workers)
    ax.set_ylim(60, 122)
    ax.set_title("Throughput beats the Amdahl ceiling...", loc="left", color=INK, fontweight="bold")
    style(ax2, "DataLoader worker processes", "Milliseconds per image")
    ax2.bar(w.workers.astype(str), w.compute_ms_per_img, color=BLUE, width=0.6, edgecolor="white")
    for x, v in enumerate(w.compute_ms_per_img):
        ax2.text(x, v + 0.2, f"{v:.2f}", ha="center", fontsize=10, color=INK)
    ax2.set_title("...because GPU compute per image also fell", loc="left", color=INK, fontweight="bold")
    ax2.set_ylim(0, 14.5)
    fig.tight_layout(w_pad=3)
    return save(fig, path)


def chart_a100_progression(steps, path):
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    style(ax, None, "Throughput (images/sec)")
    x = np.arange(len(steps))
    colors = [ORANGE if ("loader" in s.lower() or "series" in s.lower()) else
              (GRAY if "no gain" in s.lower() else BLUE) for s in steps.limit]
    ax.bar(x, steps.throughput, color=colors, width=0.62, edgecolor="white")
    ax.scatter(x, steps.gpu_ceiling, marker="_", s=900, color=INK_2, lw=2, zorder=3)
    base = steps.throughput.iloc[0]
    for i, r in steps.iterrows():
        ax.text(i, r.throughput / 2, f"{r.throughput:,.0f}\n{r.throughput / base:.1f}×", ha="center",
                va="center", fontsize=9.5, color="white", fontweight="bold")
        ax.text(i, max(r.throughput, r.gpu_ceiling) + 70, f"wait {r.data_wait_pct:.0f}%", ha="center",
                fontsize=9.5, color=ORANGE if r.data_wait_pct > 10 else INK_2)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(", ", ",\n").replace(" & ", " &\n") for c in steps.change], fontsize=9.5)
    ax.set_ylim(0, steps.gpu_ceiling.max() * 1.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE, GRAY)] + [
        plt.Line2D([], [], color=INK_2, lw=2)]
    ax.legend(handles, ["Limited by data loading (CPU)", "Limited by the GPU", "No gain", "GPU-only ceiling"],
              frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_speedup_vs_ceiling(cross, path):
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    style(ax, None, "Speedup over own 0-worker baseline (×)")
    x = np.arange(len(cross))
    ax.bar(x - 0.19, cross.ceiling, width=0.36, color="#d9d9d9", label="Amdahl ceiling 1/(1-f)", edgecolor="white")
    ax.bar(x + 0.19, cross.best_parallel_x, width=0.36,
           color=[MACHINE_COLORS.get(m, BLUE) for m in cross.machine], label="Measured, best worker count",
           edgecolor="white")
    for i, r in cross.iterrows():
        ax.text(i - 0.19, r.ceiling + 0.05, f"{r.ceiling:.2f}×", ha="center", fontsize=9.5, color=INK_2)
        ax.text(i + 0.19, r.best_parallel_x + 0.05, f"{r.best_parallel_x:.2f}×\n({r.best_parallel_workers} w)",
                ha="center", fontsize=9.5, color=INK, fontweight="bold")
    ax.axhline(1, color=INK_2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n", 1) for m in cross.machine])
    ax.set_ylim(0, cross[["ceiling", "best_parallel_x"]].max().max() * 1.25)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK_2)
    fig.tight_layout()
    return save(fig, path)


def chart_i5(f, threads, path):
    """Abhineet's CPU-only laptop: workers barely matter; the compute side (threads) is the limit."""
    w = f["i5_sweep"].sort_values("workers")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    style(ax, "DataLoader worker processes", "Throughput (images/sec)")
    ceiling = f["i5_base_tp"] * f["i5_ceiling"]
    ax.axhline(ceiling, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(8, ceiling + 0.08, f"Amdahl ceiling {ceiling:.1f} img/s ({f['i5_ceiling']:.3f}×)", ha="right",
            va="bottom", fontsize=9.5, color=INK_2)
    ax.plot(w.workers, w.steady_throughput, color=CHARCOAL, lw=1.4, ls=(0, (2, 2)), marker="o", ms=6,
            label="Excluding worker start-up")
    ax.plot(w.workers, w.throughput, color=CHARCOAL, lw=2.2, marker="o", ms=9, mec="white", mew=2, zorder=3,
            label="All-inclusive")
    for _, r in w.iterrows():
        ax.text(r.workers, r.throughput - 0.3, f"{r.throughput:.1f}", ha="center", va="top", fontsize=9.5, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(w.workers)
    ax.set_ylim(10.5, 16.6)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK_2)
    ax.set_title("Workers: within noise of the 1.045× ceiling", loc="left", color=INK, fontweight="bold")
    style(ax2, "PyTorch compute threads", "Speedup over 1 thread (×)", grid="both")
    p = np.linspace(1, 16, 100)
    serial = float(threads.karp_flatt.dropna().iloc[-1])
    ax2.plot(p, p, color=GRAY, lw=1.2, ls=(0, (4, 3)))
    ax2.text(5.3, 5.6, "ideal (linear)", color=INK_2, fontsize=9, ha="right")
    ax2.plot(p, 1 / (serial + (1 - serial) / p), color=ORANGE, lw=1.6, label=f"Amdahl, serial fraction {serial:.2f}")
    ax2.plot(threads.threads, threads.speedup, color=CHARCOAL, lw=2.2, marker="o", ms=8, mec="white", mew=2,
             label="Measured (synthetic data)", zorder=3)
    for _, r in threads.iterrows():
        if r.threads in (4, 12, 16):
            ax2.text(r.threads, r.speedup + 0.25, f"{r.speedup:.2f}×", ha="center", fontsize=9.5, color=INK)
    ax2.set_xlim(0, 17)
    ax2.set_ylim(0, 7)
    ax2.set_xticks([1, 2, 4, 6, 8, 12, 16])
    ax2.legend(frameon=False, loc="upper right", labelcolor=INK_2)
    ax2.set_title("Compute threads: Amdahl caps the CPU at ~2.6×", loc="left", color=INK, fontweight="bold")
    fig.tight_layout(w_pad=3)
    return save(fig, path)


def chart_t4(f, t4, path):
    """Abhineet's Colab T4 progression, and basic vs optimised pipeline at three settings."""
    prog = f["t4_prog"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [2.15, 1]})
    style(ax, None, "Throughput (images/sec)")
    x = np.arange(len(prog))
    color = {"Data loader": ORANGE, "Copy to GPU": YELLOW, "GPU": BLUE}
    ax.bar(x, prog.throughput, color=[color.get(l, GRAY) for l in prog.limit], width=0.64, edgecolor="white")
    demand = f["t4_demand"]
    ax.axhline(demand, color=INK_2, lw=1.4, ls=(0, (4, 3)))
    ax.text(-0.4, demand + 22, f"GPU demand with AMP: {demand:.0f} img/s", fontsize=9.5, color=INK_2)
    for i, (_, r) in enumerate(prog.iterrows()):
        ax.text(i, r.throughput / 2, f"{r.throughput:.0f}\n{r.speedup:.2f}×", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
        ax.text(i, r.throughput + 14, f"wait {r.data_wait_pct:.0f}%", ha="center", fontsize=9,
                color=ORANGE if r.data_wait_pct > 10 else INK_2, bbox=dict(fc="white", ec="none", pad=0.5))
    short = {"GA1_basic_w0": "Start: JPGs,\n0 workers", "GA2_folder_w2": "+ 2\nworkers",
             "GA3_w2_persistent": "+ persistent\nworkers", "GA4_w2_pin": "+ pinned\nmemory",
             "GA5_batch_transform": "+ resize &\nnormalise\non GPU", "GA6_shards": "+ packed\nshards",
             "GA7_cache_w2": "+ decoded\ncache", "GA7_cache_w0": "cache,\n0 workers"}
    ax.set_xticks(x)
    ax.set_xticklabels([short.get(r.run, r.change) for _, r in prog.iterrows()], fontsize=9)
    ax.set_ylim(0, demand * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, YELLOW, BLUE)]
    ax.legend(handles, ["Limited by data loading (CPU)", "Limited by copy to GPU", "Limited by the GPU"],
              frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2, fontsize=9.5)
    style(ax2, None, "Throughput (images/sec)")
    pairs = [("fp32\nbatch 32", f["t4_fp32_basic"], f["t4_fp32_best"]),
             ("AMP\nbatch 32", f["t4_base_tp"], float(t4.set_index("run").loc["GA7_cache_w0", "throughput"])),
             ("AMP\nbatch 256", f["t4_b256_basic"], f["t4_b256_best"])]
    xx = np.arange(len(pairs))
    ax2.bar(xx - 0.19, [p[1] for p in pairs], width=0.36, color=ORANGE, label="Basic pipeline", edgecolor="white")
    ax2.bar(xx + 0.19, [p[2] for p in pairs], width=0.36, color=BLUE, label="Optimised pipeline", edgecolor="white")
    for i, (_, b, o) in enumerate(pairs):
        ax2.text(i - 0.19, b + 15, f"{b:.0f}", ha="center", fontsize=9, color=INK)
        ax2.text(i + 0.19, o + 15, f"{o:.0f}\n{o / b:.2f}×", ha="center", fontsize=9, color=INK, fontweight="bold")
    ax2.set_xticks(xx)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=9.5)
    ax2.set_ylim(0, demand * 1.32)
    ax2.legend(frameon=False, loc="upper left", labelcolor=INK_2, fontsize=9.5)
    ax2.set_title("A faster GPU makes the pipeline matter more", loc="left", color=INK, fontweight="bold", fontsize=11)
    fig.tight_layout(w_pad=2.5)
    return save(fig, path)


def chart_roofline(roof, peaks, path):
    """Lecture roofline: every machine's roof and its baseline/best training runs (ResNet-18, 224 px)."""
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    style(ax, "Arithmetic intensity (FLOP per byte of DRAM traffic, modelled)",
          "Achieved TFLOP/s  (training FLOPs × images/s)", grid="both")
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = np.logspace(np.log10(8), np.log10(400), 200)
    order = ["NVIDIA A100", "Tesla T4", "Intel Arc 140T", "Apple M1", "Intel i5 CPU"]
    pk = peaks.set_index("machine")
    handles = []
    for m in order:
        c = MACHINE_COLORS[m]
        r = pk.loc[m]
        bw = r.bandwidth_gbs / 1000
        ax.plot(xs, np.minimum(r.roof_tflops, bw * xs), color=c, lw=2.2, solid_capstyle="round")
        tag = f"{r.roof_tflops:g}"
        if not np.isnan(r.low_precision_tflops):
            ax.plot(xs, np.minimum(r.low_precision_tflops, bw * xs), color=c, lw=1.4, ls=(0, (5, 3)))
            ax.text(400, r.low_precision_tflops * 1.08, f"{r.low_precision_label.split(' (')[0]}  {r.low_precision_tflops:g}",
                    ha="right", va="bottom", fontsize=8.8, color=c)
            tag = f"{r.roof_tflops:g} / {r.low_precision_tflops:g}"
        ax.text(400, r.roof_tflops * 1.08, f"{r.roof_label.split(' (')[0]}  {r.roof_tflops:g}", ha="right",
                va="bottom", fontsize=8.8, color=c)
        handles.append(plt.Line2D([], [], color=c, lw=2.2, marker="o", ms=7,
                                  label=f"{m}: {r.bandwidth_gbs:,.4g} GB/s, {tag} TFLOP/s"))
    jitter = {"Apple M1": 0.94, "Intel Arc 140T": 1.06}
    for m in order:
        part = roof[roof.machine == m].set_index("which")
        c = MACHINE_COLORS[m]
        b, k = part.loc["baseline"], part.loc["best"]
        bx, kx = b.intensity * jitter.get(m, 1), k.intensity * jitter.get(m, 1)
        ax.scatter(bx, b.end_to_end_tflops, s=120, facecolor="white", edgecolor=c, linewidth=2, zorder=4)
        ax.scatter(kx, k.end_to_end_tflops, s=55, color=c, edgecolor="white", linewidth=1, zorder=5)
        if k.end_to_end_tflops / b.end_to_end_tflops > 1.12:
            ax.add_patch(FancyArrowPatch((bx, b.end_to_end_tflops * 1.1), (kx, k.end_to_end_tflops / 1.1),
                                         arrowstyle="-|>", mutation_scale=11, color=c, lw=1.3))
        left = m in ("Apple M1",)
        ax.text(kx * (0.9 if left else 1.12), k.end_to_end_tflops,
                f"{b.e2e_pct_of_roof:.0f}% → {k.e2e_pct_of_roof:.0f}% of roof", ha="right" if left else "left", va="center", fontsize=9,
                color=c, fontweight="bold")
    ax.set_xlim(8, 400)
    ax.set_ylim(0.08, 900)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    handles += [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=INK_2, mew=2,
                           label="Baseline pipeline (0 workers), end to end"),
                plt.Line2D([], [], ls="", marker="o", ms=7, color=INK_2, label="Best pipeline, end to end"),
                plt.Line2D([], [], color=INK_2, lw=1.4, ls=(0, (5, 3)), label="16-bit tensor-core roof")]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8.8, labelcolor=INK_2, ncol=2,
              columnspacing=1.6)
    fig.tight_layout()
    return save(fig, path)


def chart_m1_resources(s, path):
    d = s.sort_values("workers")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    labels = [c.replace(", prefetch 2", "").replace("cache (mmap)", "cache") for c in d.config]
    y = np.arange(len(d))
    style(ax, "Average CPU utilisation (%)", grid="x")
    ax.barh(y - 0.18, d.system_cpu_avg_percent, height=0.34, color=BLUE, label="Whole system")
    ax.barh(y + 0.18, d.process_cpu_avg_percent, height=0.34, color=AQUA, label="Training process only")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK_2)
    style(ax2, "Peak resident memory of the training process (MB)", grid="x")
    ax2.barh(y, d.process_rss_peak_mb, height=0.55, color=PURPLE)
    for yy, v in zip(y, d.process_rss_peak_mb):
        ax2.text(v + 5, yy, f"{v:.0f}", va="center", fontsize=9, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    fig.tight_layout(w_pad=2)
    return save(fig, path)


def build_all(team, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    f = team.facts
    figs = {
        "method_loop": diagram_method_loop(out / "d1_method_loop.png"),
        "pipeline": diagram_pipeline(out / "d2_pipeline_flow.png"),
        "memory": diagram_memory_hierarchy(out / "d3_memory_hierarchy.png"),
        "async": diagram_async_trap(out / "d4_async_profiler_trap.png"),
        "baseline": chart_baseline_breakdown(f["cross"], out / "c1_baseline_breakdown.png"),
        "prediction": chart_prediction(f["cross"], out / "c2_predicted_vs_measured.png"),
        "m1_workers": chart_m1_workers(f, out / "c3_m1_worker_scaling.png"),
        "m1_techniques": chart_m1_techniques(f, team.m1, out / "c4_m1_techniques.png"),
        "m1_breakdown": chart_m1_breakdown(team.m1, out / "c5_m1_time_breakdown.png"),
        "intel": chart_intel(f, out / "c6_intel_workers.png"),
        "a100": chart_a100_progression(team.a100_steps, out / "c7_a100_progression.png"),
        "ceiling": chart_speedup_vs_ceiling(f["cross"], out / "c8_speedup_vs_ceiling.png"),
        "m1_resources": chart_m1_resources(team.m1, out / "c9_m1_resources.png"),
        "i5": chart_i5(f, team.i5_threads, out / "c11_i5_cpu.png"),
        "t4": chart_t4(f, team.t4, out / "c12_t4_progression.png"),
        "roofline": chart_roofline(f["roofline"], team.peaks, out / "c13_roofline.png"),
    }
    if team.stages is not None:
        figs["stages"] = chart_stage_costs(team.stages, out / "c10_preprocessing_stages.png")
    return figs
