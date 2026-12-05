#!/usr/bin/env python3
"""Build the project presentation (.pptx) and report (.docx) from the latest results.

Everything is regenerated from data, so after new runs (or new team data) just run:

    .venv/bin/python report/build_report.py

Inputs:  results/benchmark_final.csv (M1, live), results/preprocessing_profile/ (optional),
         report/data/*.csv (Intel XPU, A100, machines).
Outputs: report/output/HPC_Data_Pipeline_Presentation.pptx
         report/output/HPC_Data_Pipeline_Report.docx
         report/output/figures/*.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figures as F  # noqa: E402
import team_data  # noqa: E402
from team_data import m1_row  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.shared import Inches as DIn, Pt as DPt, RGBColor as DRGB  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn as dqn  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "output"
PROJECT = "Optimisation of Data Pipelines for AI/ML Workloads"
TEAM = "Shiv  ·  Rajesh Kumar  ·  Ashish Trivedi"
HEAD, BODY = "Cambria", "Calibri"


def rgb(hex_):
    return RGBColor.from_string(hex_.lstrip("#").upper())


NAVY, INK, INK2, MUTED = rgb("14213d"), rgb("191919"), rgb("4d4d4d"), rgb("8a8a8a")
WHITE = rgb("ffffff")
COL = {k: rgb(v) for k, v in dict(blue=F.BLUE, orange=F.ORANGE, aqua=F.AQUA, yellow=F.YELLOW,
                                    purple=F.PURPLE, gray=F.GRAY).items()}
TINTS = {k: rgb(v) for k, v in F.TINT.items()}


# ======================================================================= text helpers
def x(v, d=2):
    return "pending" if v is None else f"{v:.{d}f}×"


def tp(row):
    return "pending" if row is None else f"{row.throughput_images_sec:.1f} img/s"


def signed(v, d=1):
    return "pending" if v is None else f"{v:+.{d}f}%"


def build_content(team):
    """All numbers and sentences shared by the deck and the report."""
    f = team.facts
    s = team.m1
    c = {}
    w1, w2, w4, w8 = (f[f"m1_w{w}"] for w in (1, 2, 4, 8))
    c["m1_w1_x"] = w1.speedup_vs_baseline if w1 is not None else None
    c["m1_w8_x"] = w8.speedup_vs_baseline if w8 is not None else None
    c["pf4_gain"] = None if f["m1_pf4"] is None or w4 is None else \
        (f["m1_pf4"].throughput_images_sec / w4.throughput_images_sec - 1) * 100
    c["cache4_gain"] = None if f["m1_cache4"] is None or w4 is None else \
        (f["m1_cache4"].throughput_images_sec / w4.throughput_images_sec - 1) * 100
    c["cache4p_gain"] = None if f["m1_cache4p"] is None or f["m1_pers"] is None else \
        (f["m1_cache4p"].throughput_images_sec / f["m1_pers"].throughput_images_sec - 1) * 100
    cross = f["cross"].set_index("machine")
    c["cross"] = cross
    # Run matrix on the M1 with status
    matrix = [
        ("Baseline", 0, None, False, "none"), ("Parallel loading", 1, 2, False, "none"),
        ("Parallel loading", 2, 2, False, "none"), ("Parallel loading", 4, 2, False, "none"),
        ("Parallel loading", 8, 2, False, "none"), ("Caching", 0, None, False, "mmap"),
        ("Persistent workers", 4, 2, True, "none"), ("Combined", 4, 2, True, "mmap"),
        ("Prefetching", 4, 4, False, "none"), ("Caching + workers", 4, 2, False, "mmap"),
    ]
    rows = []
    for tech, w, pf, pers, cache in matrix:
        r = m1_row(s, w, prefetch=pf or 2, persistent=pers, cache=cache)
        rows.append([tech, str(w), "-" if pf is None else str(pf), "on" if pers else "off",
                     "mmap" if cache == "mmap" else "-",
                     "pending" if r is None else f"{r.throughput_images_sec:.1f}",
                     "pending" if r is None else f"{r.speedup_vs_baseline:.3f}×"])
    c["matrix"] = rows
    c["m1_done"] = sum(r[5] != "pending" for r in rows)
    # Technique x machine table
    c["tech_table"] = [
        ["Technique", "Apple M1 (MPS)", "Intel Arc 140T (XPU)", "NVIDIA A100 (CUDA)"],
        ["Baseline data wait (0 workers)", f"{f['m1_base_wait']:.1f}%", f"{f['intel_base_wait']:.1f}%",
         f"{f['a100_base_wait']:.1f}%"],
        ["Amdahl ceiling 1/(1-f)", x(f["m1_ceiling"]), x(f["intel_ceiling"]), x(f["a100_ceiling"])],
        ["Parallel loading (best, batch 32)",
         f"{x(cross.loc['Apple M1', 'best_parallel_x'])} at {int(cross.loc['Apple M1', 'best_parallel_workers'])} worker",
         f"{x(cross.loc['Intel Arc 140T', 'best_parallel_x'])} at {int(cross.loc['Intel Arc 140T', 'best_parallel_workers'])} workers",
         f"{x(cross.loc['NVIDIA A100', 'best_parallel_x'])} at {int(cross.loc['NVIDIA A100', 'best_parallel_workers'])} workers"],
        ["Deeper prefetch (4 vs 2)", signed(c["pf4_gain"]), "not run",
         f"{signed(f['a100_pf4_vs_pf2'])} (batch 128)"],
        ["Persistent workers", f"{signed(f.get('m1_pers_gain'))} (4 workers)",
         f"{signed(f['intel_pers_gain'])} (1 epoch: not valid)", f"{signed(f['a100_pers_gain'])} (5 epochs)"],
        ["Decoded-image cache", f"{signed(f.get('m1_cache_gain'))} (0 workers)", "not run", "not run"],
        ["Batch 128 + bf16 + channels_last", "not run", "batch 128: -10% (4 workers)",
         f"{x(f['a100_final_x'])} total with 10 workers"],
    ]
    return c


# ======================================================================= PPTX helpers
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, dark=False, footer=True):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = NAVY if dark else WHITE
        if footer and not dark:
            self.text(s, 0.6, 7.0, 9, 0.3, PROJECT, size=10, color=MUTED)
            self.text(s, 11.73, 7.0, 1.0, 0.3, str(self.n), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
        return s

    def text(self, s, x_, y, w, h, content, size=15, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, italic=False, name=None):
        """content: a string, or a list of paragraphs; a paragraph is a string or a list of
        (text, {size,color,bold,italic}) runs. A paragraph starting with '• ' becomes a real bullet."""
        tb = s.shapes.add_textbox(Inches(x_), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        paras = content if isinstance(content, list) else [content]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            bullet = isinstance(para, str) and para.startswith("• ")
            runs = [(para[2:] if bullet else para, {})] if isinstance(para, str) else para
            for t, o in runs:
                r = p.add_run()
                r.text = t
                r.font.name = o.get("font", font)
                r.font.size = Pt(o.get("size", size))
                r.font.bold = o.get("bold", bold)
                r.font.italic = o.get("italic", italic)
                r.font.color.rgb = o.get("color", color)
            if len(paras) > 1:
                p.space_after = Pt(o.get("after", 7) if runs else 7)
            if bullet:
                ppr = p._p.get_or_add_pPr()
                ppr.set("marL", str(Emu(Inches(0.22))))
                ppr.set("indent", str(-Emu(Inches(0.2))))
                bu_clr = ppr.makeelement(qn("a:buClr"), {})
                clr = bu_clr.makeelement(qn("a:srgbClr"), {"val": "F47230"})
                bu_clr.append(clr)
                ppr.append(bu_clr)
                ppr.append(ppr.makeelement(qn("a:buChar"), {"char": "•"}))
        return tb

    def title(self, s, text, sub=None):
        self.text(s, 0.6, 0.38, 12.1, 0.95, text, size=27, color=NAVY, bold=True, font=HEAD,
                  anchor=MSO_ANCHOR.TOP, name="Title")
        if sub:
            self.text(s, 0.6, 1.3, 12.1, 0.4, sub, size=14, color=INK2)

    def rect(self, s, x_, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
        sh = s.shapes.add_shape(shape, Inches(x_), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        if line is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = line
            sh.line.width = Pt(1.25)
        sh.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        sh.text_frame.text = ""
        return sh

    def badge(self, s, x_, y, label, color, d=0.46, size=14):
        c = self.rect(s, x_, y, d, d, color, shape=MSO_SHAPE.OVAL)
        tf = c.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, WHITE, BODY
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        return c

    def card(self, s, x_, y, w, h, head, body, color="blue", label=None, body_size=13):
        """Motif: tinted rounded card with a coloured numbered circle."""
        self.rect(s, x_, y, w, h, TINTS[color])
        self.badge(s, x_ + 0.2, y + 0.2, label or "", COL[color], d=0.42, size=13)
        self.text(s, x_ + 0.75, y + 0.2, w - 0.95, 0.45, head, size=15, bold=True, color=INK,
                  anchor=MSO_ANCHOR.MIDDLE)
        self.text(s, x_ + 0.25, y + 0.78, w - 0.45, h - 0.9, body, size=body_size, color=INK2)

    def stat(self, s, x_, y, w, big, label, color=NAVY, big_size=40, label_color=INK2):
        self.text(s, x_, y, w, 0.8, big, size=big_size, bold=True, color=color, font=HEAD)
        self.text(s, x_, y + 0.8, w, 0.7, label, size=13, color=label_color)

    def picture(self, s, path, x_, y, w, h):
        iw, ih = Image.open(path).size
        scale = min(w / (iw / 100), h / (ih / 100))
        pw, ph = iw / 100 * scale, ih / 100 * scale
        pic = s.shapes.add_picture(str(path), Inches(x_ + (w - pw) / 2), Inches(y), Inches(pw), Inches(ph))
        return pic

    def table(self, s, x_, y, w, rows, widths, size=12, header=NAVY, row_h=0.36, highlight_col=None):
        shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x_), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
        t = shape.table
        total = sum(widths)
        for j, wd in enumerate(widths):
            t.columns[j].width = Inches(w * wd / total)
        for i, row in enumerate(rows):
            t.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.fill.solid()
                cell.fill.fore_color.rgb = header if i == 0 else (rgb("f4f6fa") if i % 2 == 0 else WHITE)
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                r = p.add_run()
                r.text = str(val)
                r.font.size = Pt(size)
                r.font.name = BODY
                r.font.bold = i == 0 or j == 0
                r.font.color.rgb = WHITE if i == 0 else (
                    COL["orange"] if val == "pending" else INK)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        return t

    @staticmethod
    def notes(s, text):
        s.notes_slide.notes_text_frame.text = text


# ======================================================================= the deck
def build_deck(team, figs, c, path):
    f = team.facts
    d = Deck()
    cross = c["cross"]
    w1 = f["m1_w1"]

    # 1 Title ---------------------------------------------------------------
    s = d.slide(dark=True)
    d.text(s, 0.8, 1.2, 11.5, 0.5, "HPC COURSE PROJECT", size=14, color=rgb("f4a27a"), bold=True)
    d.text(s, 0.8, 1.75, 11.5, 1.6, PROJECT, size=42, color=WHITE, bold=True, font=HEAD)
    d.text(s, 0.8, 3.35, 11.0, 0.9, "Finding and removing the data-loading bottleneck when training ResNet-18 "
           "on CIFAR-10, on three very different machines", size=18, color=rgb("c9d3e6"))
    d.text(s, 0.8, 4.35, 11.0, 0.5, TEAM, size=16, color=WHITE)
    for i, (big, lab) in enumerate([
        ("3", "machines: Apple M1, Intel Arc 140T,\nNVIDIA A100"),
        (f"{f['m1_base_wait']:.0f}% → {f['a100_base_wait']:.0f}%", "baseline time spent waiting\nfor data (M1 → A100)"),
        (x(f["a100_final_x"], 1), "best end-to-end speedup\n(A100, all levers combined)"),
    ]):
        d.stat(s, 0.8 + i * 4.0, 5.35, 3.8, big, lab, color=rgb("f4a27a"), big_size=32, label_color=rgb("c9d3e6"))
    d.notes(s, "Project overview. We trained the same model on the same data on three machines and asked one "
               "question: how much of the training time is spent waiting for data, and which pipeline "
               "techniques remove that wait?")

    # 2 Problem and objectives ----------------------------------------------
    s = d.slide()
    d.title(s, "The GPU can only train as fast as the CPU can feed it")
    d.text(s, 0.6, 1.45, 5.6, 2.2, [
        "Every training step needs a batch of images that the CPU has read, decoded, resized and normalised. "
        "If that work is not overlapped with the GPU, the GPU sits idle.",
        "",
        [("Step-time model (lecture)", {"bold": True, "color": NAVY, "size": 15})],
    ], size=15, color=INK2)
    d.rect(s, 0.6, 3.3, 5.6, 1.25, TINTS["orange"])
    d.text(s, 0.8, 3.38, 5.3, 1.1, [
        [("T", {"bold": True, "size": 19, "font": HEAD}), ("step", {"size": 12}),
         (" = ", {"size": 18}), ("exposed data wait", {"bold": True, "color": COL["orange"], "size": 18}),
         (" + ", {"size": 18}), ("compute", {"bold": True, "color": COL["blue"], "size": 18})],
        [("        + worker start-up + other overhead", {"size": 15, "color": INK2})],
    ], anchor=MSO_ANCHOR.MIDDLE, size=20)
    d.text(s, 0.6, 4.75, 5.6, 1.9,
           "Only the orange term is the data pipeline's to remove. Its share f sets the Amdahl ceiling "
           "S = 1 / (1 - f): the most any loading optimisation can ever give.", size=14, color=INK2)
    objectives = [
        ("Baseline and diagnose", "Time every phase at 0 workers; find the bottleneck.", "blue"),
        ("Apply three techniques", "Parallel loading, prefetching, caching: alone and combined.", "orange"),
        ("Measure everything", "Throughput, batch wait, epoch time, CPU, memory, GPU activity.", "aqua"),
        ("Explain across hardware", "Same workload on M1, Intel XPU and A100: why results differ.", "purple"),
    ]
    for i, (h, b, col) in enumerate(objectives):
        d.card(s, 6.75, 1.45 + i * 1.33, 5.98, 1.18, h, b, color=col, label=str(i + 1), body_size=13)
    d.notes(s, "Objectives from the project brief. The step-time equation from the lectures frames the whole "
               "project: we measure each term, and only the exposed data wait can be attacked by the pipeline.")

    # 3 Lecture concepts ------------------------------------------------------
    s = d.slide()
    d.title(s, "Six lecture concepts shaped how we measured and what we changed")
    concepts = [
        ("The optimisation loop", "Measure, classify, change, re-measure: one knob at a time, same workload, "
         "seed 42, compare against a limit.", "blue"),
        ("Step-time decomposition", "Timers around start-up, waiting for next(batch), compute (with device "
         "sync) and other overhead.", "orange"),
        ("Amdahl's law", "Ceiling S = 1/(1-f) from the baseline data-wait share f, before trying any "
         "technique.", "aqua"),
        ("Amdahl with overhead", "Each worker process costs start-up and teardown, so there is an "
         "optimal number of workers.", "yellow"),
        ("Memory hierarchy and caching", "Keep decoded pixels in RAM (memory-mapped) instead of re-reading "
         "and decoding files.", "purple"),
        ("Asynchronous execution", "GPU work is queued; time is charged to the next synchronising call. "
         "Profile with care.", "gray"),
    ]
    for i, (h, b, col) in enumerate(concepts):
        cx, cy = 0.6 + (i % 3) * 4.1, 1.6 + (i // 3) * 2.65
        d.card(s, cx, cy, 3.9, 2.4, h, b, color=col, label=str(i + 1), body_size=14)
    d.notes(s, "Concepts from the HPC lectures, redrawn in our own figures: the optimisation loop, the "
               "step-time equation, Amdahl's law with and without overhead, the memory hierarchy, and "
               "asynchronous execution.")

    # 4 Method loop -----------------------------------------------------------
    s = d.slide()
    d.title(s, "We followed the lecture loop: measure, classify, change, re-measure")
    d.picture(s, figs["method_loop"], 0.5, 1.45, 5.9, 5.4)
    steps = [
        ("Instrument", "benchmark_experiment.py times every phase, syncs the GPU, samples CPU and RAM "
         "(psutil) and GPU activity (powermetrics on M1)."),
        ("Baseline", "0 workers, no cache: data wait, compute ms/image, Amdahl ceiling per machine."),
        ("Profile", "PyTorch profiler and per-stage preprocessing timer find where data time goes."),
        ("Change one knob", "workers 0-8, prefetch 2/4, persistent on/off, decoded cache, combined."),
        ("Re-measure and compare", "Same matrix on all machines; consolidate and explain differences."),
    ]
    for i, (h, b) in enumerate(steps):
        y = 1.5 + i * 1.07
        d.badge(s, 6.75, y, str(i + 1), NAVY, d=0.44)
        d.text(s, 7.4, y - 0.02, 5.4, 0.35, h, size=15, bold=True)
        d.text(s, 7.4, y + 0.33, 5.4, 0.7, b, size=13, color=INK2)
    d.notes(s, "Our process mapped onto the lecture loop.")

    # 5 Pipeline flow -------------------------------------------------------
    s = d.slide()
    d.title(s, "Where each technique acts in the training input pipeline")
    d.picture(s, figs["pipeline"], 0.45, 1.55, 12.45, 4.4)
    d.text(s, 0.6, 6.15, 12.1, 0.7,
           "Every image is 32×32 on disk but 224×224 when it reaches the model: the resize inflates 3 KB of "
           "pixels into a 602 KB float tensor. Orange stages are CPU work that the GPU waits for unless it is "
           "overlapped.", size=14, color=INK2)
    d.notes(s, "The data path from file to GPU. Caching removes open and decode; parallel loading runs the "
               "orange stages in worker processes; prefetching queues finished batches; persistent workers "
               "avoid restarting the processes every epoch.")

    # 6 Experiment design ---------------------------------------------------
    s = d.slide()
    d.title(s, "One fixed workload, ten configurations, every phase timed")
    workload = [
        ["Setting", "Value"],
        ["Model", "ResNet-18, 10 classes, SGD lr 0.001"],
        ["Data", "CIFAR-10 train: 50,000 JPGs, resized to 224×224"],
        ["Batch / epochs", "32 / 2 full epochs (100,000 images) on M1"],
        ["Seed", "42 (identical loss in every M1 run)"],
        ["Timing", "perf_counter + device sync per step"],
        ["Resources", "psutil CPU and RAM every second"],
        ["Repeats", "1 per configuration on M1; 3 on Intel/A100"],
    ]
    d.table(s, 0.6, 1.5, 5.2, workload, [1.3, 3.2], size=12, row_h=0.6)
    hdr = [["Technique", "Workers", "Prefetch", "Persistent", "Cache", "img/s", "Speedup"]]
    d.table(s, 6.15, 1.5, 6.6, hdr + c["matrix"], [2.2, 0.9, 0.9, 1.05, 0.8, 0.9, 1.0], size=11, row_h=0.42)
    d.text(s, 6.15, 6.25, 6.6, 0.5, f"Apple M1 results so far: {c['m1_done']} of 10 configurations done "
           "(table refreshes on rebuild).", size=12, color=MUTED, italic=True)
    d.notes(s, "The matrix covers each technique alone and in combination. Startup and cache build time are "
               "reported separately.")

    # 7 Machines -------------------------------------------------------------
    s = d.slide()
    d.title(s, "Three very different machines ran the same benchmark")
    m = team.machines
    colors = ["blue", "aqua", "purple"]
    base_tp = {"Apple M1": f["m1_base_tp"], "Intel Arc 140T": f["intel_base_tp"], "NVIDIA A100": f["a100_base_tp"]}
    for i, r in m.iterrows():
        cx = 0.6 + i * 4.1
        d.rect(s, cx, 1.55, 3.9, 5.2, TINTS[colors[i]])
        d.badge(s, cx + 0.25, 1.8, r.participant[0], COL[colors[i]], d=0.55, size=18)
        d.text(s, cx + 0.95, 1.78, 2.8, 0.6, r.short, size=20, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
        d.text(s, cx + 0.25, 2.55, 3.45, 0.35, f"Run by {r.participant}", size=13, color=INK2)
        rows = [("Accelerator", r.accelerator), ("CPU", r.cpu), ("RAM", f"{r.ram_gb} GB"),
                ("Software", f"{r.os}; {r.software}"), ("Runs", r.runs_note)]
        d.text(s, cx + 0.25, 3.0, 3.45, 2.6,
               [[(k + ": ", {"bold": True, "color": INK}), (v, {"color": INK2})] for k, v in rows], size=12)
        d.stat(s, cx + 0.25, 5.55, 3.45, f"{base_tp[r.short]:.0f} img/s", "baseline throughput, 0 workers",
               color=COL[colors[i]], big_size=26)
    d.notes(s, "Hardware differs by an order of magnitude in GPU speed, while CPU preprocessing per image is "
               "similar everywhere (about 1.4-1.7 ms). That ratio explains most of what follows.")

    # 8 Baseline classification ---------------------------------------------
    s = d.slide()
    d.title(s, f"Baseline: the same CPU work is {f['m1_base_wait']:.0f}% of an M1 step, "
               f"{f['a100_base_wait']:.0f}% on an A100")
    d.picture(s, figs["baseline"], 0.5, 1.5, 7.3, 4.6)
    d.text(s, 8.2, 1.55, 4.6, 5.0, [
        [("Classify (lecture)", {"bold": True, "color": NAVY, "size": 17})],
        f"• Apple M1 and Intel Arc: compute-bound. Data wait {f['m1_base_wait']:.0f}% and "
        f"{f['intel_base_wait']:.0f}%, so the Amdahl ceiling is only {x(f['m1_ceiling'])} and "
        f"{x(f['intel_ceiling'])}.",
        f"• NVIDIA A100: data-bound. The GPU needs {f['a100_compute_ms']:.2f} ms per image but the CPU needs "
        f"{f['a100_data_ms']:.2f} ms, so it waits {f['a100_base_wait']:.0f}% of the time: ceiling "
        f"{x(f['a100_ceiling'])}.",
        "• Prediction: we expect small gains on M1 and Intel, large gains on the A100.",
    ], size=15, color=INK2)
    d.notes(s, "Baseline at 0 workers, where data preparation and compute run in series.")

    # 9 M1 workers -----------------------------------------------------------
    s = d.slide()
    d.title(s, "Apple M1: one worker reaches the Amdahl ceiling; more workers only add overhead")
    d.picture(s, figs["m1_workers"], 0.5, 1.4, 12.3, 4.65)
    over = f.get("m1_overhead_per_worker_s")
    d.text(s, 0.6, 6.15, 12.1, 0.75,
           f"1 worker: {x(c['m1_w1_x'], 3)} of a possible {x(f['m1_ceiling'], 3)}. Each extra worker adds about "
           f"{over:.0f} s per 2 epochs of start-up and epoch-end teardown (spawned processes on macOS), so "
           f"8 workers fall back to {x(c['m1_w8_x'], 3)}: Amdahl with overhead has an optimum, here p = 1.",
           size=14, color=INK2)
    d.notes(s, "Parallel loading on the M1. The overhead panel shows why the curve falls after one worker.")

    # 10 M1 techniques -------------------------------------------------------
    s = d.slide()
    d.title(s, "Apple M1: every technique compared on one scale")
    d.picture(s, figs["m1_techniques"], 0.4, 1.5, 8.4, 5.3)
    pf4 = c["pf4_gain"]
    d.text(s, 9.1, 1.6, 3.65, 5.2, [
        f"• Persistent workers: {signed(f.get('m1_pers_gain'))} at 4 workers (removes the per-epoch restart).",
        f"• Deeper prefetch (4 vs 2): {signed(pf4)}" + ("." if pf4 is None else
                                                          " - the queue is never empty, so depth does not matter."),
        f"• Decoded cache alone: {signed(f.get('m1_cache_gain'))}; data wait "
        f"-{f.get('m1_cache_wait_cut', 0):.0f}%.",
        f"• Cache + persistent workers: {signed(c['cache4p_gain'])} vs persistent alone.",
        "• Nothing can pass the ceiling: the M1 GPU itself is the limit.",
    ], size=14, color=INK2)
    d.notes(s, "Bars ordered by throughput. Colours mark the technique family.")

    # 11 Caching ---------------------------------------------------------------
    s = d.slide()
    if f.get("stage_uncached_ms") is not None:
        d.title(s, "Caching skips decode, but resize and normalise dominate the CPU cost")
        d.picture(s, figs["memory"], 0.5, 1.4, 7.4, 3.1)
        d.picture(s, figs["stages"], 0.5, 4.6, 12.3, 2.3)
    else:
        d.title(s, f"Caching decoded images cut data wait by {f.get('m1_cache_wait_cut', 0):.0f}%, "
                   f"but the gain is capped at {f.get('m1_cache_gain', 0):.1f}%")
        d.picture(s, figs["memory"], 0.5, 1.5, 8.1, 3.4)
    stats = [
        ("147 MB", "decoded uint8 cache vs 30 GB at 224×224"),
        (f"{f.get('m1_cache_build') or 0:.0f} s", "one-off build time, excluded from timing"),
        (f"{f.get('m1_base_data_ms', 0):.2f} → {f.get('m1_cache_data_ms', 0):.2f} ms",
         "data cost per image at 0 workers"),
    ]
    sx = 8.3 if f.get("stage_uncached_ms") is not None else 9.0
    for i, (big, lab) in enumerate(stats):
        d.stat(s, sx, 1.5 + i * 1.2, 3.9, big, lab, color=COL["aqua"], big_size=24)
    if f.get("stage_uncached_ms") is None:
        d.text(s, 0.6, 5.2, 12.1, 1.5, [
            "• The cache removes file open and JPEG decode only; resize to 224, ToTensor and Normalize still "
            "run for every image, every epoch.",
            "• Run src/profile_preprocessing.py to split the per-image cost by stage (chart appears here on rebuild).",
        ], size=14, color=INK2)
    d.notes(s, "Caching decoded samples, a lecture case study, applied below the resize because the resized "
               "tensors would not fit in 8 GB.")

    # 12 Profiler trap -------------------------------------------------------
    s = d.slide()
    d.title(s, "Profilers blame the copy: asynchronous GPUs hide where the time goes")
    d.picture(s, figs["async"], 0.5, 1.45, 12.3, 4.3)
    d.text(s, 0.6, 5.95, 12.1, 0.9,
           "Same effect on Intel XPU: the profiler shows 3.12 s of CPU time on the transfer but 75 ms on the "
           "device. Lesson (lecture: utilisation trap): measure phases with explicit synchronisation, not "
           "only with operator profiles.", size=14, color=INK2)
    d.notes(s, "Why the PyTorch profiler alone would have sent us to optimise the wrong thing.")

    # 13 Intel ------------------------------------------------------------------
    s = d.slide()
    d.title(s, "Intel Arc 140T: workers beat Amdahl's ceiling because GPU compute also sped up")
    d.picture(s, figs["intel"], 0.5, 1.4, 12.3, 4.45)
    d.text(s, 0.6, 6.0, 12.1, 0.9,
           f"Ceiling {x(f['intel_ceiling'])} but measured {x(f['intel_best'].speedup)} at "
           f"{int(f['intel_best'].workers)} workers. Compute fell from {f['intel_compute_ms']:.2f} to "
           f"{f['intel_w1_compute_ms']:.2f} ms/image once preprocessing left the main process. Likely cause: "
           "CPU and iGPU share one power and memory budget, and the main thread also submits GPU work.",
           size=14, color=INK2)
    d.notes(s, "Hypothesis, not proven: shared SoC resources and CPU-side kernel submission. Ashish's runs are "
               "1 epoch with 3 repeats.")

    # 14 A100 -----------------------------------------------------------------
    s = d.slide()
    d.title(s, f"NVIDIA A100: the bottleneck moves back and forth, up to {x(f['a100_final_x'], 1)} faster")
    d.picture(s, figs["a100"], 0.5, 1.4, 12.3, 4.85)
    d.text(s, 0.6, 6.3, 12.1, 0.6,
           "Each fix exposes the next limit: workers fix the loader, batch 128 and bf16 + channels_last speed "
           "the GPU, which needs more workers again. 12 workers on 12 vCPUs gives nothing more.",
           size=14, color=INK2)
    d.notes(s, "Rajesh's progression on Colab A100. Ticks show the GPU-only ceiling (1000 / compute ms per image).")

    # 15 Consolidated -------------------------------------------------------
    s = d.slide()
    d.title(s, "Consolidated: the GPU-to-CPU speed ratio predicts the benefit")
    d.picture(s, figs["ceiling"], 0.5, 1.45, 6.6, 4.0)
    d.picture(s, figs["prediction"], 7.4, 1.45, 5.4, 4.4)
    d.text(s, 0.6, 5.7, 6.5, 1.2,
           "Predicted data wait = prep / (prep + compute), from the per-image costs alone, matches the measured "
           "wait on all three machines within 0.2 points.", size=14, color=INK2)
    d.notes(s, "Two views of the same conclusion. Left: what the ceiling allowed and what we achieved. Right: "
               "the simple serial model predicts how data-bound each machine is.")

    # 16 Technique table --------------------------------------------------------
    s = d.slide()
    d.title(s, "What each technique bought on each machine")
    d.table(s, 0.6, 1.5, 12.1, c["tech_table"], [3.2, 3.0, 3.0, 3.0], size=13, row_h=0.6)
    d.text(s, 0.6, 6.45, 12.1, 0.45, "Speedups are against each machine's own 0-worker baseline; compare "
           "within a machine, not across. Differences under about 3% are within run-to-run noise.",
           size=12, color=MUTED, italic=True)
    d.notes(s, "Summary table across the team.")

    # 17 Rule of thumb -------------------------------------------------------
    s = d.slide()
    d.title(s, "Rule of thumb: workers needed = GPU demand ÷ supply per worker")
    for i, (name, col) in enumerate((("Apple M1", "blue"), ("Intel Arc 140T", "aqua"), ("NVIDIA A100", "purple"))):
        r = cross.loc[name]
        cx = 0.6 + i * 4.1
        d.rect(s, cx, 1.55, 3.9, 3.9, TINTS[col])
        d.text(s, cx + 0.3, 1.75, 3.3, 0.45, name, size=18, bold=True, font=HEAD)
        d.text(s, cx + 0.3, 2.3, 3.3, 1.3, [
            [("GPU demand  ", {"color": INK2}), (f"{r.gpu_demand:,.0f} img/s", {"bold": True})],
            [("One worker supplies  ", {"color": INK2}), (f"~{r.worker_supply:,.0f} img/s", {"bold": True})],
        ], size=14)
        d.stat(s, cx + 0.3, 3.55, 3.3, f"{int(r.workers_needed)}", f"predicted workers; best measured: "
               f"{int(r.best_parallel_workers)}", color=COL[col], big_size=40)
    d.text(s, 0.6, 5.75, 12.1, 1.1, [
        "• Demand = 1000 / compute ms per image; supply = 1000 / prep ms per image (measured inline; a worker "
        "process is somewhat slower, e.g. ~470 img/s on the A100).",
        "• Keep workers ≤ CPU cores minus 2: the training process and the OS need cores too.",
    ], size=14, color=INK2)
    d.notes(s, "A practical sizing rule that follows from the measurements.")

    # 18 Trade-offs -------------------------------------------------------------
    s = d.slide()
    d.title(s, "Every technique trades CPU, memory or start-up time for throughput")
    trade = [
        ("Parallel loading", "Costs one process per worker: CPU cores, ~100-300 MB RAM each, and start-up "
         "(slow on macOS/Windows spawn). Helps only up to demand ÷ supply.", "orange"),
        ("Prefetching", "Holds prefetch × workers batches in RAM. Beyond 2 it gave no gain anywhere, "
         "because the queue was already full.", "yellow"),
        ("Persistent workers", f"Keeps processes and memory alive between epochs. {signed(f.get('m1_pers_gain'))} "
         f"on M1 (spawn is slow), {signed(f['a100_pers_gain'])} on Linux A100.", "purple"),
        ("Decoded cache", "147 MB on disk and in page cache, one-off build, must be rebuilt if data change. "
         "Removes decode only, not resize.", "aqua"),
        ("Batch size / precision", "Larger batch and bf16 cut GPU time per image on A100 but need more loader "
         "supply, and can change convergence.", "blue"),
        ("Measurement cost", "Single runs on M1 (time budget): treat <3% differences as ties until "
         "repeats are done.", "gray"),
    ]
    for i, (h, b, col) in enumerate(trade):
        cx, cy = 0.6 + (i % 3) * 4.1, 1.55 + (i // 3) * 2.6
        d.card(s, cx, cy, 3.9, 2.4, h, b, color=col, label=str(i + 1), body_size=13)
    d.notes(s, "Trade-offs observed or measured.")

    # 19 Limitations --------------------------------------------------------
    s = d.slide()
    d.title(s, "Limitations: what our numbers cannot yet tell us")
    lim = [
        "• Different epochs, repeats and script versions per machine: compare speedups within a machine.",
        "• M1 configurations ran once (about 20 min each); repeats would give error bars.",
        "• Worker-process CPU is not included in the CPU % we report (only the training process and system).",
        "• Caching was tested only on the M1; the A100 is where it should matter most.",
        "• The Intel above-ceiling result is explained by a hypothesis (shared power/memory, CPU submission), "
        "not a measurement.",
        "• CIFAR-10 images are tiny (3 KB); with full-size JPEGs decode would weigh much more.",
    ]
    d.text(s, 0.6, 1.55, 7.6, 5.2, lim, size=15, color=INK2)
    d.rect(s, 8.6, 1.55, 4.1, 2.9, TINTS["orange"])
    d.text(s, 8.9, 1.8, 3.6, 2.5, [
        [("Validity checks we did", {"bold": True, "color": NAVY, "size": 16})],
        "• Same seed: identical loss in every M1 run.",
        "• GPU synchronised before each timer stop.",
        "• Cache build time excluded and reported.",
        "• Prediction model matches measured wait on all machines.",
    ], size=14, color=INK2)
    d.notes(s, "Threats to validity.")

    # 20 Conclusions ---------------------------------------------------------
    s = d.slide(dark=True)
    d.text(s, 0.8, 0.6, 11.5, 0.9, "Conclusions and next steps", size=34, bold=True, color=WHITE, font=HEAD)
    d.text(s, 0.8, 1.7, 6.3, 5.0, [
        [("What we learned", {"bold": True, "color": rgb("f4a27a"), "size": 17})],
        "• Measure first: the data-wait share f predicts the best possible gain, 1/(1-f).",
        f"• Slow GPUs (M1, Arc) gain {x(f['m1_ceiling'])}-{x(f['intel_best'].speedup)}; a fast GPU (A100) "
        f"gains {x(f['a100_best'].speedup)} from workers and {x(f['a100_final_x'], 1)} overall.",
        "• Parallel loading is the technique that matters; prefetch depth, persistence and caching are "
        "second-order once the queue is full.",
        "• More workers is not better: size them as GPU demand ÷ worker supply.",
    ], size=15, color=rgb("e2e8f2"))
    d.text(s, 7.5, 1.7, 5.2, 5.0, [
        [("Next steps", {"bold": True, "color": rgb("f4a27a"), "size": 17})],
        "• Repeat M1 runs 3× for error bars.",
        "• Run the matrix on Colab (T4 / A100) with the shared notebook and consolidate.",
        "• Test caching where the loader limits (A100).",
        "• Move resize to the GPU or use DALI to cut CPU cost per image.",
    ], size=15, color=rgb("e2e8f2"))
    d.notes(s, "Close with the main message and the plan.")

    d.prs.core_properties.title = PROJECT
    d.prs.core_properties.subject = "HPC course project presentation"
    d.prs.save(path)
    return d.n


# ======================================================================= DOCX report
def shade(cell, hex_):
    tc_pr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(dqn("w:val"), "clear")
    sh.set(dqn("w:color"), "auto")
    sh.set(dqn("w:fill"), hex_)
    tc_pr.append(sh)


def build_report(team, figs, c, path):
    f = team.facts
    cross = c["cross"]
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = DIn(1)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = BODY, DPt(11)
    st.paragraph_format.space_after = DPt(6)
    st.paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 16), (2, 13)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.name, h.font.size, h.font.color.rgb = HEAD, DPt(size), DRGB(0x14, 0x21, 0x3D)
    cap_n = {"fig": 0, "tab": 0}

    def para(text, bold_lead=None, style=None):
        p = doc.add_paragraph(style=style)
        if bold_lead:
            p.add_run(bold_lead).bold = True
        p.add_run(text)
        return p

    def bullets(items):
        for it in items:
            doc.add_paragraph(it, style="List Bullet")

    def figure(key, caption, width=6.5):
        if key not in figs:
            return
        doc.add_picture(str(figs[key]), width=DIn(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_n["fig"] += 1
        p = doc.add_paragraph()
        r = p.add_run(f"Figure {cap_n['fig']}. {caption}")
        r.italic, r.font.size, r.font.color.rgb = True, DPt(9.5), DRGB(0x55, 0x55, 0x55)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def table(rows, caption, widths=None):
        cap_n["tab"] += 1
        p = doc.add_paragraph()
        r = p.add_run(f"Table {cap_n['tab']}. {caption}")
        r.italic, r.font.size, r.font.color.rgb = True, DPt(9.5), DRGB(0x55, 0x55, 0x55)
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                run = cell.paragraphs[0].add_run(str(val))
                run.font.size = DPt(9.5)
                run.bold = i == 0
                if i == 0:
                    run.font.color.rgb = DRGB(0xFF, 0xFF, 0xFF)
                    shade(cell, "14213D")
                elif i % 2 == 0:
                    shade(cell, "F4F6FA")
                if widths:
                    cell.width = DIn(widths[j])
        doc.add_paragraph()

    # Title page
    p = doc.add_paragraph()
    p.paragraph_format.space_before = DPt(120)
    r = p.add_run(PROJECT)
    r.font.name, r.font.size, r.bold, r.font.color.rgb = HEAD, DPt(26), True, DRGB(0x14, 0x21, 0x3D)
    p = doc.add_paragraph()
    r = p.add_run("Finding and removing the data-loading bottleneck when training ResNet-18 on CIFAR-10 "
                  "on three machines")
    r.font.size, r.font.color.rgb = DPt(14), DRGB(0x4D, 0x4D, 0x4D)
    doc.add_paragraph()
    para(TEAM.replace("  ·  ", ", "), bold_lead="Team: ")
    para("HPC course project report", bold_lead="Course: ")
    para(f"{dt.date.today():%d %B %Y} (generated from the latest results)", bold_lead="Date: ")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # Summary
    doc.add_heading("Executive summary", 1)
    para(f"We measured how much of ResNet-18 training time is spent waiting for data, on an Apple M1 (MPS), an "
         f"Intel Core Ultra 7 with Arc 140T graphics (XPU), and an NVIDIA A100 (CUDA), and applied parallel "
         f"loading, prefetching, persistent workers and a decoded-image cache. With 0 workers the GPU waited for "
         f"data {f['m1_base_wait']:.1f}% of the time on the M1, {f['intel_base_wait']:.1f}% on the Intel machine "
         f"and {f['a100_base_wait']:.1f}% on the A100. CPU preprocessing costs about the same per image on all "
         f"three (1.4-1.7 ms); what differs is GPU speed. Amdahl's law therefore allowed only "
         f"{x(f['m1_ceiling'])} on the M1 but {x(f['a100_ceiling'])} on the A100.")
    bullets([
        f"Apple M1: one worker reached {x(c['m1_w1_x'], 3)}, essentially the {x(f['m1_ceiling'], 3)} ceiling; "
        f"each further worker added about {f.get('m1_overhead_per_worker_s', 0):.0f} s of start-up and teardown "
        f"per two epochs, so 8 workers gave only {x(c['m1_w8_x'], 3)}.",
        f"Persistent workers recovered {signed(f.get('m1_pers_gain'))} at 4 workers on the M1; the decoded cache "
        f"cut data wait by {f.get('m1_cache_wait_cut', 0):.0f}% but throughput only by "
        f"{signed(f.get('m1_cache_gain'))}, because resizing and normalising remain.",
        f"Intel Arc 140T: workers gave {x(f['intel_best'].speedup)}, above the {x(f['intel_ceiling'])} ceiling, "
        "because GPU compute per image also dropped once preprocessing left the main process.",
        f"NVIDIA A100: workers gave {x(f['a100_best'].speedup)}; combined with batch 128, bf16, channels_last "
        f"and 10 workers, throughput rose {x(f['a100_final_x'], 1)} to {f['a100_final']:,.0f} img/s.",
        "A simple serial model, data wait ≈ prep / (prep + compute), predicts each machine's data-wait share "
        "within 0.2 points, and the worker count needed ≈ GPU demand ÷ per-worker supply.",
    ])

    # 1 Introduction
    doc.add_heading("1. Introduction and objectives", 1)
    para("Deep-learning training alternates between preparing a batch on the CPU (read, decode, resize, "
         "convert, normalise, collate) and running forward and backward passes on the accelerator. If the two "
         "are not overlapped, the accelerator idles while it waits for data, and buying a faster GPU makes the "
         "share of waiting larger, not smaller. The project brief asked us to:")
    bullets(["build a baseline pipeline and diagnose its bottleneck;",
             "apply at least two of parallel data loading, prefetching and caching, individually and in "
             "combination;",
             "measure throughput, batch waiting time, epoch time, CPU and memory use, and GPU metrics;",
             "present the results with plots, discuss trade-offs and limitations, and keep the code reproducible."])

    # 2 Background
    doc.add_heading("2. Concepts from the lectures", 1)
    para("The method follows the performance-engineering loop taught in the course (Figure 1): measure every "
         "phase, classify the bottleneck, change one thing, and re-measure against a known limit.")
    figure("method_loop", "The measure-classify-change-re-measure loop (redrawn from the lectures) as used here.",
           width=4.6)
    bullets([
        "Step-time decomposition: T_step = exposed data wait + compute + start-up + other. Only the exposed "
        "data wait belongs to the input pipeline.",
        "Amdahl's law: if a fraction f of the time is removable, the speedup is at most S = 1 / (1 - f). We "
        "computed f from the baseline before applying any technique.",
        "Amdahl's law with overhead: parallelism that costs per-worker overhead has an optimum degree of "
        "parallelism; beyond it, adding workers slows the run.",
        "Classification of workloads as compute-, memory- or I/O-bound, and the utilisation trap: high device "
        "utilisation is not the same as useful throughput.",
        "Memory hierarchy and caching decoded samples: keeping data at a faster level removes repeated work.",
        "Processes versus threads and asynchronous execution: DataLoader workers are processes (spawned on "
        "macOS and Windows), and GPU work is queued asynchronously, which affects both cost and profiling.",
    ])

    # 3 Method
    doc.add_heading("3. Methodology", 1)
    doc.add_heading("3.1 Workload and pipeline", 2)
    para("All machines trained ResNet-18 (10 output classes, SGD, learning rate 0.001) on the 50,000 CIFAR-10 "
         "training images stored as JPG files and resized to 224×224 in the DataLoader, with seed 42. Figure 2 "
         "shows the pipeline and where each technique acts.")
    figure("pipeline", "The input pipeline and the stage each technique targets.")
    doc.add_heading("3.2 Measurement", 2)
    para("src/benchmark_experiment.py wraps each phase with perf_counter timers: iterator start-up, the wait "
         "for the next batch, model computation (with a device synchronisation before the timer stops, so "
         "asynchronous GPU work is charged correctly), and other overhead. A background sampler records system "
         "and process CPU and memory every second (psutil); on the M1, powermetrics logs GPU residency. Each "
         "result is one row of results/benchmark_final.csv. The decoded-image cache build time is reported "
         "separately and excluded from training time.")
    doc.add_heading("3.3 Experiment matrix", 2)
    para("Ten configurations isolate each technique and then combine them (Table 1). M1 runs train two full "
         "epochs at batch 32; the M1 column below shows the current results.")
    table([["Technique", "Workers", "Prefetch", "Persistent", "Cache", "img/s (M1)", "Speedup"]] + c["matrix"],
          "Run matrix and Apple M1 results (refreshed on each rebuild).")
    doc.add_heading("3.4 Machines", 2)
    rows = [["", *team.machines.short]]
    for k, lab in (("participant", "Run by"), ("accelerator", "Accelerator"), ("cpu", "CPU"),
                   ("ram_gb", "RAM (GB)"), ("os", "OS"), ("software", "Software"), ("runs_note", "Runs")):
        rows.append([lab, *map(str, team.machines[k])])
    table(rows, "Machines used by the team.", widths=[1.1, 1.8, 1.8, 1.8])

    # 4 Results
    doc.add_heading("4. Results", 1)
    doc.add_heading("4.1 Baseline classification", 2)
    para(f"With 0 workers, preprocessing and computation run in series. Figure 3 shows the share of each. The M1 "
         f"and Intel machines are compute-bound (data wait {f['m1_base_wait']:.1f}% and "
         f"{f['intel_base_wait']:.1f}%); the A100 is data-bound ({f['a100_base_wait']:.1f}%), because its GPU "
         f"needs only {f['a100_compute_ms']:.3f} ms per image while the CPU needs {f['a100_data_ms']:.2f} ms.")
    figure("baseline", "Share of baseline step time spent computing and waiting for data.", width=5.6)
    doc.add_heading("4.2 Apple M1: parallel loading", 2)
    para(f"Figure 4 shows throughput against the number of workers. One worker reaches "
         f"{tp(f['m1_w1'])} ({x(c['m1_w1_x'], 3)}), within 0.5% of the Amdahl ceiling of "
         f"{f['m1_base_tp'] * f['m1_ceiling']:.1f} img/s. More workers do not help, because the GPU is now the "
         f"limit, and they cost start-up time and an end-of-epoch teardown that grows by about "
         f"{f.get('m1_overhead_per_worker_s', 0):.0f} s per two epochs for each extra worker. This is Amdahl's "
         f"law with overhead: the optimum here is one worker.")
    figure("m1_workers", "Apple M1: throughput versus workers (left) and the per-worker overhead (right).")
    doc.add_heading("4.3 Apple M1: prefetching, persistent workers and caching", 2)
    para(f"Persistent workers keep the processes alive between epochs and gained {signed(f.get('m1_pers_gain'))} "
         f"at 4 workers. Deeper prefetching (factor 4 instead of 2) changed throughput by {signed(c['pf4_gain'])}. "
         f"The decoded-image cache alone gave {signed(f.get('m1_cache_gain'))}, and in combination with "
         f"persistent workers {signed(c['cache4p_gain'])} over persistent workers alone. Figures 5 and 6 compare "
         "all configurations and their time breakdown; Figure 7 shows CPU and memory use.")
    figure("m1_techniques", "Apple M1: throughput of every configuration, coloured by technique.")
    figure("m1_breakdown", "Apple M1: where the time goes in each configuration.")
    figure("m1_resources", "Apple M1: CPU utilisation and peak memory of the training process.")
    doc.add_heading("4.4 Caching decoded images", 2)
    para(f"The cache decodes every JPG once into a 147 MB uint8 array that workers memory-map, so one copy "
         f"lives in the OS page cache (Figure 8). It reduced the data cost from {f.get('m1_base_data_ms', 0):.2f} "
         f"to {f.get('m1_cache_data_ms', 0):.2f} ms per image at 0 workers and data wait by "
         f"{f.get('m1_cache_wait_cut', 0):.0f}%. The remaining cost is resize, ToTensor and Normalize, which the "
         "cache does not remove; caching after the resize would need about 30 GB, more than the M1's memory.")
    figure("memory", "Memory hierarchy and where the data lives with and without the cache.")
    if f.get("stage_uncached_ms") is not None:
        para(f"The stage profiler (Figure 9) confirms this: per image, the uncached path costs "
             f"{f['stage_uncached_ms']:.3f} ms and the cached path {f['stage_cached_ms']:.3f} ms; open and decode "
             f"are {f['stage_decode_share']:.0f}% of the uncached cost, resize, ToTensor and Normalize "
             f"{f['stage_after_decode_share']:.0f}%.")
        figure("stages", "Per-image preprocessing cost by stage, with and without the cache.")
    doc.add_heading("4.5 Profiling pitfall: asynchronous execution", 2)
    para("The PyTorch profiler attributed 5.63 s of 20 batches (about 80% of CPU time) to aten::copy_, the "
         "transfer of the next batch to the M1 GPU. An isolated, synchronised transfer of the same 18 MB batch "
         "takes 1.83 ms. The difference is GPU compute: kernels are queued asynchronously and the copy is the "
         "first operation that must wait for them (Figure 10). The Intel XPU profile shows the same pattern "
         "(3.12 s CPU versus 75 ms device time). This is why our timers synchronise the device.")
    figure("async", "Why asynchronous execution makes profilers blame the copy.")
    doc.add_heading("4.6 Intel Arc 140T (XPU)", 2)
    para(f"On Ashish's machine (1 epoch, mean of 3 runs), workers raised throughput from "
         f"{f['intel_base_tp']:.1f} to {f['intel_best'].throughput:.1f} img/s ({x(f['intel_best'].speedup)}), "
         f"above the {x(f['intel_ceiling'])} ceiling (Figure 11). The ceiling assumes compute time is fixed, but "
         f"compute per image fell from {f['intel_compute_ms']:.2f} to about {f['intel_w1_compute_ms']:.1f} ms. "
         "Our hypothesis is that the CPU and the integrated GPU share one power, thermal and memory budget, and "
         "that the main thread also submits GPU work; moving preprocessing out of it helps both. Batch 64 and "
         "128 were slower than 32 at 4 workers.")
    figure("intel", "Intel Arc 140T: throughput and GPU compute per image versus workers.")
    doc.add_heading("4.7 NVIDIA A100", 2)
    para(f"On Rajesh's Colab A100, 4 workers lifted throughput from {f['a100_base_tp']:.0f} to "
         f"{f['a100_best'].throughput:,.0f} img/s ({x(f['a100_best'].speedup)}) and cut data wait from "
         f"{f['a100_base_wait']:.0f}% to about 1%. From there the bottleneck moved back and forth (Figure 12): "
         "batch 128 made the GPU faster and exposed the loader; 6 workers fixed it; bf16 and channels_last cut "
         "GPU time by 37% and exposed the loader again; 10 workers fixed it; 12 workers on 12 vCPUs gave no more. "
         f"The best run reached {f['a100_final']:,.0f} img/s, {x(f['a100_final_x'], 1)} the start. Prefetch 4 "
         f"versus 2 changed throughput by {signed(f['a100_pf4_vs_pf2'])} and persistent workers by "
         f"{signed(f['a100_pers_gain'])}: both within noise.")
    figure("a100", "NVIDIA A100: bottleneck progression; ticks mark the GPU-only ceiling.")

    # 5 Consolidated
    doc.add_heading("5. Consolidated analysis", 1)
    para("Figure 13 compares each machine's best parallel-loading speedup with its Amdahl ceiling. Figure 14 "
         "tests a simple model: with 0 workers the two stages run in series, so the data-wait share should be "
         "prep / (prep + compute), using only the per-image costs. It matches the measured share on all three "
         "machines, which explains the very different benefits by one number: the ratio of CPU preparation "
         "time to GPU compute time.")
    figure("ceiling", "Best measured speedup from parallel loading versus the Amdahl ceiling.", width=5.6)
    figure("prediction", "Predicted versus measured baseline data-wait share.", width=4.4)
    rows = [["Machine", "Prep ms/img", "GPU ms/img", "Predicted wait", "Measured wait", "GPU demand img/s",
             "Workers needed", "Best measured"]]
    for name, r in cross.iterrows():
        rows.append([name, f"{r.data_ms:.2f}", f"{r.compute_ms:.3f}", f"{r.predicted_wait:.1f}%",
                     f"{r.measured_wait:.1f}%", f"{r.gpu_demand:,.0f}", str(int(r.workers_needed)),
                     f"{int(r.best_parallel_workers)} ({x(r.best_parallel_x)})"])
    table(rows, "Cross-machine model: predicted data wait and workers needed (GPU demand ÷ per-worker supply).")
    table(c["tech_table"], "Effect of each technique on each machine (against its own baseline).")

    # 6 Trade-offs
    doc.add_heading("6. Trade-offs", 1)
    bullets([
        "Parallel loading costs one process per worker (CPU cores, roughly 100-300 MB of memory each) and "
        "start-up time, which is high where processes are spawned (macOS, Windows). It helps only until supply "
        "meets GPU demand.",
        "Prefetching holds prefetch_factor × workers batches in memory; beyond 2 it gave no gain on any machine "
        "because the queue was already full.",
        f"Persistent workers keep processes and memory alive between epochs; worth {signed(f.get('m1_pers_gain'))} "
        f"on the M1 with spawn, {signed(f['a100_pers_gain'])} on Linux.",
        "The decoded cache uses 147 MB, needs a one-off build and must be rebuilt when the data change; it "
        "cannot hold resized tensors at this resolution.",
        "Larger batches and lower precision make the GPU faster but demand more loader supply and can affect "
        "convergence.",
    ])

    # 7 Limitations
    doc.add_heading("7. Limitations", 1)
    bullets([
        "Machines used different epochs, repeats and script versions; we compare speedups within a machine.",
        "Each M1 configuration ran once because of the time budget; repeats would give confidence intervals. "
        "Differences under about 3% should be treated as ties.",
        "Worker-process CPU time is not in the reported process CPU %.",
        "Caching was tested only on the M1; the A100, where the loader limits, would show its value better.",
        "The Intel above-ceiling result rests on a hypothesis that we did not measure directly.",
        "CIFAR-10 images are small; with full-size JPEGs decoding would cost more and caching would matter more.",
    ])

    # 8 Conclusions
    doc.add_heading("8. Conclusions and future work", 1)
    para("Measuring the data-wait share first told us, before any tuning, how much each machine could gain: "
         "little on the M1 and the Intel laptop, a lot on the A100. Parallel loading was the technique that "
         "mattered; prefetch depth, persistent workers and caching were second-order once the prefetch queue "
         "stayed full. The number of workers should match GPU demand to per-worker supply rather than be "
         "maximised. Next we will repeat the M1 runs three times, run the same matrix on Colab with the shared "
         "notebook, test caching on the A100, and move the resize onto the GPU to cut CPU cost per image.")

    # Appendix
    doc.add_heading("Appendix A. Reproducing the results", 1)
    for cmd in ("./run_benchmark_final.sh                     # M1 matrix -> results/benchmark_final.csv",
                ".venv/bin/python src/profile_preprocessing.py   # per-stage preprocessing cost",
                ".venv/bin/python src/analyze_results.py --machine \"Apple M1 8 GB (MPS)\" --peak-tflops 2.6",
                "colab/HPC_Pipeline_Benchmark.ipynb               # same matrix on Colab for teammates",
                ".venv/bin/python report/build_report.py         # rebuild this report and the slides"):
        p = doc.add_paragraph()
        r = p.add_run(cmd)
        r.font.name, r.font.size = "Courier New", DPt(9)
    para("Team data used for the Intel and A100 sections are in report/data/*.csv, transcribed from the team's "
         "result workbooks.")
    doc.core_properties.title = PROJECT
    doc.save(path)
    return cap_n


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark-csv", type=Path, default=ROOT / "results" / "benchmark_final.csv")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    team = team_data.load(args.benchmark_csv)
    figs = F.build_all(team, out / "figures")
    content = build_content(team)
    deck = out / "HPC_Data_Pipeline_Presentation.pptx"
    report = out / "HPC_Data_Pipeline_Report.docx"
    n = build_deck(team, figs, content, deck)
    caps = build_report(team, figs, content, report)
    print(f"M1 configurations with results: {content['m1_done']} of 10 "
          f"({team.facts['m1_runs']} runs in {args.benchmark_csv.name})")
    print(f"Preprocessing profile: {'included' if team.stages is not None else 'not run yet'}")
    print(f"Wrote {deck.relative_to(ROOT)} ({n} slides)")
    print(f"Wrote {report.relative_to(ROOT)} ({caps['fig']} figures, {caps['tab']} tables)")


if __name__ == "__main__":
    main()
