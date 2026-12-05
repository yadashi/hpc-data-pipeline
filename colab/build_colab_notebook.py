#!/usr/bin/env python3
"""Build colab/HPC_Pipeline_Benchmark.ipynb from the project's current source files.

The notebook is self-contained: it writes the exact same benchmark code the Mac
runs (embedded below via %%writefile), downloads CIFAR-10, converts it to the
same 50,000 JPGs, runs the same matrix with the same settings, and packages the
results as hpc_results_<name>.zip for consolidation.

Re-run this after changing anything in src/ or run_benchmark_final.sh:
    .venv/bin/python colab/build_colab_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "colab" / "HPC_Pipeline_Benchmark.ipynb"
EMBEDDED_FILES = [
    "src/real_dataset.py",
    "src/cached_dataset.py",
    "src/convert_full_cifar10.py",
    "src/benchmark_experiment.py",
    "src/capture_environment.py",
    "src/analyze_results.py",
    "run_benchmark_final.sh",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# HPC Data Pipeline Benchmark — Colab version

**Project:** Optimisation of Data Pipelines for AI/ML Workloads.
This notebook runs **exactly the same benchmark** as the team's Mac runs, so everyone's results can be consolidated:
ResNet-18 trained on CIFAR-10 (50,000 JPGs resized to 224×224), batch 32, 2 epochs, seed 42.

It measures parallel loading (0/1/2/4/8 workers), prefetching, persistent workers, and a decoded-image cache,
individually and combined, and records throughput, data-waiting time, compute time, CPU and RAM for every run.

### How to run
1. **Runtime → Change runtime type → T4 GPU** (any GPU works; CPU-only also works but is very slow).
2. Put your name in the first code cell.
3. **Runtime → Run all.** Total time is roughly 1–2 hours on a T4. Keep the tab open.
4. At the end a file **`hpc_results_<YourName>.zip`** downloads. Send it to the team.

If Colab disconnects, just **Run all** again: results are saved to Google Drive and finished runs are skipped.
"""),
    code("""
# ===== Your settings =====
PARTICIPANT = "YourName"      # <-- change this (no spaces), e.g. "Rajesh"
SAVE_TO_DRIVE = True          # keep results in Google Drive so a disconnect does not lose them
MACHINE = ""                  # optional label; left empty it becomes e.g. "Colab Tesla T4 (CUDA)"
PEAK_TFLOPS = None            # optional FP32 peak; left as None it is filled in for common GPUs

assert PARTICIPANT != "YourName" and " " not in PARTICIPANT, "Set PARTICIPANT to your name (no spaces)."
"""),
    md("## 1. Check the machine"),
    code("""
import os, platform, psutil, torch

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print("GPU:", gpu or "none — enable it via Runtime → Change runtime type")
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
print("CPU cores (logical):", psutil.cpu_count(), "| RAM:", round(psutil.virtual_memory().total / 1024**3, 1), "GB")

KNOWN_PEAKS = {"T4": 8.1, "L4": 30.3, "A100": 19.5, "V100": 15.7, "P100": 9.3, "K80": 4.1}
if PEAK_TFLOPS is None and gpu:
    PEAK_TFLOPS = next((v for k, v in KNOWN_PEAKS.items() if k in gpu), None)
if not MACHINE:
    MACHINE = f"Colab {gpu} (CUDA)" if gpu else "Colab CPU only"
print("Machine label:", MACHINE, "| FP32 peak (TFLOP/s):", PEAK_TFLOPS)
if gpu is None:
    print("WARNING: no GPU. The benchmark will run on CPU and take many hours.")
"""),
    md("## 2. Project folder (results kept in Google Drive)"),
    code("""
import os, pathlib, shutil
PROJECT = pathlib.Path("/content/hpc-data-pipeline")
(PROJECT / "src").mkdir(parents=True, exist_ok=True)

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    store = pathlib.Path(f"/content/drive/MyDrive/hpc_results_{PARTICIPANT}")
else:
    store = PROJECT / "results_local"
store.mkdir(parents=True, exist_ok=True)

results_link = PROJECT / "results"
if results_link.is_symlink() or not results_link.exists():
    if results_link.is_symlink():
        results_link.unlink()
    results_link.symlink_to(store)
print("Results are stored in:", store)
os.chdir(PROJECT)
"""),
    md("## 3. Write the benchmark code (identical to the Mac version)"),
]

for relative in EMBEDDED_FILES:
    text = (ROOT / relative).read_text()
    cells.append(code(f"%%writefile /content/hpc-data-pipeline/{relative}\n{text}"))

cells += [
    code("!chmod +x /content/hpc-data-pipeline/run_benchmark_final.sh && ls -l /content/hpc-data-pipeline /content/hpc-data-pipeline/src"),
    md("## 4. Download CIFAR-10 and convert it to the same 50,000 JPGs"),
    code("""
%cd /content/hpc-data-pipeline
import glob, torchvision
train_dir = "data/processed/cifar10/train"
if len(glob.glob(f"{train_dir}/*/*.jpg")) != 50000:
    torchvision.datasets.CIFAR10(root="data/raw/cifar10", train=True, download=True)
    !python src/convert_full_cifar10.py
print("JPG images:", len(glob.glob(f"{train_dir}/*/*.jpg")))
"""),
    md("## 5. Record the environment"),
    code("""
%cd /content/hpc-data-pipeline
peak = f"--peak-tflops {PEAK_TFLOPS}" if PEAK_TFLOPS else ""
!python src/capture_environment.py --participant "{PARTICIPANT}" --machine "{MACHINE}" {peak}
"""),
    md("""
## 6. Smoke test (2 batches, about a minute)
Checks the uncached and cached pipelines with workers before the long runs. Written to `/tmp`, not to the results.
"""),
    code("""
%cd /content/hpc-data-pipeline
!python src/benchmark_experiment.py --output /tmp/smoke.csv --epochs 1 --max-steps 2 --workers 0 | tail -4
!python src/benchmark_experiment.py --output /tmp/smoke.csv --epochs 1 --max-steps 2 --workers 2 --cache mmap --cache-dir /tmp/smoke_cache | tail -4
"""),
    md("""
## 7. Run the benchmark matrix (the long step)
Same 10 configurations as the Mac, in the same order. Each run trains 2 full epochs (100,000 images).
The script skips anything already in `benchmark_final.csv`, so after a disconnect just run all cells again.
"""),
    code("""
%cd /content/hpc-data-pipeline
!PYTHON=python3 ./run_benchmark_final.sh
"""),
    md("## 8. Charts and summary for this machine"),
    code("""
%cd /content/hpc-data-pipeline
peak = f"--peak-tflops {PEAK_TFLOPS}" if PEAK_TFLOPS else ""
!python src/analyze_results.py --machine "{MACHINE}" {peak}

import glob
from IPython.display import Image, Markdown, display
display(Markdown(open("results/final_report/summary.md").read()))
for name in sorted(glob.glob("results/final_report/*.png")):
    display(Image(name))
"""),
    md("## 9. Download your results and send the zip to the team"),
    code("""
%cd /content/hpc-data-pipeline
import pathlib, shutil
bundle = pathlib.Path(f"/content/hpc_results_{PARTICIPANT}")
if bundle.exists():
    shutil.rmtree(bundle)
bundle.mkdir()
for name in ["benchmark_final.csv", "environment.json"]:
    shutil.copy(f"results/{name}", bundle / name)
shutil.copytree("results/final_report", bundle / "final_report")
shutil.copytree("results/logs", bundle / "logs")
archive = shutil.make_archive(str(bundle), "zip", root_dir="/content", base_dir=bundle.name)
print("Created", archive)
from google.colab import files
files.download(archive)
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {OUTPUT} ({len(cells)} cells, embedded: {', '.join(EMBEDDED_FILES)})")
