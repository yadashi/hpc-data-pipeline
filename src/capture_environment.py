#!/usr/bin/env python3
"""Record the hardware/software a benchmark ran on, for consolidating team results.

    python src/capture_environment.py --participant Shiv --machine "Apple M1 8 GB (MPS)"

Writes results/environment.json next to results/benchmark_final.csv.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil
import torch


def accelerator_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
            return f"{chip} GPU (MPS)"
        except (OSError, subprocess.CalledProcessError):
            return "Apple GPU (MPS)"
    return "none (CPU only)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participant", required=True, help="Your name, e.g. Shiv")
    parser.add_argument("--machine", default="", help='Short hardware label, e.g. "Colab T4 (CUDA)"')
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="Accelerator FP32 peak (TFLOP/s), if known")
    parser.add_argument("--output", default="results/environment.json")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    info = {
        "participant": args.participant,
        "machine": args.machine or accelerator_name(),
        "peak_tflops": args.peak_tflops,
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": device,
        "accelerator": accelerator_name(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(),
        "colab": "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
