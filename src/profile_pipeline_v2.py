"""profile_pipeline_v2.py -- profile one training-pipeline configuration and append ONE row to a CSV.

Every step's time is split into the terms an HPC engineer reasons with:

  worker startup + worker shutdown   fixed costs per epoch (processes started / stopped; ~6 s per worker on Windows)
  data wait                          the model waiting for the next batch          (the data-pipeline cost)
  transfer / prep                    copy to the device + batch transform          (the "move the bytes" cost)
  compute                            forward + backward + optimiser                (the model's cost)

Options map to the techniques of the problem statement:
  --workers N           multiprocessing (N DataLoader worker processes)
  --persistent          keep workers alive between epochs (no restart cost)
  --prefetch K          batches each worker prepares ahead (prefetching)
  --pin-memory          page-locked memory for faster copies (only matters with a CUDA GPU)
  --data folder|shards|cache|synthetic   storage format: small files / packed shards / decoded cache / no data
  --batch-transform     resize + normalise the whole batch in the main process instead of per image in workers
  --img-size 224|32     224 = current pipeline (upscaled); 32 = native CIFAR size
  --threads T           CPU threads for the model's maths (0 = PyTorch default)
  --amp / --channels-last   mixed precision (bf16 on CPU, fp16 on CUDA) / memory layout -- test them SEPARATELY

Examples (from the project root or from src):
  python src/profile_pipeline_v2.py --tag base_224_r1
  python src/profile_pipeline_v2.py --workers 2 --persistent --prefetch 4 --tag w2_pers_pf4
  python src/profile_pipeline_v2.py --data cache --batch-transform --img-size 32 --workers 1 --persistent --tag cache32
  python src/profile_pipeline_v2.py --data synthetic --amp --max-steps 3 --epochs 1 --tag amp_short
"""
import argparse, csv, os, platform, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from datasets_fast import (PROJECT_ROOT, FolderDataset, ShardDataset, CacheDataset, SyntheticBatches,
                           to_model_input)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["folder", "shards", "cache", "synthetic"], default="folder")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=50, help="timed steps per epoch (0 = full epoch)")
    p.add_argument("--warmup-steps", type=int, default=5, help="extra UNTIMED steps at the start of epoch 1")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--persistent", action="store_true")
    p.add_argument("--prefetch", type=int, default=2)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--batch-transform", action="store_true")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--cpu", action="store_true", help="force the CPU even if a GPU exists")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="results/profile_runs.csv")
    p.add_argument("--mp-context", default=None, help="(testing) e.g. spawn, to mimic Windows on Linux")
    return p.parse_args()


def pick_device(force_cpu):
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    if not force_cpu and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def append_row(path, row):
    """Append one row; if the row has new columns, rewrite the file with the union of columns."""
    path = Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerow(row)
        return path
    with open(path, newline="") as f:
        old = list(csv.DictReader(f)); f.seek(0); header = next(csv.reader(f), [])
    fields = header + [k for k in row if k not in header]
    if fields == header:
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=header).writerow({k: row.get(k, "") for k in header})
    else:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for r in old + [row]:
                w.writerow({k: r.get(k, "") for k in fields})
    return path


def main():
    a = parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = pick_device(a.cpu)
    cap = torch.backends.cpu.get_cpu_capability()
    amp_dtype = torch.float16 if device.type in ("cuda", "mps") else torch.bfloat16
    print(f"Device: {device} | CPU instructions: {cap} | maths threads: {torch.get_num_threads()} | torch {torch.__version__}")
    if a.amp and device.type == "cpu" and "AVX512" not in cap.upper():
        print("WARNING: --amp on a CPU without AVX-512/AMX: bfloat16 is EMULATED and usually many times slower.")
        print("         Keep the run short (e.g. --max-steps 3 --epochs 1). It is a hardware experiment, not a speed-up.")

    # ---------------------------------------------------------------- data
    synthetic = a.data == "synthetic"
    if synthetic:
        loader, n_dataset = SyntheticBatches(a.batch, a.img_size, device), 0
    else:
        ds = {"folder": FolderDataset, "shards": ShardDataset, "cache": CacheDataset}[a.data](
            img_size=a.img_size, batch_transform=a.batch_transform)
        n_dataset = len(ds)
        kw = dict(batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                  pin_memory=a.pin_memory and device.type == "cuda",
                  generator=torch.Generator().manual_seed(a.seed))
        if a.workers > 0:
            kw.update(persistent_workers=a.persistent, prefetch_factor=a.prefetch)
            if a.mp_context:
                kw["multiprocessing_context"] = a.mp_context
        loader = DataLoader(ds, **kw)
    print(f"Data: {a.data} ({n_dataset} images) | img {a.img_size}px | batch {a.batch} | workers {a.workers}"
          f"{' persistent' if a.persistent else ''} | prefetch {a.prefetch if a.workers else '-'}"
          f" | batch-transform {a.batch_transform} | amp {a.amp} | channels-last {a.channels_last}")

    # ---------------------------------------------------------------- model
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    fmt = torch.channels_last if a.channels_last else torch.contiguous_format
    model = model.to(device).to(memory_format=fmt)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda")
    model.train()

    # ---------------------------------------------------------------- profiling loop
    T = dict(startup=0.0, shutdown=0.0, data=0.0, transfer=0.0, compute=0.0)
    step_times, epoch_losses, images, ep_comp = [], [], 0, []
    iterator, epochs_done = None, 0
    print(f"\nProfiling {a.epochs} epochs x {'all' if a.max_steps == 0 else a.max_steps} timed steps "
          f"(+{a.warmup_steps} untimed warm-up steps). Ctrl+C stops early and still reports.")
    try:
        for epoch in range(a.epochs):
            # fixed costs: stopping last epoch's workers, starting this epoch's
            if iterator is not None and not synthetic and not a.persistent:
                t0 = time.perf_counter(); del iterator; T["shutdown"] += time.perf_counter() - t0
            t0 = time.perf_counter(); iterator = iter(loader); T["startup"] += time.perf_counter() - t0
            n_steps = a.max_steps + (a.warmup_steps if epoch == 0 else 0)
            ep_compute0, ep_data0, ep_img0 = T["compute"], T["data"], images
            loss_sum, timed = torch.zeros((), device=device), 0
            step = 0
            while a.max_steps == 0 or step < n_steps:
                timed_step = not (epoch == 0 and step < a.warmup_steps)
                t0 = time.perf_counter()
                try:
                    x, y = next(iterator)
                except StopIteration:
                    break
                t1 = time.perf_counter()
                x = x.to(device, non_blocking=a.pin_memory); y = y.to(device, non_blocking=a.pin_memory)
                if a.batch_transform and not synthetic:
                    x = to_model_input(x, a.img_size)
                x = x.contiguous(memory_format=fmt)
                sync(device); t2 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=a.amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                sync(device); t3 = time.perf_counter()
                if timed_step:
                    T["data"] += t1 - t0; T["transfer"] += t2 - t1; T["compute"] += t3 - t2
                    step_times.append(t3 - t0); images += len(y)
                    loss_sum += loss.detach().float(); timed += 1
                step += 1
                if step % 10 == 0:
                    tot = sum(T.values())
                    print(f"  epoch {epoch + 1} step {step}: {images} timed images, "
                          f"{images / tot if tot else 0:.1f} img/s so far, loss {loss.item():.3f}")
            epoch_losses.append(loss_sum.item() / max(timed, 1))
            ep_img = images - ep_img0
            if ep_img:
                ep_comp.append(1000 * (T["compute"] - ep_compute0) / ep_img)
                print(f"Epoch {epoch + 1}: compute {ep_comp[-1]:.2f} ms/img, data "
                      f"{1000 * (T['data'] - ep_data0) / ep_img:.2f} ms/img, mean loss {epoch_losses[-1]:.4f}")
            epochs_done += 1
    except KeyboardInterrupt:
        print("\nStopped early: the report covers the completed steps.")
    if iterator is not None and not synthetic:
        del iterator                                    # not timed: end of the experiment

    # ---------------------------------------------------------------- report
    total = sum(T.values())
    steady = T["data"] + T["transfer"] + T["compute"]
    st = np.array(step_times) if step_times else np.array([np.nan])
    row = dict(
        tag=a.tag, data=a.data, img_size=a.img_size, batch=a.batch, epochs=epochs_done, max_steps=a.max_steps,
        workers=a.workers, persistent=a.persistent, prefetch=a.prefetch if a.workers else "",
        pin_memory=a.pin_memory, batch_transform=a.batch_transform, threads=torch.get_num_threads(),
        amp=a.amp, channels_last=a.channels_last, device=device.type, cpu_capability=cap,
        images=images, total_s=round(total, 4),
        startup_s=round(T["startup"], 4), shutdown_s=round(T["shutdown"], 4), data_s=round(T["data"], 4),
        transfer_s=round(T["transfer"], 4), compute_s=round(T["compute"], 4),
        throughput_img_s=round(images / total, 3) if total else "",
        steady_img_s=round(images / steady, 3) if steady else "",
        fixed_pct=round(100 * (T["startup"] + T["shutdown"]) / total, 2) if total else "",
        data_pct=round(100 * T["data"] / total, 2) if total else "",
        transfer_pct=round(100 * T["transfer"] / total, 2) if total else "",
        compute_pct=round(100 * T["compute"] / total, 2) if total else "",
        data_ms_img=round(1000 * T["data"] / images, 3) if images else "",
        compute_ms_img=round(1000 * T["compute"] / images, 3) if images else "",
        step_p50_s=round(float(np.median(st)), 4), step_p95_s=round(float(np.percentile(st, 95)), 4),
        loss_mean=round(float(np.mean(epoch_losses)), 4) if epoch_losses else "",
        loss_first_epoch=round(epoch_losses[0], 4) if epoch_losses else "",
        loss_last_epoch=round(epoch_losses[-1], 4) if epoch_losses else "",
        compute_ms_img_by_epoch=" / ".join(f"{v:.1f}" for v in ep_comp),
        drift_pct=round(100 * (ep_comp[-1] / ep_comp[0] - 1), 1) if len(ep_comp) > 1 else "",
        python=platform.python_version(), torch=torch.__version__, os=platform.system(),
        time=time.strftime("%Y-%m-%d %H:%M"))

    print("\n===== PIPELINE PROFILING (v2) =====")
    for k in ["tag", "data", "img_size", "batch", "workers", "persistent", "prefetch", "batch_transform",
              "threads", "amp", "channels_last", "images"]:
        print(f"{k:16s}: {row[k]}")
    print("\n--- Time breakdown (sec, % of total) ---")
    for k, lab in [("startup", "Worker startup"), ("shutdown", "Worker shutdown"), ("data", "Data waiting"),
                   ("transfer", "Transfer / batch prep"), ("compute", "Model computation")]:
        print(f"{lab:22s}: {T[k]:10.4f}  ({100 * T[k] / total if total else 0:5.2f}%)")
    print(f"{'Total':22s}: {total:10.4f}")
    print("\n--- Performance ---")
    print(f"Throughput (all-inclusive)       : {row['throughput_img_s']} img/s")
    print(f"Throughput (steady state, no fixed costs): {row['steady_img_s']} img/s")
    print(f"Data / compute per image         : {row['data_ms_img']} ms / {row['compute_ms_img']} ms")
    print(f"Step time p50 / p95              : {row['step_p50_s']} s / {row['step_p95_s']} s")
    print(f"Compute ms/img by epoch          : {row['compute_ms_img_by_epoch']}  (drift last vs first: {row['drift_pct']}%)")
    print(f"Mean loss (all timed steps)      : {row['loss_mean']}  (first epoch {row['loss_first_epoch']},"
          f" last {row['loss_last_epoch']})")
    out = append_row(a.out, row)
    print(f"\nrow appended to {out}")


if __name__ == "__main__":
    main()
