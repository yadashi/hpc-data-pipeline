
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from real_dataset import RealImageDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync_device(device):
    """Synchronise accelerator operations for accurate timing."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def parse_args():
    parser = argparse.ArgumentParser(
        description="HPC Data Pipeline Profiling"
    )

    parser.add_argument("--max-steps", type=int, default=50,
                        help="Batches per epoch; 0 means full epoch")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def save_results(args, device, results):
    """Append experiment results to CSV."""

    os.makedirs("results", exist_ok=True)

    filepath = "results/pipeline_benchmark.csv"

    file_exists = os.path.isfile(filepath)

    with open(filepath, "a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "workers",
                "batch_size",
                "epochs",
                "max_steps",
                "device",
                "images_processed",
                "total_time_sec",
                "data_wait_sec",
                "compute_time_sec",
                "throughput_images_sec",
                "avg_loss"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(results)

    print(f"\nResults saved to: {filepath}")


def main():

    args = parse_args()

    if args.max_steps < 0:
        raise ValueError("--max-steps must be 0 or greater")

    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        raise ValueError("Epochs and batch must be positive; workers cannot be negative")

    set_seed(args.seed)

    # Select available device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("\n===== EXPERIMENT CONFIGURATION =====")
    print(f"Device: {device}")
    print(f"Workers: {args.workers}")
    print(f"Batch size: {args.batch}")
    print(f"Epochs: {args.epochs}")
    print(f"Max steps per epoch: {args.max_steps}")
    print(f"Random seed: {args.seed}")

    # Load dataset
    dataset = RealImageDataset(
        "data/processed/cifar10/train"
    )

    print(f"\nTotal dataset images: {len(dataset)}")

    # DataLoader
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(args.seed),
        persistent_workers=(args.workers > 0)
    )

    print(f"Total batches per epoch: {len(loader)}")

    # Model
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001
    )

    model.train()

    # Warm-up
    print("\nRunning warm-up...")

    warmup_iterator = iter(loader)

    try:
        images, labels = next(warmup_iterator)
    except StopIteration:
        raise RuntimeError("Dataset is empty")

    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()
    optimizer.step()

    sync_device(device)

    # Profiling variables
    iterator_startup = 0.0
    data_wait = 0.0
    compute_time = 0.0

    total_images = 0
    total_batches = 0
    total_loss = 0.0
    epochs_done = 0

    print("\nStarting profiling...")

    try:

        for epoch in range(args.epochs):

            print(f"\nEpoch {epoch + 1}/{args.epochs}")

            start = time.perf_counter()

            iterator = iter(loader)

            iterator_startup += time.perf_counter() - start

            step = 0

            while True:

                if args.max_steps > 0 and step >= args.max_steps:
                    break

                # Measure data waiting
                start = time.perf_counter()

                try:
                    images, labels = next(iterator)
                except StopIteration:
                    break

                data_wait += time.perf_counter() - start

                # Measure model computation
                start = time.perf_counter()

                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                sync_device(device)

                compute_time += time.perf_counter() - start

                batch_images = len(images)

                total_images += batch_images
                total_batches += 1
                total_loss += loss.item()

                step += 1

                # Progress report
                if step % 10 == 0:
                    elapsed = (
                        iterator_startup +
                        data_wait +
                        compute_time
                    )

                    throughput = (
                        total_images / elapsed
                        if elapsed > 0 else 0
                    )

                    print(
                        f"  Step {step}: "
                        f"{total_images} images | "
                        f"Throughput: {throughput:.2f} img/sec | "
                        f"Loss: {loss.item():.4f}"
                    )

            epochs_done += 1

            print(
                f"Epoch {epoch + 1} completed | "
                f"Total images: {total_images}"
            )

    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")

    finally:

        # Final synchronisation
        sync_device(device)

        total_time = (
            iterator_startup +
            data_wait +
            compute_time
        )

        throughput = (
            total_images / total_time
            if total_time > 0 else 0
        )

        average_loss = (
            total_loss / total_batches
            if total_batches > 0 else 0
        )

        print("\n===== PIPELINE PROFILING RESULTS =====")

        print(f"Device: {device}")
        print(f"Workers: {args.workers}")
        print(f"Batch size: {args.batch}")
        print(f"Dataset images per epoch: {len(dataset)}")
        print(f"Epochs completed: {epochs_done}")
        print(f"Images processed: {total_images}")
        print(f"Total batches: {total_batches}")

        print("\n--- Time breakdown ---")

        print(f"Iterator startup: {iterator_startup:.4f} sec")
        print(f"Data waiting: {data_wait:.4f} sec")
        print(f"Model computation: {compute_time:.4f} sec")
        print(f"Total measured time: {total_time:.4f} sec")

        print("\n--- Time distribution ---")

        if total_time > 0:

            print(
                f"Iterator startup: "
                f"{iterator_startup / total_time * 100:.2f}%"
            )

            print(
                f"Data waiting: "
                f"{data_wait / total_time * 100:.2f}%"
            )

            print(
                f"Model computation: "
                f"{compute_time / total_time * 100:.2f}%"
            )

        print("\n--- Performance metrics ---")

        print(f"Throughput: {throughput:.2f} images/sec")

        if total_images > 0:

            print(
                f"Data cost per image: "
                f"{data_wait / total_images * 1000:.3f} ms"
            )

            print(
                f"Compute cost per image: "
                f"{compute_time / total_images * 1000:.3f} ms"
            )

        print(f"Average training loss: {average_loss:.4f}")

        if total_images > 0:
            results = {
                "workers": args.workers,
                "batch_size": args.batch,
                "epochs": epochs_done,
                "max_steps": args.max_steps,
                "device": str(device),
                "images_processed": total_images,
                "total_time_sec": round(total_time, 4),
                "data_wait_sec": round(data_wait, 4),
                "compute_time_sec": round(compute_time, 4),
                "throughput_images_sec": round(throughput, 4),
                "avg_loss": round(average_loss, 4)
            }

            save_results(args, device, results)


if __name__ == "__main__":
    main()
