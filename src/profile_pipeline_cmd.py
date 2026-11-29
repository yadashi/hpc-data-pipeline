import argparse
import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from real_dataset import RealImageDataset

def sync_device(device):
    """Wait until the device has finished its work, so the timing is honest."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()

def parse_args():
    p = argparse.ArgumentParser(description="Profile the CIFAR-10 training pipeline")
    p.add_argument("--max-steps", type=int, default=50,
                   help="batches per epoch to profile (0 = full epoch, ~1.5 h per epoch on a laptop CPU)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    return p.parse_args()


def report(device, args, dataset_len, epochs_done, iterator_startup, data_wait, compute_time, total_images):
    total_time = iterator_startup + data_wait + compute_time
    print("\n===== PIPELINE PROFILING =====")
    print(f"Device: {device}")
    print(f"Workers: {args.workers}")
    print(f"Batch size: {args.batch}")
    print(f"Dataset images per epoch: {dataset_len}")
    print(f"Steps per epoch profiled: {'full epoch' if args.max_steps == 0 else args.max_steps}")
    print(f"Epochs completed: {epochs_done}")
    print(f"Images processed: {total_images}")

    print("\n--- Time breakdown ---")
    print(f"Iterator startup: {iterator_startup:.4f} sec")
    print(f"Data waiting: {data_wait:.4f} sec")
    print(f"Model computation: {compute_time:.4f} sec")
    print(f"Total measured time: {total_time:.4f} sec")

    if total_time > 0 and total_images > 0:
        print("\n--- Time distribution ---")
        print(f"Iterator startup: {iterator_startup / total_time * 100:.2f}%")
        print(f"Data waiting: {data_wait / total_time * 100:.2f}%")
        print(f"Model computation: {compute_time / total_time * 100:.2f}%")
        print(f"Throughput: {total_images / total_time:.2f} images/sec")
        print(f"Data cost per image: {data_wait / total_images * 1000:.2f} ms")
        print(f"Compute cost per image: {compute_time / total_images * 1000:.2f} ms")


def main():
    args = parse_args()

    # Select available device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.xpu.is_available():
        device = torch.device("xpu")
    else:
        device = torch.device("cpu")

    print(f"Device: {device}")

    # Load FULL CIFAR-10 training dataset (50,000 images)
    dataset = RealImageDataset("data/processed/cifar10/train")
    print(f"Total dataset images: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"Batch size: {args.batch}")
    print(f"Workers: {args.workers}")
    print(f"Total batches per epoch: {len(loader)}")
    print(f"Profiling {'all' if args.max_steps == 0 else args.max_steps} batches per epoch, {args.epochs} epochs")

    # Create ResNet18 model
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    model.train()

    # Warm-up using one batch (not timed: first steps include one-off set-up costs)
    print("\nRunning warm-up...")
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad()
    loss = criterion(model(images), labels)
    loss.backward()
    optimizer.step()
    sync_device(device)

    # Profiling
    iterator_startup = 0.0
    data_wait = 0.0
    compute_time = 0.0
    total_images = 0
    epochs_done = 0

    print("\nStarting profiling... (Ctrl+C stops early and still prints the results)")

    try:
        for epoch in range(args.epochs):

            print(f"\nEpoch {epoch + 1}/{args.epochs}")

            # Measure iterator startup (starts worker processes when workers > 0)
            t1 = time.perf_counter()
            iterator = iter(loader)
            iterator_startup += time.perf_counter() - t1

            step = 0
            while True:
                if args.max_steps and step >= args.max_steps:
                    break

                # Measure data loading and waiting
                t1 = time.perf_counter()
                try:
                    images, labels = next(iterator)
                except StopIteration:
                    break
                data_wait += time.perf_counter() - t1

                # Measure model computation
                t1 = time.perf_counter()
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                sync_device(device)
                compute_time += time.perf_counter() - t1

                total_images += len(images)
                step += 1

                if step % 10 == 0:
                    elapsed = iterator_startup + data_wait + compute_time
                    print(f"  step {step}: {total_images} images, "
                          f"{total_images / elapsed:.1f} images/sec so far, loss {loss.item():.3f}")

            epochs_done += 1
            print(f"Images processed: {total_images}")

    except KeyboardInterrupt:
        print("\nStopped early by user: results below cover the steps completed so far.")

    report(device, args, len(dataset), epochs_done,
           iterator_startup, data_wait, compute_time, total_images)


if __name__ == "__main__":
    main()