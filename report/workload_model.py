#!/usr/bin/env python3
"""Work and memory traffic of one ResNet-18 training step, for the roofline chart.

FLOPs are counted exactly from the layer shapes (convolutions and the final linear layer,
2 FLOPs per multiply-add); a training step costs about 3x the forward pass
(forward, gradient w.r.t. activations, gradient w.r.t. weights).

DRAM traffic is a simple *model*, not a measurement (same approach as the lecture roofline):
    activations: every layer reads its input and writes its output in the forward pass,
                 and reads/writes about twice that in the backward pass  -> 3 x (in + out)
    weights:     forward read, backward read, gradient write, SGD+momentum read/write
                 -> about 7 x parameter bytes per step, shared by the images of the batch
It assumes no reuse in cache between layers, so it is an upper bound on traffic and a lower
bound on arithmetic intensity.

Run once (CPU, a few seconds):  .venv/bin/python report/workload_model.py
Writes report/data/resnet18_workload.csv, read by report/team_data.py.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock

OUT = Path(__file__).resolve().parent / "data" / "resnet18_workload.csv"


def forward_counts(image_px: int):
    """FLOPs and activation elements (inputs + outputs of every layer) for one image."""
    model = resnet18(num_classes=10).eval()
    flops = 0
    elements = 0

    def leaf_hook(module, inputs, output):
        nonlocal flops, elements
        x = inputs[0]
        elements += x[0].numel() + output[0].numel()
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1]
            flops += 2 * (module.in_channels // module.groups) * k * output[0].numel()
        elif isinstance(module, nn.Linear):
            flops += 2 * module.in_features * module.out_features

    def block_hook(module, inputs, output):  # residual add: read two tensors, write one
        nonlocal elements
        elements += 3 * output[0].numel()

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.Linear)):
            m.register_forward_hook(leaf_hook)
        elif isinstance(m, BasicBlock):
            m.register_forward_hook(block_hook)
    with torch.no_grad():
        model(torch.zeros(1, 3, image_px, image_px))
    params = sum(p.numel() for p in model.parameters())
    return flops, elements, params


def main():
    rows = []
    for px in (224, 32):
        fwd_flops, elements, params = forward_counts(px)
        train_flops = 3 * fwd_flops
        for precision, act_bytes in (("fp32", 4), ("16-bit", 2)):
            for batch in (32, 64, 128, 256):
                act = 3 * elements * act_bytes
                weights = 7 * params * 4 / batch
                bytes_per_image = act + weights
                rows.append({
                    "image_px": px, "precision": precision, "batch": batch,
                    "train_gflop_per_image": round(train_flops / 1e9, 3),
                    "dram_mb_per_image": round(bytes_per_image / 1e6, 2),
                    "intensity_flop_per_byte": round(train_flops / bytes_per_image, 1),
                    "params_million": round(params / 1e6, 2),
                })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
