"""Decoded-image cache for the CIFAR-10 JPG dataset.

The uncached pipeline (RealImageDataset) opens and JPEG-decodes every image on
every epoch. This dataset decodes each JPG exactly once into a uint8 array
(50,000 x 32 x 32 x 3 = ~147 MiB), saves it under data/cache/, and serves later
reads from that array. Resize to 224x224, ToTensor and Normalize still run per
sample, so the model sees exactly the same tensors as the uncached pipeline;
only file access and JPEG decoding are removed.

Cache modes
  memory : the whole array is loaded into this process's RAM.
           (With DataLoader workers on macOS/Windows each worker gets a copy.)
  mmap   : the array is memory-mapped; the OS page cache keeps it in RAM and
           shares it between all worker processes (no per-worker copy).

Caching at 224x224 instead would need ~7.5 GB (uint8) or ~30 GB (float32),
which does not fit in the RAM of the test machine; caching at native
resolution is the trade-off used here.
"""

import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from real_dataset import RealImageDataset

CACHE_MODES = ("memory", "mmap")


class CachedImageDataset(Dataset):

    def __init__(self, root_dir, cache_dir="data/cache", mode="mmap"):
        if mode not in CACHE_MODES:
            raise ValueError(f"cache mode must be one of {CACHE_MODES}")

        # Reuse the uncached dataset for sample order, labels and transform so
        # both pipelines are identical apart from where the pixels come from.
        source = RealImageDataset(root_dir)
        self.classes = source.classes
        self.class_to_idx = source.class_to_idx
        self.transform = source.transform
        self.labels = np.array([label for _, label in source.samples], dtype=np.int64)
        self.mode = mode

        # The cache file is tied to the exact ordered list of image paths.
        fingerprint = hashlib.sha1(
            "\n".join(str(path) for path, _ in source.samples).encode()
        ).hexdigest()[:12]
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = cache_dir / (
            f"{Path(root_dir).name}_{len(source.samples)}_{fingerprint}_u8.npy"
        )

        self.build_seconds = 0.0
        self.built_now = False
        if not self.cache_path.exists():
            self.build_seconds = self._build(source.samples)
            self.built_now = True

        self._images = None
        self._open()
        if len(self._images) != len(self.labels):
            raise RuntimeError(f"Cache {self.cache_path} does not match the dataset size")

    def _build(self, samples):
        start = time.perf_counter()
        first = np.asarray(Image.open(samples[0][0]).convert("RGB"))
        images = np.empty((len(samples),) + first.shape, dtype=np.uint8)
        for index, (image_path, _) in enumerate(samples):
            with Image.open(image_path) as image:
                images[index] = np.asarray(image.convert("RGB"))
        temporary = self.cache_path.with_name(self.cache_path.stem + ".tmp.npy")
        np.save(temporary, images)
        temporary.replace(self.cache_path)
        return time.perf_counter() - start

    def _open(self):
        if self.mode == "memory":
            self._images = np.load(self.cache_path)
        else:
            self._images = np.load(self.cache_path, mmap_mode="r")

    # A memory-mapped array would be pickled as a full copy when DataLoader
    # starts worker processes; send only the path and re-map inside the worker.
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.mode == "mmap":
            state["_images"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self._images is None:
            self._open()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(np.asarray(self._images[index]))
        return self.transform(image), int(self.labels[index])
