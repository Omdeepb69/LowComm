"""Send arrays back and forth: shrink and sharpen a batch of images.

    python examples/process_images.py --images 200 --batch 10

Payloads are bytes, so arrays travel in numpy's own .npy format, read with
``allow_pickle=False``: a payload can't run code on the machine that opens it.
The images here are generated; load yours in ``submit`` instead.
"""

import argparse
import io

import _example
import numpy as np

import lowcomm
from lowcomm.connector.batch import SubmitterAPI


def to_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def from_bytes(data: bytes) -> np.ndarray:
    array: np.ndarray = np.load(io.BytesIO(data), allow_pickle=False)
    return array


def thumbnails(payload: bytes) -> bytes:
    images = from_bytes(payload).astype(np.float32)  # (batch, height, width, 3)
    n, height, width, channels = images.shape
    small = images.reshape(n, height // 4, 4, width // 4, 4, channels).mean(axis=(2, 4))
    padded = np.pad(small, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    around = (padded[:, :-2, 1:-1] + padded[:, 2:, 1:-1]
              + padded[:, 1:-1, :-2] + padded[:, 1:-1, 2:]) / 4  # fmt: skip
    return to_bytes(np.clip(small + 0.5 * (small - around), 0, 255).astype(np.uint8))


def submit(api: SubmitterAPI, args: argparse.Namespace) -> None:
    size = args.size // 4 * 4
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (args.images, size, size, 3), dtype=np.uint8)
    # A batch per task: one image each would spend more time on requests than on work.
    batches = [images[i : i + args.batch] for i in range(0, len(images), args.batch)]
    results = lowcomm.map_tasks("thumbnails", map(to_bytes, batches), api=api)
    small = np.concatenate([from_bytes(r) for r in results])
    print(f"{images.shape} -> {small.shape} in {len(batches)} tasks, "
          f"{images.nbytes / 1e6:.1f} MB sent, {small.nbytes / 1e6:.1f} MB back")  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8, help="images per task")
    parser.add_argument("--size", type=int, default=256, help="height and width in pixels")
    _example.run({"thumbnails": thumbnails}, submit, parser)
