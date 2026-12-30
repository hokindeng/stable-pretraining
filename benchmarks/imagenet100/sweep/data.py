"""ImageNet-100 for the sweep: raw pixels on disk and one transform per input layout.

``python data.py --parquet DIR --out DIR`` decodes the images once, resizes the short
side to 256 px and writes the pixels to one flat file per split. Training then reads
them through a memory map, so no time goes into JPEG decoding.
"""

import argparse
import functools
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SHORT_SIDE = 256
NUM_CLASSES = 100


class PixelDataset(torch.utils.data.Dataset):
    """Images of one split as ``{"image": PIL, "label": int, "sample_idx": int}``.

    Args:
        root: Folder written by :func:`prepare`.
        split: ``"train"`` or ``"validation"``.
        transform: Applied to the sample dict.
        indices: Subset of the split; ``sample_idx`` counts within the subset.
    """

    def __init__(self, root, split, transform=None, indices=None):
        self.root, self.split, self.transform = Path(root), split, transform
        meta = np.load(self.root / f"{split}.npz")
        self.offsets, self.sizes, self.labels = (
            meta["offsets"],
            meta["sizes"],
            meta["labels"],
        )
        self.indices = np.arange(len(self.labels)) if indices is None else indices
        self._pixels = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._pixels is None:  # opened in each worker
            self._pixels = np.memmap(self.root / f"{self.split}.bin", np.uint8, "r")
        j = self.indices[i]
        h, w = self.sizes[j]
        start = self.offsets[j]
        pixels = np.array(self._pixels[start : start + int(h) * int(w) * 3])
        sample = {
            "image": Image.fromarray(pixels.reshape(h, w, 3)),
            "label": int(self.labels[j]),
            "sample_idx": int(i),
        }
        return self.transform(sample) if self.transform else sample


def per_class_indices(labels, start, stop):
    """Positions ``start:stop`` of every class, in dataset order."""
    order = np.argsort(labels, kind="stable")
    splits = np.split(order, np.searchsorted(labels[order], np.arange(1, NUM_CLASSES)))
    return np.sort(np.concatenate([s[start:stop] for s in splits]))


def _decode(row):
    image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    scale = SHORT_SIDE / min(image.size)
    size = tuple(max(SHORT_SIDE, round(s * scale)) for s in image.size)
    return np.asarray(image.resize(size, Image.BICUBIC)), row["label"]


def prepare(parquet, out, limit_per_class=None, workers=8):
    """Write ``<split>.bin`` (pixels) and ``<split>.npz`` (index) from parquet files."""
    import pyarrow.parquet as pq

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        offsets, sizes, labels, position = [], [], [], 0
        seen = np.zeros(NUM_CLASSES, dtype=int)
        files = sorted(Path(parquet).glob(f"{split}-*.parquet"))
        if not files:
            raise FileNotFoundError(f"no {split}-*.parquet in {parquet}")
        with (
            open(out / f"{split}.bin.tmp", "wb") as f,
            ProcessPoolExecutor(workers) as pool,
        ):
            for file in files:
                for batch in pq.ParquetFile(file).iter_batches(1024):
                    rows = []
                    for row in batch.to_pylist():
                        if limit_per_class and seen[row["label"]] >= limit_per_class:
                            continue
                        seen[row["label"]] += 1
                        rows.append(row)
                    for pixels, label in pool.map(_decode, rows, chunksize=32):
                        f.write(pixels.tobytes())
                        offsets.append(position)
                        sizes.append(pixels.shape[:2])
                        labels.append(label)
                        position += pixels.size
        np.savez(
            out / f"{split}.npz",
            offsets=np.array(offsets, np.int64),
            sizes=np.array(sizes, np.int32),
            labels=np.array(labels, np.int64),
        )
        (out / f"{split}.bin.tmp").rename(out / f"{split}.bin")
        print(json.dumps({"split": split, "images": len(labels), "bytes": position}))


def _photometric(blur=0.5, solarize=0.2):
    from stable_pretraining.data import transforms as T

    return [
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
        T.RandomGrayscale(p=0.2),
        T.PILGaussianBlur(p=blur),
        *([T.RandomSolarize(threshold=128, p=solarize)] if solarize else []),
    ]


def _normalize():
    # Leave uint8 pixels for :func:`to_device`: a quarter of the bytes to collate and
    # to copy, and normalizing on the CPU would take a quarter of the loading time.
    from stable_pretraining.data import transforms as T

    return T.ToImage(dtype=torch.uint8, scale=False)


@functools.lru_cache(maxsize=None)
def _statistics(device):
    import stable_pretraining as spt

    norm = spt.data.static.ImageNet
    return [torch.tensor(norm[k]).view(3, 1, 1).to(device) for k in ("mean", "std")]


def to_device(batch, device):
    """Copy a nested batch without waiting for the device; normalize uint8 images."""
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(v, device) for v in batch)
    if not torch.is_tensor(batch):
        return batch
    batch = batch.to(device, non_blocking=True)
    if batch.dtype != torch.uint8:
        return batch
    mean, std = _statistics(device)
    return (batch.float() / 255 - mean) / std


def _view(size=224, scale=(0.08, 1.0), extra=()):
    from stable_pretraining.data import transforms as T

    return T.Compose(
        T.RandomResizedCrop((size, size), scale=scale), *extra, _normalize()
    )


def _two_views():
    # BYOL's asymmetric pair, as in benchmarks/imagenet10/two_view.py
    return [
        _view(extra=_photometric(blur=1.0, solarize=0)),
        _view(extra=_photometric(blur=0.1)),
    ]


def _two():
    from stable_pretraining.data import transforms as T

    return T.MultiViewTransform(_two_views())


def _pcl():
    from stable_pretraining.data import transforms as T

    return T.MultiViewTransform(dict(zip(("view1", "view2"), _two_views())))


def _crops(n_global, n_local):
    from stable_pretraining.data import transforms as T

    return T.MultiViewTransform(
        {
            **{
                f"global_{i}": _view(scale=(0.4, 1.0), extra=_photometric())
                for i in range(n_global)
            },
            **{
                f"local_{i}": _view(96, (0.05, 0.4), _photometric())
                for i in range(n_local)
            },
        }
    )


def _one():
    from stable_pretraining.data import transforms as T

    return _view(scale=(0.2, 1.0), extra=[T.RandomHorizontalFlip(p=0.5)])


def _lab():
    from stable_pretraining.data import transforms as T

    return T.Compose(
        T.RandomResizedCrop((224, 224), scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToImage(),
        T.RGBToLabViews(),
    )


def _equimod():
    from stable_pretraining.data import transforms as T

    def view():  # the four transforms whose parameters EquiMod reads
        return T.Compose(
            T.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8),
            T.RandomGrayscale(p=0.2),
            _normalize(),
        )

    return T.MultiViewTransform([eval_transform(), view(), view()])


def _iwm():
    # as benchmarks/imagenet10/iwm-vit-small.py
    import stable_pretraining as spt
    from stable_pretraining.data import transforms as T

    norm = spt.data.static.ImageNet
    return T.Compose(
        T.RandomResizedCrop((224, 224), scale=(0.3, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToImage(),
        T.MultiViewTransform(
            {
                "target": T.Compose(
                    T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8), T.ToImage(**norm)
                ),
                "source": T.Compose(
                    T.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
                    T.RandomGrayscale(p=0.2),
                    T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0), p=0.2),
                    T.RandomSolarize(threshold=0.5, p=0.2),
                    T.ToImage(**norm),
                ),
            }
        ),
        T.IWMAction(),
    )


def _jem():
    from stable_pretraining.data import transforms as T

    photometric = _photometric()[1:]  # the aligned crop already flips
    return T.AlignedMultiCrop(
        {"teacher": 224, "global": 224, **{f"local_{i}": 96 for i in range(4)}},
        transform=T.Compose(*photometric, _normalize()),
    )


#: Input layout -> (builder of the training transform, encoder crops per image).
TRAIN_TRANSFORMS = {
    "two": (_two, 2),
    "pcl": (_pcl, 2),
    "lab": (_lab, 2),
    "equimod": (_equimod, 3),
    "iwm": (_iwm, 2),
    "jem": (_jem, 6),
    "one": (_one, 1),
    "one_strong": (lambda: _view(extra=_photometric()), 1),
    "crops_2_0": (lambda: _crops(2, 0), 2),
    "crops_2_4": (lambda: _crops(2, 4), 6),
    "crops_2_6": (lambda: _crops(2, 6), 8),
}


def eval_transform(layout="one", normalize=False):
    """Center crop; CMC gets the same crop as Lab views.

    ``normalize`` returns floats, for code that does not call :func:`to_device`.
    """
    import stable_pretraining as spt
    from stable_pretraining.data import transforms as T

    crop = T.CenterCrop((224, 224))
    if layout == "lab":
        return T.Compose(crop, T.ToImage(), T.RGBToLabViews())
    if normalize:
        return T.Compose(crop, T.ToImage(**spt.data.static.ImageNet))
    return T.Compose(crop, _normalize())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit-per-class", type=int)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    prepare(a.parquet, a.out, a.limit_per_class, a.workers)
