from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _list_image_stems(images_dir: Path) -> list[str]:
    stems = [path.stem for path in images_dir.iterdir() if path.is_file() and not path.name.startswith(".")]
    stems.sort()
    if not stems:
        raise RuntimeError(f"No image files found in {images_dir}")
    return stems


def _find_file_by_stem(directory: Path, stem: str) -> Path:
    matches = [path for path in directory.glob(f"{stem}.*") if path.is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one file for stem '{stem}' in {directory}, found {len(matches)}")
    return matches[0]


class SegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        image_size: Optional[Sequence[int]] = None,
        channels: int = 3,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = tuple(image_size) if image_size is not None else None
        self.channels = channels
        self.ids = _list_image_stems(self.images_dir)

    def __len__(self) -> int:
        return len(self.ids)

    def _load_image(self, path: Path) -> np.ndarray:
        mode = "RGB" if self.channels == 3 else "L"
        img = Image.open(path).convert(mode)
        if self.image_size is not None:
            img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        if self.channels == 1:
            arr = arr[None, ...]
        else:
            arr = arr.transpose(2, 0, 1)
        return arr

    def _load_mask(self, path: Path) -> np.ndarray:
        mask = Image.open(path).convert("L")
        if self.image_size is not None:
            mask = mask.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
        arr = (np.asarray(mask) > 0).astype(np.float32)
        return arr[None, ...]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        stem = self.ids[index]
        image = self._load_image(_find_file_by_stem(self.images_dir, stem))
        mask = self._load_mask(_find_file_by_stem(self.masks_dir, stem))
        return {
            "image": torch.from_numpy(image).contiguous(),
            "mask": torch.from_numpy(mask).contiguous(),
            "sample_name": stem,
        }


def split_hw(value: Optional[Sequence[int]]) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("image_size must contain exactly two integers: H W")
    return int(value[0]), int(value[1])
