"""Image I/O utilities for training.

Ported from ltx-trainer (Lightricks). Uses PIL + numpy for image handling,
matching the patterns in ``ltx_core_mlx/utils/image.py``.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image


def save_image(image_array: mx.array, output_path: Path | str) -> None:
    """Save an image array to a file.

    Args:
        image_array: Image as ``mx.array`` of shape ``(C, H, W)`` or
            ``(C, 1, H, W)`` in range ``[0, 1]`` or ``[0, 255]``.
            ``C`` must be 3 (RGB).
        output_path: Path to save the image (any PIL-supported format).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to numpy for PIL
    arr = np.array(image_array, copy=False)

    # Handle [C, 1, H, W] format (single frame from video tensor)
    if arr.ndim == 4:
        if arr.shape[1] == 1:
            arr = arr[:, 0, :, :]
        else:
            raise ValueError(f"Expected single-frame tensor with shape [C, 1, H, W], got shape {arr.shape}")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tensor [C, H, W], got {arr.ndim}D tensor")

    if arr.shape[0] != 3:
        raise ValueError(f"Expected 3 channels (RGB), got {arr.shape[0]} channels")

    # Normalise to [0, 255] uint8
    if arr.dtype in (np.float32, np.float64, np.float16) and arr.max() <= 1.0:
        arr = arr * 255.0

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # [C, H, W] -> [H, W, C]
    arr = arr.transpose(1, 2, 0)

    Image.fromarray(arr).save(output_path)
