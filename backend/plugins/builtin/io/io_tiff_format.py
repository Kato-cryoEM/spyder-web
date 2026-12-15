"""Multi-page TIFF reader + writer plugin.

Registers `.tif` / `.tiff` with the format registry so `io.load`,
`io.load_stack`, `io.save`, and `io.save_image` transparently handle
movie TIFFs produced by cryo-EM direct detectors (Falcon / K2 / K3).

Multi-page TIFFs become a 3D array `(N_frames, H, W)` — exactly the
stack shape downstream nodes expect. Single-page TIFFs become
`(1, H, W)` so the output is kind-stable regardless of frame count.

Why Pillow? It is already a dependency of the preview pipeline and
ships in the Pyodide default package set, so no extra WASM download
is needed on the browser build. For 8-bit / 16-bit / 32-bit grayscale
TIFF (the common cryo-EM cases) Pillow is sufficient. For LZW or
PackBits compression Pillow handles it transparently.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.formats import register_reader, register_writer


def _read_tiff(path: Path) -> np.ndarray:
    """Read a (possibly multi-page) TIFF into a (N, H, W) float32 array."""
    frames: list[np.ndarray] = []
    with Image.open(str(path)) as im:
        # Iterate every page/frame.
        try:
            n = getattr(im, "n_frames", 1)
        except Exception:  # noqa: BLE001 - pillow quirks on exotic TIFFs
            n = 1
        for i in range(int(n)):
            try:
                im.seek(i)
            except (EOFError, ValueError):
                break
            # Convert integer/float Pillow modes to float32. Modes we may
            # see from cryo-EM TIFFs: "I;16" (16-bit int), "I" (32-bit
            # int), "F" (32-bit float), "L" (8-bit int).
            frame = np.asarray(im, dtype=np.float32)
            if frame.ndim == 3:
                # RGB(A) TIFFs collapse to intensity. Rare for cryo-EM
                # movies but tolerated so the reader never surprises.
                frame = frame.mean(axis=-1)
            frames.append(frame)
    if not frames:
        raise ValueError(f"TIFF {path} has no readable pages")
    return np.stack(frames, axis=0).astype(np.float32)


def _write_tiff(path: Path, data: np.ndarray) -> None:
    """Write a 2D or 3D float32 array as a (multi-page) TIFF.

    The array is auto-normalised to [0, 255] uint8 so general viewers
    (Fiji, Preview.app) display it correctly. For round-tripping full
    float precision, use MRC — not TIFF.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 3:
        raise ValueError(f"cannot write shape {arr.shape} as TIFF")
    lo = float(arr.min()); hi = float(arr.max())
    scale = 255.0 / (hi - lo) if hi > lo else 1.0
    frames = [
        Image.fromarray(((arr[i] - lo) * scale).clip(0, 255).astype(np.uint8),
                        mode="L")
        for i in range(arr.shape[0])
    ]
    if len(frames) == 1:
        frames[0].save(str(path), format="TIFF")
    else:
        frames[0].save(
            str(path), format="TIFF",
            save_all=True, append_images=frames[1:],
        )


for _ext in (".tif", ".tiff"):
    register_reader(_ext, _read_tiff)
    register_writer(_ext, _write_tiff)
