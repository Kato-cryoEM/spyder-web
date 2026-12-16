"""Built-in node — math.polyfit_smooth (Polynomial smoothing) — Math.

Fit a low-order polynomial through a 1-D sequence of samples (shape
(N,) OR a column of a 2-D (N, K) array) and return the smoothed
sequence evaluated at the same points.

Motion-correction use case: a `stack.collect` inside a DO loop
accumulates per-frame CC shifts (`dy` or `dx`) into a 1-D array;
this node pulls them back to a physically-smooth drift trajectory
before they are re-applied to the frames. The MotionCor2 /
motion.correct node calls exactly this routine internally with
default order = 3.

Works also on 2-D arrays: each column is smoothed independently,
so a (N, 2) array of `(dy, dx)` rows smooths both axes in one call.
"""

from __future__ import annotations

import numpy as np

from backend.plugin_api import register, N, Param, d


def _fn_polyfit_smooth(image, order: int = 3, zero_mean: str = "off"):
    arr = np.asarray(image, dtype=np.float32)
    if arr.size == 0:
        return {"image": d(arr)}
    # Flatten trailing dims so (N, K) → columns; (N,) → single column.
    if arr.ndim == 1:
        series = arr.reshape(-1, 1)
    elif arr.ndim == 2:
        series = arr
    else:
        raise ValueError(
            f"math.polyfit_smooth: input must be 1-D or 2-D, got shape "
            f"{arr.shape}. Flatten a stack to (N,) with `stack.collect` on "
            f"scalar inputs, or feed a (N, K) doc.")
    n = int(series.shape[0])
    # Normalise t to [-1, 1] so polyfit stays well-conditioned.
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    deg = int(max(1, min(order, n - 1)))
    out = np.empty_like(series)
    for k in range(series.shape[1]):
        coeffs = np.polyfit(t, series[:, k].astype(np.float64), deg)
        out[:, k] = np.polyval(coeffs, t).astype(np.float32)
    if str(zero_mean).strip().lower() in ("on", "true", "yes", "1"):
        out = out - out.mean(axis=0, keepdims=True)
    # Preserve the input's shape (1-D in → 1-D out).
    if arr.ndim == 1:
        out = out[:, 0]
    return {"image": d(out.astype(np.float32))}


register(N(
    "math.polyfit_smooth", "Polynomial smoothing", "Math",
    "image:image", "image:image",
    [
        Param("order", "int", 3, min=1, max=9),
        Param("zero_mean", "select", "off", ["off", "on"]),
    ],
    "Fit a polynomial of degree `order` through a 1-D sequence and "
    "return the smoothed values at the same points. On a 2-D (N, K) "
    "input every column is smoothed independently, so an (N, 2) "
    "`(dy, dx)` series collapses to one call.\n\n"
    "The frame-index axis is normalised to [-1, 1] internally so the "
    "polyfit stays well-conditioned even for long stacks. Degree is "
    "auto-clamped to at most `n_samples - 1`.\n\n"
    "**Motion-correction use case**: wire `align.peaks.dy` through "
    "`stack.collect` inside a DO loop to accumulate per-frame CC "
    "shifts into a 1-D array; feed that into this node to recover "
    "a physically-smooth drift trajectory before re-applying with "
    "`geom.shift` in a second loop. This is what makes MotionCor2 / "
    "Unblur robust under shot noise.",
    _fn_polyfit_smooth,
))
