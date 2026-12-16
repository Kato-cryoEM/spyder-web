"""Built-in node — filter.dose_weighted_sum — Filter.

Grant & Grigorieff (2015) dose-weighted summation of a stack. Each
frame contributes to the output with a frequency-dependent weight
that decays faster at high `k` for later frames — mirroring the
progressive radiation damage curve of a cryo-EM specimen.

This is the summation step of `motion.correct` with `dose_weight = on`,
extracted as a primitive so a step-by-step challenge can wire it in
as a single node where a plain `stack.mean` would otherwise go.

Formula (Grant 2015 eq. 3):
    N_c(k) = 0.245 · k^{-1.665} + 2.81    (critical dose, e/Å²)
    q_i(k) = exp(-d_i / (2 · N_c(k)))     (frame i weight at freq k)
    F̂(k)  = Σ q_i(k) · F_i(k) / Σ q_i(k)

Where `d_i = dose_per_frame · (i + 0.5)` is the mid-frame cumulative
dose. `apix` (Å/pixel) converts the Fourier bins to physical k.
"""

from __future__ import annotations

import numpy as np

from backend.plugin_api import register, N, Param, d


def _dose_weight_map(shape: tuple[int, int], frame_idx: int,
                     dose_per_frame: float, apix: float) -> np.ndarray:
    ny, nx = shape
    ky = (np.fft.fftfreq(ny).reshape(-1, 1).astype(np.float32)
          / max(apix, 1e-9))
    kx = (np.fft.rfftfreq(nx).reshape(1, -1).astype(np.float32)
          / max(apix, 1e-9))
    k = np.sqrt(ky ** 2 + kx ** 2)
    k = np.where(k < 1e-6, 1e-6, k)
    a, b, c = 0.245, -1.665, 2.81
    Nc = a * (k ** b) + c
    d_i = float(dose_per_frame) * (frame_idx + 0.5)
    return np.exp(-d_i / (2.0 * Nc)).astype(np.float32)


def _fn_dose_weighted_sum(stack, dose_per_frame: float = 1.0,
                           apix: float = 1.0):
    s = np.asarray(stack, dtype=np.float32)
    if s.ndim == 2:
        s = s[np.newaxis, ...]
    if s.ndim != 3:
        raise ValueError(
            f"filter.dose_weighted_sum: need (N, H, W) stack, got {s.shape}")
    n, ny, nx = s.shape
    accum = np.zeros((ny, nx // 2 + 1), dtype=np.complex64)
    norm = np.zeros((ny, nx // 2 + 1), dtype=np.float32)
    for i in range(n):
        wi = _dose_weight_map((ny, nx), i, dose_per_frame, apix)
        Fi = np.fft.rfft2(s[i])
        accum += Fi * wi
        norm += wi
    norm = np.where(norm < 1e-9, 1.0, norm)
    out = np.fft.irfft2(accum / norm, s=(ny, nx)).real.astype(np.float32)
    return {"image": d(out)}


register(N(
    "filter.dose_weighted_sum", "Dose-weighted sum (Grant 2015)", "Filter",
    "stack:stack", "image:image",
    [
        Param("dose_per_frame", "float", 1.0, min=0.0, max=1000.0, step=0.1),
        Param("apix",           "float", 1.0, min=0.01, max=100.0, step=0.1),
    ],
    "Grant & Grigorieff (2015) dose-weighted summation of a movie "
    "stack. Each frame contributes with a frequency-dependent weight "
    "that decays faster at high k for later frames, matching the "
    "critical-dose curve of radiation damage.\n\n"
    "**Formula**:\n"
    "    N_c(k) = 0.245 · k^-1.665 + 2.81  (e/Å²)\n"
    "    q_i(k) = exp(-d_i / (2 · N_c(k)))\n"
    "    F̂(k)  = Σ q_i(k) · F_i(k) / Σ q_i(k)\n\n"
    "Replaces a plain `stack.mean` at the end of the motion-correction "
    "pipeline. Needs `apix` (Å/pixel) and `dose_per_frame` (e/Å²) — "
    "without the correct physical scales the dose filter is just a "
    "wash. Compare the result against straight-mean of the same "
    "aligned stack to see where the weighting earns its keep.",
    _fn_dose_weighted_sum,
))
