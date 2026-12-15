"""Built-in node — data.sim_movie (Sim · Movie stack with drift) — Data.

Simulated dose-fractionated cryo-EM movie: a sequence of noisy
sub-exposure frames derived from one clean reference image, shifted
by a smooth random-walk beam-induced drift trajectory.

Pair this with a motion-correction pipeline (per-frame CC to a
reference → shift back → sum) and compare the sum against the
clean reference — this is exactly the 'Challenge 9 · Motion
correction' setup.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from backend.plugin_api import register, N, Param, d
from pyspider import testdata as _td


def _drift_trajectory(n_frames: int, seed: int, amplitude: float
                      ) -> np.ndarray:
    """Smooth cumulative random walk on the image plane (dy, dx).

    Returns an (n_frames, 2) float32 array of per-frame shifts.
    Frame 0 is anchored at (0, 0); subsequent frames drift gradually
    in a continuous direction before changing — mimicking the typical
    S-shaped beam-induced motion trajectory of thin cryo-EM samples.
    """
    rng = np.random.default_rng(int(seed))
    # Smooth 1st-order random walk on the *velocity*, then integrate.
    # That gives a naturally smooth position curve (no sharp direction
    # reversals between adjacent frames).
    vel = rng.standard_normal((n_frames, 2)).astype(np.float32)
    # Low-pass the velocity by moving average so neighbouring frames
    # share the same direction (physical drift is smooth).
    k = max(1, n_frames // 5)
    kernel = np.ones(k, dtype=np.float32) / k
    vel[:, 0] = np.convolve(vel[:, 0], kernel, mode="same")
    vel[:, 1] = np.convolve(vel[:, 1], kernel, mode="same")
    pos = np.cumsum(vel, axis=0)
    # Anchor the MEAN position at (0, 0). Motion correction aligns frames
    # to each other and converges on the mean drift position; by centring
    # the trajectory on zero we make the drift-free sum identical to the
    # base image, so judging NCC against the base works directly.
    pos -= pos.mean(axis=0)
    # Rescale so the maximum per-axis excursion equals the requested
    # amplitude (pixels). Deterministic magnitude is what the challenge
    # judge relies on.
    peak = max(1e-6, float(np.max(np.abs(pos))))
    pos = pos * (float(amplitude) / peak)
    return pos.astype(np.float32)


def _fn_sim_movie(size: int = 128, n_frames: int = 20,
                   drift_amplitude: float = 6.0, noise_sigma: float = 0.8,
                   seed: int = 42):
    """Build a dose-fractionated movie stack (n_frames, size, size)."""
    N = int(size)
    nf = int(n_frames)
    if nf < 2:
        raise ValueError("n_frames must be at least 2 for a movie")
    # Use the Siemens star as the hidden "specimen" — rich frequency
    # content so motion blur is immediately obvious to the eye.
    base = _td.siemens_star(N, n_spokes=24).astype(np.float32)
    drift = _drift_trajectory(nf, seed, float(drift_amplitude))
    rng = np.random.default_rng(int(seed) + 1)
    frames = np.empty((nf, N, N), dtype=np.float32)
    for i in range(nf):
        dy, dx = float(drift[i, 0]), float(drift[i, 1])
        shifted = ndi.shift(base, (dy, dx), order=3,
                             mode="constant", cval=0.0)
        noise = rng.standard_normal((N, N)).astype(np.float32) * float(noise_sigma)
        frames[i] = (shifted + noise).astype(np.float32)
    return {"stack": d(frames)}


register(N(
    "data.sim_movie", "Sim · Movie stack (drift)", "Data",
    "", "stack:stack",
    [
        Param("size", "int", 128, min=32, max=1024),
        Param("n_frames", "int", 20, min=2, max=200),
        Param("drift_amplitude", "float", 6.0, min=0.0, max=64.0, step=0.5),
        Param("noise_sigma", "float", 0.8, min=0.0, max=5.0, step=0.1),
        Param("seed", "int", 42, min=0, max=2_000_000_000),
    ],
    "Simulated cryo-EM movie: a Siemens-star 'specimen' shifted by a "
    "smooth random-walk drift trajectory (cumulative motion over "
    "`n_frames`) plus Gaussian shot noise per frame. Use this as a "
    "practice input for motion-correction pipelines — align the "
    "frames back and sum them to recover the clean star. "
    "`drift_amplitude` is the max per-axis excursion in pixels; "
    "`noise_sigma` is in image units (base image is in [0,1]).",
    _fn_sim_movie,
))
