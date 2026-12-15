"""Built-in node — motion.correct (Motion correction) — Motion.

Align every frame of a cryo-EM movie stack to a running reference by
cross-correlation, then sum the aligned frames. This is the classic
'simple motioncor' pipeline — the same thing MotionCor / Unblur /
RELION's own motion correction do at their core, minus patch-wise
local motion and dose weighting.

Pipeline (per iteration):
  1. reference = mean of (currently aligned) stack
  2. for each frame i: CC(frame_i, reference) → peak → (dy_i, dx_i)
  3. shift each frame_i by (-dy_i, -dx_i) ← aligned stack
  4. repeat for n_iterations if > 1

Outputs:
  - aligned_stack (same shape as input, drift removed)
  - summed       (single 2D image = mean of aligned stack)
  - shifts_csv   (per-frame "dy,dx" one row per frame — SPIDER doc style)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from backend.plugin_api import register, N, Param, d


def _xcorr_peak(frame: np.ndarray, ref: np.ndarray
                ) -> tuple[float, float]:
    """Full-image phase correlation; sub-pixel parabola refinement."""
    # Mean-centre both so CC isn't dominated by DC.
    a = frame - float(frame.mean())
    b = ref - float(ref.mean())
    Fa = np.fft.rfftn(a)
    Fb = np.fft.rfftn(b)
    cc = np.fft.irfftn(Fa * np.conj(Fb), s=a.shape).real
    cc = np.fft.fftshift(cc)
    cy, cx = cc.shape[0] // 2, cc.shape[1] // 2
    k = int(np.argmax(cc))
    py, px = divmod(k, cc.shape[1])
    # Parabola refinement (3-point) for sub-pixel accuracy. Fall back
    # to the integer peak if we're on the border.
    def _para(f_m, f_0, f_p):
        d = (f_m - f_p)
        denom = 2.0 * (f_m - 2.0 * f_0 + f_p)
        return 0.0 if abs(denom) < 1e-12 else d / denom
    sy = sx = 0.0
    if 0 < py < cc.shape[0] - 1:
        sy = _para(cc[py - 1, px], cc[py, px], cc[py + 1, px])
    if 0 < px < cc.shape[1] - 1:
        sx = _para(cc[py, px - 1], cc[py, px], cc[py, px + 1])
    dy = (py + sy) - cy
    dx = (px + sx) - cx
    return float(dy), float(dx)


def _fn_motion_correct(stack, n_iterations: int = 2,
                        search_cap: float = 32.0,
                        interpolation: str = "cubic"):
    s = np.asarray(stack, dtype=np.float32)
    if s.ndim == 2:
        s = s[np.newaxis, ...]
    if s.ndim != 3:
        raise ValueError(
            f"motion.correct: expected a stack (N, H, W), got {s.shape}")
    n, ny, nx = s.shape
    order = {"nearest": 0, "linear": 1, "cubic": 3, "quintic": 5}.get(
        interpolation, 3)

    aligned = s.copy()
    shifts = np.zeros((n, 2), dtype=np.float32)
    cap = float(search_cap)

    for _it in range(max(1, int(n_iterations))):
        ref = aligned.mean(axis=0)
        new_shifts = np.zeros_like(shifts)
        for i in range(n):
            dy, dx = _xcorr_peak(aligned[i], ref)
            # Clip to search_cap so a bad CC peak can't throw a frame
            # out of the box.
            dy = float(np.clip(dy, -cap, cap))
            dx = float(np.clip(dx, -cap, cap))
            new_shifts[i] = (dy, dx)
            # Apply the *cumulative* shift to the ORIGINAL frame so
            # interpolation only happens once per iteration.
            total_dy = float(shifts[i, 0] + dy)
            total_dx = float(shifts[i, 1] + dx)
            aligned[i] = ndi.shift(
                s[i], (-total_dy, -total_dx), order=order,
                mode="constant", cval=0.0,
            )
        shifts = shifts + new_shifts
        # If shifts barely moved, no point iterating further.
        if float(np.abs(new_shifts).max()) < 0.05:
            break

    # Re-centre the shifts so the mean is zero — motion correction has an
    # inherent global-translation ambiguity (any constant offset gives an
    # equally good alignment), and anchoring the mean at zero keeps the
    # summed image on the same canvas position as the specimen's natural
    # centre instead of drifting with the iteration.
    mean_shift = shifts.mean(axis=0)
    if np.any(np.abs(mean_shift) > 1e-3):
        shifts = shifts - mean_shift[np.newaxis, :]
        for i in range(n):
            aligned[i] = ndi.shift(
                s[i], (-float(shifts[i, 0]), -float(shifts[i, 1])),
                order=order, mode="constant", cval=0.0,
            )

    summed = aligned.mean(axis=0)
    rows = [f"{float(dy):.4f},{float(dx):.4f}"
            for dy, dx in shifts.tolist()]
    return {
        "aligned_stack": d(aligned.astype(np.float32)),
        "summed":        d(summed.astype(np.float32)),
        "shifts_csv":    "\n".join(rows),
    }


register(N(
    "motion.correct", "Motion correction (CC-based)", "Motion",
    "stack:stack",
    "aligned_stack:stack,summed:image,shifts_csv:string",
    [
        Param("n_iterations", "int", 2, min=1, max=20),
        Param("search_cap",   "float", 32.0, min=1.0, max=256.0, step=1.0),
        Param("interpolation", "select", "cubic",
              ["nearest", "linear", "cubic", "quintic"]),
    ],
    "Align every frame of a cryo-EM movie to a running mean reference "
    "via cross-correlation and sub-pixel peak refinement, then sum "
    "the aligned stack. Replicates the core of MotionCor / Unblur / "
    "RELION's own motion correction (minus patch-wise local motion "
    "and dose weighting).\n\n"
    "**`n_iterations`**: more passes refine the reference as shifts "
    "converge. 2 is almost always enough for a well-behaved movie.\n"
    "**`search_cap`**: maximum per-iteration shift in pixels — "
    "clips outlier CC peaks that would throw a frame out of the box.\n\n"
    "Outputs:\n"
    "  • `aligned_stack` — drift-removed frames (same shape as input)\n"
    "  • `summed`        — averaged aligned frames (single 2D image)\n"
    "  • `shifts_csv`    — per-frame `dy,dx` as a SPIDER-style doc\n\n"
    "Pair with `data.sim_movie` to see the drift blur vanish, or wire "
    "a real multi-page TIFF via `io.load_stack`.",
    _fn_motion_correct,
))
