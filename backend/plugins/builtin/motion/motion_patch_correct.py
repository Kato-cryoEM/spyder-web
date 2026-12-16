"""Built-in node — motion.patch_correct (Local patch motion step) — Motion.

The patch-wise (local) motion-correction step in isolation — the
ingredient that distinguishes MotionCor2 from plain CC alignment.

Takes a stack that has ALREADY had its global rigid motion corrected
(e.g. by the Challenge 10 pipeline) and returns a stack where each
frame has been additionally warped by a smooth, spatially-varying
displacement field estimated from per-patch CC. This mirrors the
patch step of `motion.correct` but is exposed as a primitive so a
step-by-step challenge can wire it in as a single node after the
global pipeline.

Algorithm (same as `motion.correct`'s patch block):
  1. Tile each frame into `patch_n × patch_n` cells.
  2. CC every cell against the same-position cell of the running mean.
  3. Temporally smooth the per-patch shifts with a polynomial of
     `smooth_order`, independently per axis and per patch position.
  4. Bilinearly upsample the (patch_n × patch_n) displacement grid
     to full image resolution to get a dense warp field.
  5. Warp each frame by the dense field — single `map_coordinates`
     call so interpolation happens only once.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from backend.plugin_api import register, N, Param, d


def _xcorr_peak(frame: np.ndarray, ref: np.ndarray
                ) -> tuple[float, float]:
    a = frame - float(frame.mean())
    b = ref - float(ref.mean())
    Fa = np.fft.rfftn(a); Fb = np.fft.rfftn(b)
    cc = np.fft.irfftn(Fa * np.conj(Fb), s=a.shape).real
    cc = np.fft.fftshift(cc)
    cy, cx = cc.shape[0] // 2, cc.shape[1] // 2
    k = int(np.argmax(cc))
    py, px = divmod(k, cc.shape[1])
    def _para(f_m, f_0, f_p):
        d = (f_m - f_p)
        denom = 2.0 * (f_m - 2.0 * f_0 + f_p)
        return 0.0 if abs(denom) < 1e-12 else d / denom
    sy = sx = 0.0
    if 0 < py < cc.shape[0] - 1:
        sy = _para(cc[py - 1, px], cc[py, px], cc[py + 1, px])
    if 0 < px < cc.shape[1] - 1:
        sx = _para(cc[py, px - 1], cc[py, px], cc[py, px + 1])
    return float((py + sy) - cy), float((px + sx) - cx)


def _polyfit_smooth_1d(series: np.ndarray, order: int) -> np.ndarray:
    n = int(series.shape[0])
    if n < 2:
        return series.astype(np.float32)
    deg = int(max(1, min(order, n - 1)))
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    coeffs = np.polyfit(t, series.astype(np.float64), deg)
    return np.polyval(coeffs, t).astype(np.float32)


def _fn_patch_correct(stack, patch_n: int = 5, smooth_order: int = 2,
                       search_cap: float = 8.0,
                       interpolation: str = "cubic"):
    s = np.asarray(stack, dtype=np.float32)
    if s.ndim != 3:
        raise ValueError(
            f"motion.patch_correct: expected (N, H, W) stack, got {s.shape}")
    n, ny, nx = s.shape
    pn = int(patch_n)
    if pn < 2:
        return {"stack": d(s.copy())}
    ph = ny // pn
    pw = nx // pn
    if ph < 8 or pw < 8:
        return {"stack": d(s.copy())}
    order = {"nearest": 0, "linear": 1, "cubic": 3, "quintic": 5}.get(
        interpolation, 3)
    ref = s.mean(axis=0)
    local = np.zeros((n, pn, pn, 2), dtype=np.float32)
    cap = float(search_cap)
    for pyi in range(pn):
        y0 = pyi * ph
        for pxi in range(pn):
            x0 = pxi * pw
            ref_patch = ref[y0:y0 + ph, x0:x0 + pw]
            for i in range(n):
                dy, dx = _xcorr_peak(s[i, y0:y0 + ph, x0:x0 + pw], ref_patch)
                local[i, pyi, pxi, 0] = float(np.clip(dy, -cap, cap))
                local[i, pyi, pxi, 1] = float(np.clip(dx, -cap, cap))
    # Temporal smoothing per patch.
    for pyi in range(pn):
        for pxi in range(pn):
            for ax in (0, 1):
                local[:, pyi, pxi, ax] = _polyfit_smooth_1d(
                    local[:, pyi, pxi, ax], smooth_order)

    cy = np.array([(i + 0.5) * ph for i in range(pn)], dtype=np.float32)
    cx = np.array([(j + 0.5) * pw for j in range(pn)], dtype=np.float32)
    step_y = float(cy[1] - cy[0])
    step_x = float(cx[1] - cx[0])
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    gy = ((yy - cy[0]) / step_y).clip(0, pn - 1)
    gx = ((xx - cx[0]) / step_x).clip(0, pn - 1)

    out = np.empty_like(s)
    for i in range(n):
        dy_full = ndi.map_coordinates(
            local[i, :, :, 0], [gy, gx], order=1, mode="nearest"
        ).astype(np.float32)
        dx_full = ndi.map_coordinates(
            local[i, :, :, 1], [gy, gx], order=1, mode="nearest"
        ).astype(np.float32)
        src_y = yy + dy_full
        src_x = xx + dx_full
        out[i] = ndi.map_coordinates(
            s[i], [src_y, src_x], order=order,
            mode="constant", cval=0.0,
        ).astype(np.float32)
    return {"stack": d(out)}


register(N(
    "motion.patch_correct", "Patch motion refine (local warp)", "Motion",
    "stack:stack", "stack:stack",
    [
        Param("patch_n",      "int", 5, min=2, max=16),
        Param("smooth_order", "int", 2, min=1, max=9),
        Param("search_cap",   "float", 8.0, min=0.5, max=64.0, step=0.5),
        Param("interpolation", "select", "cubic",
              ["nearest", "linear", "cubic", "quintic"]),
    ],
    "Patch (local) motion correction step — the MotionCor2 ingredient. "
    "Takes an already-globally-aligned stack and returns a stack where "
    "every frame is additionally warped by a smooth, spatially-varying "
    "displacement field.\n\n"
    "Pipeline (same as inside `motion.correct` with `patch_n ≥ 2`):\n"
    "  1. Tile each frame into `patch_n × patch_n` cells.\n"
    "  2. CC every cell against the same-position cell of the running "
    "mean; sub-pixel peak refinement.\n"
    "  3. Temporally smooth the per-patch (dy, dx) trajectories with a "
    "`smooth_order`-degree polynomial.\n"
    "  4. Bilinearly upsample the (patch_n × patch_n) displacement grid "
    "to full image resolution → dense warp field per frame.\n"
    "  5. Warp each frame by the dense field in a single "
    "`map_coordinates` call (interpolation only once).\n\n"
    "Wire this AFTER your global motion-correction pipeline so the "
    "input stack is already roughly aligned — the local residual is "
    "what patch correction picks up.",
    _fn_patch_correct,
))
