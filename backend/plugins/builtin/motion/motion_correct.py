"""Built-in node — motion.correct (Motion correction) — Motion.

Global-rigid motion correction for cryo-EM movies. This is the modern
'physical' algorithm (MotionCor / Unblur / RELION core), not just
iterative image-mean alignment. Three ingredients:

  1. **Per-frame cross-correlation** to a running-mean reference,
     with sub-pixel parabola peak refinement.
  2. **Smooth-trajectory fit** — a polynomial (or spline) is fitted to
     the per-frame shifts versus frame index, enforcing temporal
     continuity of beam-induced motion. The smoothed shifts, not the
     raw CC peaks, are applied to the frames. This is what makes
     motion correction robust under per-frame shot noise.
  3. **Dose-weighted summation (Grant & Grigorieff, 2015)** — the final
     aligned sum is a frequency-dependent weighted average where later
     frames contribute less at high spatial frequencies, reflecting the
     progressive radiation damage.

Outputs:
  - aligned_stack
  - summed (dose-weighted if enabled, else straight mean)
  - shifts_csv (one SPIDER-style `dy,dx` row per frame; smoothed values)

Pipeline (per iteration):
  ref     = mean(aligned)
  raw_i   = CC-peak(frame_i, ref)             # noisy per-frame shift
  smooth  = polyfit(frame_index, raw_i, order)  # temporal regulariser
  cumul   = cumul + smooth                    # accumulate across iters
  aligned_i = shift(ORIGINAL frame_i, -cumul_i)  # single interpolation
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from backend.plugin_api import register, N, Param, d


# --- (1) per-frame cross-correlation -------------------------------------

def _xcorr_peak(frame: np.ndarray, ref: np.ndarray
                ) -> tuple[float, float]:
    """Full-image CC with sub-pixel parabola refinement."""
    a = frame - float(frame.mean())
    b = ref   - float(ref.mean())
    Fa = np.fft.rfftn(a)
    Fb = np.fft.rfftn(b)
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


# --- (2) smooth-trajectory fit -------------------------------------------

def _smooth_trajectory(shifts: np.ndarray, order: int) -> np.ndarray:
    """Fit a low-order polynomial independently to dy(t) and dx(t)
    across frames t = 0..N-1, and return the smoothed trajectory.

    Beam-induced drift is physically a continuous time-dependent
    displacement — the per-frame CC estimates are a noisy sample of
    that curve, and the polynomial pulls the trajectory back to its
    smooth form. This is the single most impactful ingredient when
    frames are dim / noisy (= real cryo-EM movies).
    """
    n = int(shifts.shape[0])
    if n < 2:
        return shifts.astype(np.float32)
    # Clamp the polynomial order to at most n-1 so the fit is
    # well-posed even for short stacks.
    deg = int(max(1, min(order, n - 1)))
    # Normalise the frame axis to [-1, 1] so np.polyfit stays
    # well-conditioned even for higher orders / longer stacks.
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    out = np.empty_like(shifts, dtype=np.float32)
    for axis in (0, 1):
        coeffs = np.polyfit(t, shifts[:, axis].astype(np.float64), deg)
        out[:, axis] = np.polyval(coeffs, t).astype(np.float32)
    return out


# --- (2b) patch motion correction ----------------------------------------

def _patch_motion(aligned: np.ndarray, orig: np.ndarray,
                   global_shifts: np.ndarray,
                   patch_n: int, smooth_order: int,
                   search_cap_local: float,
                   order_interp: int) -> tuple[np.ndarray, np.ndarray]:
    """Local motion correction after global alignment (MotionCor2 style).

    Partition each frame into a ``patch_n × patch_n`` grid and
    cross-correlate every patch against the corresponding patch of
    the running mean. The resulting (N × patch_n × patch_n, 2) field
    of local shifts is temporally smoothed per-patch (polynomial),
    then bilinearly interpolated to full image resolution to give a
    dense warp field per frame. The warp is composed with the global
    shift and applied in a single `map_coordinates` call so the
    frame is interpolated only once.

    Returns the warped stack and the (N, py, px, 2) local-shift grid
    (smoothed values, in pixels, relative to the global alignment).
    """
    n, ny, nx = aligned.shape
    if patch_n < 2:
        return aligned, np.zeros((n, 0, 0, 2), dtype=np.float32)
    ph = ny // patch_n
    pw = nx // patch_n
    if ph < 8 or pw < 8:
        # Patch too small to carry meaningful signal — bail out.
        return aligned, np.zeros((n, 0, 0, 2), dtype=np.float32)

    ref = aligned.mean(axis=0)
    local = np.zeros((n, patch_n, patch_n, 2), dtype=np.float32)
    cap = float(search_cap_local)
    for pyi in range(patch_n):
        y0 = pyi * ph
        for pxi in range(patch_n):
            x0 = pxi * pw
            ref_patch = ref[y0:y0 + ph, x0:x0 + pw]
            for i in range(n):
                frame_patch = aligned[i, y0:y0 + ph, x0:x0 + pw]
                dy, dx = _xcorr_peak(frame_patch, ref_patch)
                local[i, pyi, pxi, 0] = float(np.clip(dy, -cap, cap))
                local[i, pyi, pxi, 1] = float(np.clip(dx, -cap, cap))

    # Temporal smoothing per patch position (independent poly in frame idx).
    for pyi in range(patch_n):
        for pxi in range(patch_n):
            local[:, pyi, pxi] = _smooth_trajectory(
                local[:, pyi, pxi], smooth_order)

    # Patch centres in image coordinates.
    cy = np.array([(i + 0.5) * ph for i in range(patch_n)], dtype=np.float32)
    cx = np.array([(j + 0.5) * pw for j in range(patch_n)], dtype=np.float32)

    # Build dense flow and warp each frame. The sampling coordinates
    # are `(y, x) + total_shift(y, x, i)`, so map_coordinates does
    # one interpolation that composes global + local.
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    out = np.empty_like(aligned)
    for i in range(n):
        # Bilinear upsample of (patch_n, patch_n, 2) → (ny, nx, 2).
        local_dy_full = _bilinear_upsample(local[i, :, :, 0], cy, cx, ny, nx)
        local_dx_full = _bilinear_upsample(local[i, :, :, 1], cy, cx, ny, nx)
        gy, gx = float(global_shifts[i, 0]), float(global_shifts[i, 1])
        src_y = yy + gy + local_dy_full
        src_x = xx + gx + local_dx_full
        out[i] = ndi.map_coordinates(
            orig[i], [src_y, src_x], order=order_interp,
            mode="constant", cval=0.0,
        ).astype(np.float32)
    return out, local


def _bilinear_upsample(grid: np.ndarray, cy: np.ndarray, cx: np.ndarray,
                        ny: int, nx: int) -> np.ndarray:
    """Bilinearly upsample a (py, px) value grid to (ny, nx) using the
    patch-centre coordinates (cy, cx)."""
    # Scipy's map_coordinates can do this if we transform output
    # pixel positions to GRID coordinates (fractional patch index).
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    # Linear map from image pixel → fractional patch index
    def _to_grid(coord: np.ndarray, centres: np.ndarray) -> np.ndarray:
        if centres.size < 2:
            return np.zeros_like(coord)
        step = float(centres[1] - centres[0])
        return (coord - centres[0]) / step
    gy = _to_grid(yy, cy).clip(0, grid.shape[0] - 1)
    gx = _to_grid(xx, cx).clip(0, grid.shape[1] - 1)
    return ndi.map_coordinates(
        grid.astype(np.float32), [gy, gx], order=1,
        mode="nearest",
    ).astype(np.float32)


# --- (3) dose-weighted summation -----------------------------------------

def _dose_filter(shape: tuple[int, int], frame_idx: int, n_frames: int,
                  dose_per_frame: float, apix: float
                  ) -> np.ndarray:
    """Grant & Grigorieff 2015 critical-dose B-factor at each frequency.

    Returns a 2D weight map (ny, nx) in rfft layout. The per-pixel
    weight for frame i at spatial frequency k is

        q_i(k) = exp(-d_i / (2 * N_c(k)))

    with the empirical critical-dose curve
        N_c(k) = a · k^b + c,   a = 0.245,  b = -1.665,  c = 2.81
    (electrons/Å², fitted to amyloid; Grant 2015 eq.3). `k` is in
    cycles / Å, so `apix` (Å/pixel) matters.
    """
    ny, nx = shape
    # 2D frequency grid (cycles/Å) centred at DC, matching np.fft.rfft2 output
    ky = np.fft.fftfreq(ny).reshape(-1, 1).astype(np.float32) / max(apix, 1e-9)
    kx = np.fft.rfftfreq(nx).reshape(1, -1).astype(np.float32) / max(apix, 1e-9)
    k = np.sqrt(ky ** 2 + kx ** 2)
    k = np.where(k < 1e-6, 1e-6, k)   # avoid div by 0 at DC
    a, b, c = 0.245, -1.665, 2.81
    Nc = a * (k ** b) + c             # critical dose at this frequency
    d_i = dose_per_frame * (frame_idx + 0.5)   # mid-frame cumulative dose
    return np.exp(-d_i / (2.0 * Nc)).astype(np.float32)


def _dose_weighted_sum(aligned: np.ndarray, dose_per_frame: float,
                        apix: float) -> np.ndarray:
    """Per-frequency weighted sum over frames.

    Σ_i q_i(k) · F_i(k)   /   Σ_i q_i(k)
    """
    n, ny, nx = aligned.shape
    accum = np.zeros((ny, nx // 2 + 1), dtype=np.complex64)
    norm  = np.zeros((ny, nx // 2 + 1), dtype=np.float32)
    for i in range(n):
        Fi = np.fft.rfft2(aligned[i])
        wi = _dose_filter((ny, nx), i, n, dose_per_frame, apix)
        accum += Fi * wi
        norm  += wi
    norm = np.where(norm < 1e-9, 1.0, norm)
    out = np.fft.irfft2(accum / norm, s=(ny, nx)).real
    return out.astype(np.float32)


# --- driver --------------------------------------------------------------

def _fn_motion_correct(stack,
                        n_iterations: int = 2,
                        smooth_order: int = 3,
                        search_cap: float = 32.0,
                        patch_n: int = 0,
                        patch_smooth_order: int = 2,
                        search_cap_local: float = 8.0,
                        dose_weight: str = "off",
                        dose_per_frame: float = 1.0,
                        apix: float = 1.0,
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
    shifts = np.zeros((n, 2), dtype=np.float32)   # cumulative, smoothed
    cap = float(search_cap)

    for _it in range(max(1, int(n_iterations))):
        ref = aligned.mean(axis=0)
        raw = np.zeros((n, 2), dtype=np.float32)
        for i in range(n):
            dy, dx = _xcorr_peak(aligned[i], ref)
            raw[i, 0] = float(np.clip(dy, -cap, cap))
            raw[i, 1] = float(np.clip(dx, -cap, cap))
        # ★ Temporal smoothing — the critical ingredient.
        smoothed_delta = _smooth_trajectory(raw, int(smooth_order))
        new_total = shifts + smoothed_delta
        for i in range(n):
            aligned[i] = ndi.shift(
                s[i], (-float(new_total[i, 0]), -float(new_total[i, 1])),
                order=order, mode="constant", cval=0.0,
            )
        shifts = new_total
        if float(np.abs(smoothed_delta).max()) < 0.05:
            break

    # Remove the global-translation ambiguity: set mean shift to zero.
    mean_shift = shifts.mean(axis=0)
    if np.any(np.abs(mean_shift) > 1e-3):
        shifts = shifts - mean_shift[np.newaxis, :]
        for i in range(n):
            aligned[i] = ndi.shift(
                s[i], (-float(shifts[i, 0]), -float(shifts[i, 1])),
                order=order, mode="constant", cval=0.0,
            )

    # ★ Patch (local) motion correction after global convergence. Each
    # frame is tiled into patch_n × patch_n cells, every cell CC'd
    # against the corresponding cell of the running mean, the per-patch
    # trajectory is smoothed in time, and the resulting dense warp is
    # composed with the global shift so interpolation happens only once.
    if int(patch_n) >= 2:
        aligned, local_shifts = _patch_motion(
            aligned, s, shifts,
            int(patch_n), int(patch_smooth_order),
            float(search_cap_local), order,
        )

    # Final summation — straight mean OR dose-weighted (Grant 2015).
    dw = dose_weight.strip().lower()
    if dw == "on" and float(dose_per_frame) > 0.0 and float(apix) > 0.0:
        summed = _dose_weighted_sum(aligned, float(dose_per_frame), float(apix))
    else:
        summed = aligned.mean(axis=0).astype(np.float32)

    rows = [f"{float(dy):.4f},{float(dx):.4f}"
            for dy, dx in shifts.tolist()]
    return {
        "aligned_stack": d(aligned.astype(np.float32)),
        "summed":        d(summed),
        "shifts_csv":    "\n".join(rows),
    }


register(N(
    "motion.correct", "Motion correction (CC + poly fit + dose weight)",
    "Motion",
    "stack:stack",
    "aligned_stack:stack,summed:image,shifts_csv:string",
    [
        Param("n_iterations", "int", 2, min=1, max=20),
        Param("smooth_order", "int", 3, min=1, max=9),
        Param("search_cap",   "float", 32.0, min=1.0, max=256.0, step=1.0),
        # Patch (local) motion correction — set >= 2 to enable.
        Param("patch_n",            "int", 0, min=0, max=16),
        Param("patch_smooth_order", "int", 2, min=1, max=9),
        Param("search_cap_local",   "float", 8.0, min=0.5, max=64.0, step=0.5),
        # Grant & Grigorieff dose weighting.
        Param("dose_weight",  "select", "off", ["off", "on"]),
        Param("dose_per_frame", "float", 1.0, min=0.0, max=1000.0, step=0.1),
        Param("apix",           "float", 1.0, min=0.01, max=100.0, step=0.1),
        Param("interpolation", "select", "cubic",
              ["nearest", "linear", "cubic", "quintic"]),
    ],
    "Global + patch (local) motion correction for cryo-EM movies — "
    "the MotionCor2 / Unblur / RELION-MC core. Four ingredients:\n\n"
    "**1. Per-frame CC** against a running-mean reference with "
    "sub-pixel parabola peak refinement.\n\n"
    "**2. Smooth-trajectory fit** (polynomial of `smooth_order`) — "
    "noisy per-frame shifts are fitted to a low-order poly in frame "
    "index, so the APPLIED shifts respect the physical continuity "
    "of the drift path. Essential under cryo-EM shot noise.\n\n"
    "**3. Patch (local) motion correction** — set `patch_n ≥ 2` to "
    "enable. After global alignment, each frame is tiled into "
    "`patch_n × patch_n` cells; every cell is CC'd against the "
    "same-position cell of the running mean; the resulting per-patch "
    "trajectory is temporally smoothed (`patch_smooth_order`) and "
    "then bilinearly interpolated to a dense warp field. Global + "
    "local warps compose in a single `map_coordinates` call so the "
    "frame is interpolated only once. `patch_n = 0` disables it "
    "(default = global-only). `search_cap_local` caps outlier local "
    "peaks (default 8 px — local motion is usually small).\n\n"
    "**4. Dose-weighted summation** (optional, Grant & Grigorieff "
    "2015). `dose_weight = on` → frequency-dependent weighted average "
    "where later frames are down-weighted at high spatial frequencies "
    "(critical-dose curve of radiation damage). Needs `apix` (Å/"
    "pixel) and `dose_per_frame` (e/Å²).\n\n"
    "Outputs:\n"
    "  • `aligned_stack` — drift-removed frames (same shape as input)\n"
    "  • `summed`        — final 2D image (weighted or plain mean)\n"
    "  • `shifts_csv`    — SPIDER-style per-frame `dy,dx` (global, smoothed)\n\n"
    "Pair with `data.sim_movie` for a controlled test, or wire a "
    "real multi-page movie via `io.load_stack`.",
    _fn_motion_correct,
))
