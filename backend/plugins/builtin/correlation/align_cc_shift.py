"""Built-in node — align.cc_shift (Translational shift from CC) — Correlation.

A single-node CC → shift estimator. Takes two 2-D images, computes
the cross-correlation, and returns the (dy, dx) offset that aligns
`b` to `a` (i.e. `ndi.shift(b, (-dy, -dx))` ≈ `a`).

Equivalent to `align.cc` + `align.peaks` wired together, but uses
direct argmax + sub-pixel parabola refinement (matching the internal
`_xcorr_peak` of motion.correct) so it stays robust when the CC peak
straddles two adjacent pixels — a case where strict-local-max tests
can miss the main peak.

Use this in motion-correction challenges to avoid wiring CC + peaks +
sign-flip + shift in four separate nodes when the `.dy` / `.dx` output
is all you need.
"""

from __future__ import annotations

import numpy as np

from backend.plugin_api import register, N


def _cc_peak(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Sub-pixel CC peak between two 2-D images.

    Returns (dy, dx, peak_value) where (dy, dx) is the shift of `b`
    relative to `a` — i.e. shifting `b` by (-dy, -dx) aligns it to `a`.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    aa = a - float(a.mean())
    bb = b - float(b.mean())
    Fa = np.fft.rfftn(aa)
    Fb = np.fft.rfftn(bb)
    cc = np.fft.irfftn(Fa * np.conj(Fb), s=a.shape).real
    cc = np.fft.fftshift(cc)
    cy, cx = cc.shape[0] // 2, cc.shape[1] // 2
    k = int(np.argmax(cc))
    py, px = divmod(k, cc.shape[1])
    peak = float(cc[py, px])
    def _para(f_m, f_0, f_p):
        d = (f_m - f_p)
        denom = 2.0 * (f_m - 2.0 * f_0 + f_p)
        return 0.0 if abs(denom) < 1e-12 else d / denom
    sy = sx = 0.0
    if 0 < py < cc.shape[0] - 1:
        sy = _para(cc[py - 1, px], cc[py, px], cc[py + 1, px])
    if 0 < px < cc.shape[1] - 1:
        sx = _para(cc[py, px - 1], cc[py, px], cc[py, px + 1])
    return float((py + sy) - cy), float((px + sx) - cx), peak


def _fn_cc_shift(a, b):
    dy, dx, pk = _cc_peak(a, b)
    return {"dy": dy, "dx": dx, "peak": pk}


register(N(
    "align.cc_shift", "Translational shift (from CC)", "Correlation",
    "a:image,b:image",
    "dy:scalar,dx:scalar,peak:scalar",
    [],
    "Direct CC-based translational shift estimator. Returns the "
    "(dy, dx) offset of `b` relative to `a` with sub-pixel parabola "
    "refinement; `ndi.shift(b, (-dy, -dx))` aligns b onto a. Robust "
    "when the peak straddles two adjacent pixels (where strict "
    "local-max + find-peaks tie-break can miss the global peak). "
    "One-shot alternative to `align.cc → align.peaks` for motion "
    "correction / per-frame alignment loops.",
    _fn_cc_shift,
))
