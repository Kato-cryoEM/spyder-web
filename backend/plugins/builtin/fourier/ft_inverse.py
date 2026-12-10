"""Built-in node — ft.inverse (Inverse FFT, 2D/3D) — Fourier.

Unified inverse FFT. Dimensionality follows whichever input is wired:
``fourier3d`` → 3D IFT emitting on the ``volume`` output; ``fourier`` →
2D IFT emitting on the ``image`` output. No dropdown — the node decides
from the input kind so ``ft.forward`` → ``ft.inverse`` round-trips
cleanly regardless of 2D vs 3D data.
"""

from __future__ import annotations

from backend.plugin_api import register, N, Param, Port
from backend.nodes import (_fn_ift)


register(N(
    "ft.inverse", "Inverse FFT", "Fourier",
    # Both inputs declared optional; the engine uses whichever is wired.
    [
        Port("fourier",   "fourier",   optional=True),
        Port("fourier3d", "fourier3d", optional=True),
    ],
    # Both outputs always visible; only the one matching the wired input
    # is populated per run (image for 2D input, volume for 3D input).
    [
        Port("image",  "image"),
        Port("volume", "volume"),
    ],
    [
        Param("ny", "int", 0, min=0, max=8192),
        Param("nx", "int", 0, min=0, max=8192),
    ],
    "Inverse FFT, matching `ft.forward`. Dimensionality follows the "
    "wired input:\n\n"
    "- **2D input** on `fourier` → 2D IFT emitted on the `image` output. "
    "`ny`/`nx` can force the output shape if the FT was cropped / padded "
    "(0 = auto-infer).\n"
    "- **3D input** on `fourier3d` → 3D IFT emitted on the `volume` output.\n\n"
    "Pair with `ft.forward` for lossless round-trips.",
    _fn_ift, manual="FT"))
