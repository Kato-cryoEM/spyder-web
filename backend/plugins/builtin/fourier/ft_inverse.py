"""Built-in node — ft.inverse (Inverse FFT, 2D/3D) — Fourier.

Unified inverse FFT with a single ``fourier`` input. The engine chooses
the output port from the wired payload's ``ndim``:

- 2D complex (or per-frame 2D stack) → ``image`` output (2D IFT).
- 3D complex (cube-shaped) → ``volume`` output (3D IFT).

Pair with ``ft.forward`` for lossless round-trips.
"""

from __future__ import annotations

from backend.plugin_api import register, N, Param
from backend.nodes import (_fn_ift)


register(N(
    "ft.inverse", "Inverse FFT", "Fourier",
    "fourier:fourier",
    # Two outputs are declared so downstream wiring stays statically typed
    # (image vs volume are different kinds). Only the one matching the
    # input's dimensionality is populated per run.
    "image:image,volume:volume",
    [
        Param("ny", "int", 0, min=0, max=8192),
        Param("nx", "int", 0, min=0, max=8192),
    ],
    "Inverse FFT, matching `ft.forward`. The single `fourier` input "
    "accepts either a 2D FT or a 3D FT; the node routes the result to:\n\n"
    "- `image` output for a 2D input (2D IFT on the last two axes; "
    "`ny`/`nx` can force the output shape if the FT was cropped / padded, "
    "0 = auto-infer).\n"
    "- `volume` output for a cube-shaped 3D input (full 3D IFT).\n\n"
    "Pair with `ft.forward` for lossless round-trips.",
    _fn_ift, manual="FT"))
