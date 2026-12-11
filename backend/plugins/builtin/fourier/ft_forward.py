"""Built-in node — ft.forward (Forward FFT, 2D/3D) — Fourier.

Unified forward FFT with a single output port. Dimensionality follows
the input automatically: 2D image → 2D FFT, 3D volume → 3D FFT. The same
``fourier`` port carries either; downstream nodes (``ft.amplitude``,
``ft.inverse`` etc.) inspect ``ndim`` at runtime so the user never picks
a 2D-vs-3D variant by hand.
"""

from __future__ import annotations

from backend.plugin_api import register, N
from backend.nodes import (_fn_ft)


register(N(
    "ft.forward", "Forward FFT", "Fourier",
    "image:image",
    "fourier:fourier",
    [],
    "Forward FFT with DC pre-shifted to the geometric centre.\n\n"
    "The single `fourier` output carries either a 2D FT (2D input) or a "
    "full 3D FT (3D input) — no dimensionality dropdown. Downstream "
    "nodes (`ft.amplitude`, `ft.phase`, `ft.inverse`, …) handle both "
    "shapes; `ft.inverse` emits to the matching real-space port "
    "(`image` for 2D input, `volume` for 3D input).",
    _fn_ft, manual="FT"))
