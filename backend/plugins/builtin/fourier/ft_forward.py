"""Built-in node — ft.forward (Forward FFT, 2D/3D) — Fourier.

Unified forward FFT. Dimensionality follows the input automatically:
2D image → 2D FFT (emitted on the ``fourier`` port); 3D volume → full 3D
FFT (emitted on the ``fourier3d`` port). No dropdown — the node decides
from the input shape so a user can't wire a 3D volume in and silently get
per-frame 2D FFTs (or vice versa).
"""

from __future__ import annotations

from backend.plugin_api import register, N, Port
from backend.nodes import (_fn_ft)


register(N(
    "ft.forward", "Forward FFT", "Fourier",
    "image:image",
    [
        # Both outputs always visible; only the one matching input ndim is
        # populated per run. Keeping both as declared ports preserves the
        # separate port *kinds* ("fourier" vs "fourier3d") so downstream
        # type-checking still catches a 3D-FT wired into a 2D-only consumer.
        Port("fourier",   "fourier"),
        Port("fourier3d", "fourier3d"),
    ],
    [],
    "Forward FFT with DC pre-shifted to the geometric centre. The node "
    "matches its output dimensionality to the input shape:\n\n"
    "- **2D input** → 2D FFT on the `fourier` port.\n"
    "- **3D input** → full 3D FFT on the `fourier3d` port.\n\n"
    "Wire from whichever output matches your input's dimensionality — the "
    "other output is left empty. `ft.inverse` applies the matching convention "
    "so `ft.forward` → `ft.inverse` is identity.",
    _fn_ft, manual="FT"))
