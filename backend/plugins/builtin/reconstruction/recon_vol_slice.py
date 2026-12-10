"""Built-in node — recon.vol_slice (Volume slice) — category: Reconstruction.

Pull a single 2D plane out of a 3D volume. ``index = -1`` means "the geometric
centre" (``N // 2``). ``tilt_deg`` rotates the slice plane away from
axis-aligned (around a secondary axis — ``x̂`` for axis='z'/'y', ``ŷ`` for 'x').
Useful for inspecting density maps slice-by-slice and for staging the input
of a Fourier-slice demonstration (compare ``recon.central_slice`` for its
k-space cousin).
"""

from __future__ import annotations

import numpy as np

from backend.plugin_api import register, N, d


def _trilinear(vol: np.ndarray, z: np.ndarray, y: np.ndarray, x: np.ndarray
                ) -> np.ndarray:
    """Trilinear interpolation of a 3D real array; OOB → 0."""
    nz, ny, nx = vol.shape
    z0 = np.floor(z).astype(np.int32); z1 = z0 + 1
    y0 = np.floor(y).astype(np.int32); y1 = y0 + 1
    x0 = np.floor(x).astype(np.int32); x1 = x0 + 1
    fz = z - z0; fy = y - y0; fx = x - x0
    inside = ((z >= 0) & (y >= 0) & (x >= 0)
              & (z <= nz - 1) & (y <= ny - 1) & (x <= nx - 1))
    z0 = np.clip(z0, 0, nz - 1); z1 = np.clip(z1, 0, nz - 1)
    y0 = np.clip(y0, 0, ny - 1); y1 = np.clip(y1, 0, ny - 1)
    x0 = np.clip(x0, 0, nx - 1); x1 = np.clip(x1, 0, nx - 1)
    v000 = vol[z0, y0, x0]; v001 = vol[z0, y0, x1]
    v010 = vol[z0, y1, x0]; v011 = vol[z0, y1, x1]
    v100 = vol[z1, y0, x0]; v101 = vol[z1, y0, x1]
    v110 = vol[z1, y1, x0]; v111 = vol[z1, y1, x1]
    val = ((1 - fz) * ((1 - fy) * ((1 - fx) * v000 + fx * v001)
                       + fy * ((1 - fx) * v010 + fx * v011))
           + fz * ((1 - fy) * ((1 - fx) * v100 + fx * v101)
                   + fy * ((1 - fx) * v110 + fx * v111)))
    return np.where(inside, val, 0.0).astype(np.float32)


def _fn_vol_slice(volume, axis: str = "z", index: int = -1,
                  tilt_deg: float = 0.0):
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {vol.shape}")
    nz, ny, nx = vol.shape

    # Fast axis-aligned path when tilt is effectively zero — no interpolation.
    if abs(float(tilt_deg)) < 1e-9:
        if axis == "z":
            n = nz; sl = lambda i: vol[i, :, :]
        elif axis == "y":
            n = ny; sl = lambda i: vol[:, i, :]
        elif axis == "x":
            n = nx; sl = lambda i: vol[:, :, i]
        else:
            raise ValueError(f"axis must be 'z' / 'y' / 'x', got {axis!r}")
        i = int(index)
        if i < 0:
            i = n // 2
        i = max(0, min(n - 1, i))
        return {"image": d(sl(i).astype(np.float32))}

    # Tilted path: trilinear sampling of an oblique plane. The slice passes
    # through the OFFSET position dictated by `index` along the primary axis
    # — so tilt rotates the plane around a secondary axis of the slice, not
    # around the volume centre. index = -1 means the central plane.
    theta = float(np.deg2rad(float(tilt_deg)))
    c, s = float(np.cos(theta)), float(np.sin(theta))
    if axis == "z":
        out_h, out_w = ny, nx
        n_prim = nz
        u_row = np.array([-s, c, 0.0])  # dz,dy,dx
        u_col = np.array([0.0, 0.0, 1.0])
    elif axis == "y":
        out_h, out_w = nz, nx
        n_prim = ny
        u_row = np.array([c, -s, 0.0])
        u_col = np.array([0.0, 0.0, 1.0])
    elif axis == "x":
        out_h, out_w = nz, ny
        n_prim = nx
        u_row = np.array([c, 0.0, -s])
        u_col = np.array([0.0, 1.0, 0.0])
    else:
        raise ValueError(f"axis must be 'z' / 'y' / 'x', got {axis!r}")

    i_prim = int(index)
    if i_prim < 0:
        i_prim = n_prim // 2
    i_prim = max(0, min(n_prim - 1, i_prim))
    cz, cy, cx = (nz - 1) / 2.0, (ny - 1) / 2.0, (nx - 1) / 2.0
    # Centre of the slice sits at (i_prim) along the primary axis, and at
    # the volume centre for the two secondary axes.
    if axis == "z":
        origin = np.array([i_prim, cy, cx], dtype=np.float32)
    elif axis == "y":
        origin = np.array([cz, i_prim, cx], dtype=np.float32)
    else:
        origin = np.array([cz, cy, i_prim], dtype=np.float32)
    i, j = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    i -= (out_h - 1) / 2.0
    j -= (out_w - 1) / 2.0
    dz = origin[0] + i * u_row[0] + j * u_col[0]
    dy = origin[1] + i * u_row[1] + j * u_col[1]
    dx = origin[2] + i * u_row[2] + j * u_col[2]
    return {"image": d(_trilinear(vol, dz, dy, dx))}


register(N(
    "recon.vol_slice", "Volume slice", "Reconstruction",
    "volume:volume", "image:image",
    [
        ("axis", "select", "z", ["z", "y", "x"]),
        ("index", "int", -1, None, -1, 10000),
        ("tilt_deg", "float", 0.0, None, -180.0, 180.0),
    ],
    "Extract one 2D plane from a 3D volume. `index = -1` picks the centre "
    "slice (N // 2); otherwise the given integer indexes into the chosen "
    "axis. `tilt_deg` tilts the slice plane away from axis-aligned by "
    "rotating its normal around a secondary axis (x̂ for axis='z'/'y', ŷ "
    "for 'x'). Tilt=0 is the fast axis-aligned path; non-zero uses "
    "trilinear interpolation. The Inspector shows a live diagram of the "
    "slice position / orientation below this description.",
    _fn_vol_slice,
))
