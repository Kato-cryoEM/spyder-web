"""Built-in node — data.noise (Noise · generate / apply) — Data.

A single node that covers two SPIDER commands at once:

  * SPIDER **MK** — generate a pure noise image (no input wired).
  * SPIDER **AN / NO** — add noise to an existing image (input wired).

Behaviour is decided by whether the optional `image` input is wired:

  input wired → output = image + noise  (same shape and dtype as input;
                                         per-frame for stacks / volumes)
  input empty → output = pure noise      (uses `nx` / `ny` params for shape)

Distributions:
  * `gauss`   — normal(mean, sigma)
  * `uniform` — U[mean-sigma, mean+sigma]  (sigma = half-width)
  * `poisson` — poisson sampling with lam = max(input, 0) (image wired)
                or lam = `lam` constant (generator mode). Returns the
                difference (sample − lam) so the output is zero-mean
                shot noise, suitable for 'add shot noise to counts'
                workflows.

Deterministic `seed` so a graph re-runs identically.
"""

from __future__ import annotations

import numpy as np

from backend.plugin_api import register, N, Param, d


def _noise_field(shape: tuple[int, ...], kind: str, sigma: float,
                 mean: float, lam: float, rng: np.random.Generator,
                 base: np.ndarray | None) -> np.ndarray:
    """Generate noise matching `shape`. `base` is used when kind=poisson
    and an image is wired (shot noise follows the signal)."""
    k = kind.lower().strip()
    if k == "gauss":
        return rng.normal(loc=mean, scale=max(0.0, sigma), size=shape).astype(np.float32)
    if k == "uniform":
        half = max(0.0, sigma)
        return rng.uniform(mean - half, mean + half, size=shape).astype(np.float32)
    if k == "poisson":
        # Shot noise around the signal: sample ~ Poisson(lam_eff), return
        # sample − lam_eff so the output is zero-mean noise with variance
        # = lam_eff (the Poisson variance). Caller adds this to `base`.
        lam_eff = (np.clip(base, 0.0, None) if base is not None
                   else np.full(shape, max(0.0, lam), dtype=np.float32))
        samples = rng.poisson(lam_eff).astype(np.float32)
        return (samples - lam_eff).astype(np.float32)
    raise ValueError(f"unknown noise kind {kind!r} "
                     "(use gauss / uniform / poisson)")


def _fn_noise(image=None, kind: str = "gauss",
              sigma: float = 0.1, mean: float = 0.0,
              lam: float = 1.0,
              nx: int = 128, ny: int = 128,
              seed: int = 0):
    rng = np.random.default_rng(int(seed))
    if image is None:
        # Generator mode (= SPIDER MK): pure noise image of size (ny, nx).
        shape = (int(ny), int(nx))
        n = _noise_field(shape, kind, float(sigma), float(mean),
                         float(lam), rng, None)
        return {"image": d(n)}
    # Apply mode (= SPIDER AN): add noise to the existing image.
    base = np.asarray(image, dtype=np.float32)
    n = _noise_field(base.shape, kind, float(sigma), float(mean),
                     float(lam), rng, base if kind == "poisson" else None)
    return {"image": d((base + n).astype(np.float32))}


register(N(
    "data.noise", "Noise · generate / apply", "Data",
    # The `image` input is optional — when empty we're in generator mode
    # (SPIDER MK), otherwise we're adding noise to the input (SPIDER AN).
    [("image", "image", True)],  # Port(name, kind, optional=True)
    "image:image",
    [
        Param("kind", "select", "gauss", ["gauss", "uniform", "poisson"]),
        Param("sigma", "float", 0.1, min=0.0, max=1e6, step=0.01),
        Param("mean",  "float", 0.0, min=-1e6, max=1e6, step=0.01),
        Param("lam",   "float", 1.0, min=0.0, max=1e9, step=0.1),
        Param("nx",    "int",   128, min=1, max=16384),
        Param("ny",    "int",   128, min=1, max=16384),
        Param("seed",  "int",   0, min=0, max=2_000_000_000),
    ],
    "Generate or apply noise.\n\n"
    "**Generator mode** (no `image` wired): emits a pure (ny, nx) noise "
    "image — SPIDER's `MK`.\n\n"
    "**Apply mode** (`image` wired): adds noise to every pixel of the "
    "input — SPIDER's `AN` / `NO`. Works transparently on 2D, stacks, "
    "and volumes (one independent sample per voxel).\n\n"
    "Distributions:\n"
    "  • `gauss`   — N(mean, sigma)\n"
    "  • `uniform` — U(mean − sigma, mean + sigma)\n"
    "  • `poisson` — zero-mean shot noise. Apply mode uses λ = max(input, "
    "0) per pixel (Poisson variance = signal, appropriate for counts "
    "data). Generator mode uses λ = `lam` as a constant everywhere.\n\n"
    "`seed` makes a graph re-run deterministic (different seeds → "
    "different realisations).",
    _fn_noise,
))
