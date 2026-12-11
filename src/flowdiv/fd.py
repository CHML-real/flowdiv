"""Finite-difference Jacobian-vector products (forward passes only)."""

from __future__ import annotations

from collections.abc import Callable

import torch

Denoiser = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""A callable ``f(x, sigma) -> x0_hat`` with ``x`` of shape (B, C, ...)
and ``sigma`` of shape (B,)."""


def _batch_view(v: torch.Tensor, ndim: int) -> torch.Tensor:
    return v.reshape(v.shape[0], *([1] * (ndim - 1)))


def step_size(x: torch.Tensor, eta: float = 1e-2, floor: float = 1e-6) -> torch.Tensor:
    """Per-sample finite-difference step ``h = eta * rms(x)``.

    Returns a tensor of shape (B,) in float32.
    """
    if eta <= 0:
        raise ValueError("eta must be positive")
    flat = x.detach().to(torch.float32).reshape(x.shape[0], -1)
    rms = flat.pow(2).mean(dim=1).sqrt()
    return (eta * rms).clamp_min(floor)


@torch.no_grad()
def fd_jvp(
    f: Denoiser,
    x: torch.Tensor,
    sigma: torch.Tensor,
    probe: torch.Tensor,
    h: torch.Tensor,
    fx: torch.Tensor | None = None,
    central: bool = False,
) -> torch.Tensor:
    """Approximate ``J @ probe`` where ``J = d f(x, sigma) / d x``.

    Forward difference: ``(f(x + h p) - f(x)) / h`` (one extra forward pass,
    ``fx`` is reused when given). Central difference:
    ``(f(x + h p) - f(x - h p)) / (2 h)`` (two extra forward passes).

    The perturbation is applied in the model's dtype; the difference is taken
    in float32 so that bf16/fp8 rounding does not dominate the signal.
    ``sigma`` is never modified.

    Returns a float32 tensor with the shape of ``x``.
    """
    if h.ndim != 1 or h.shape[0] != x.shape[0]:
        raise ValueError("h must have shape (B,)")
    hb = _batch_view(h.to(device=x.device, dtype=torch.float32), x.ndim)
    step = (hb * probe.to(device=x.device, dtype=torch.float32)).to(x.dtype)

    f_plus = f(x + step, sigma).to(torch.float32)
    if central:
        f_minus = f(x - step, sigma).to(torch.float32)
        return (f_plus - f_minus) / (2.0 * hb)
    if fx is None:
        fx = f(x, sigma)
    return (f_plus - fx.to(torch.float32)) / hb


@torch.no_grad()
def fd_jvp_pair(
    f: Denoiser,
    x: torch.Tensor,
    sigma: torch.Tensor,
    probe: torch.Tensor,
    h: torch.Tensor,
    fx: torch.Tensor | None = None,
    central: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two estimates of ``J @ probe`` from disjoint evaluation points.

    Forward mode: ``d1 = (f(x + h p) - f(x)) / h`` and
    ``d2 = (f(x + 2h p) - f(x - h p)) / (3h)`` (three passes, ``fx`` reused).
    Central mode: ``d1 = (f(x + h p) - f(x - h p)) / (2h)`` and
    ``d2 = (f(x + 2h p) - f(x - 2h p)) / (4h)`` (four passes).

    Low-precision models add a rough, input-dependent error to every output.
    It is (close to) independent between the two estimates, so
    ``E[d1 * d2] = |J p|^2 + O(h)`` while ``E[d1 * d1]`` carries an extra
    ``|error|^2 / h^2`` term. ``sigma`` is never modified.
    """
    if h.ndim != 1 or h.shape[0] != x.shape[0]:
        raise ValueError("h must have shape (B,)")
    hb = _batch_view(h.to(device=x.device, dtype=torch.float32), x.ndim)
    p32 = probe.to(device=x.device, dtype=torch.float32)

    def at(k: float) -> torch.Tensor:
        return f(x + (k * hb * p32).to(x.dtype), sigma).to(torch.float32)

    if central:
        d1 = (at(1.0) - at(-1.0)) / (2.0 * hb)
        d2 = (at(2.0) - at(-2.0)) / (4.0 * hb)
        return d1, d2
    if fx is None:
        fx = f(x, sigma)
    d1 = (at(1.0) - fx.to(torch.float32)) / hb
    d2 = (at(2.0) - at(-1.0)) / (3.0 * hb)
    return d1, d2
