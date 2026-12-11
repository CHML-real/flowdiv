"""Relations between the denoiser, the flow velocity and the posterior.

Convention (ComfyUI): x_sigma = (1 - sigma) * x0 + sigma * noise,
sigma = 1 is pure noise, sigma = 0 is data.
"""

from __future__ import annotations

import warnings

import torch

from flowdiv.gating import ModelProfile, Quantity, require

SIGMA_RANGE = (0.3, 0.8)
"""Recommended measurement range for posterior quantities: the factor
sigma^2 / (1 - sigma) explodes near 1 and vanishes near 0."""


def _bview(v: torch.Tensor, ndim: int) -> torch.Tensor:
    return v.reshape(v.shape[0], *([1] * (ndim - 1)))


def velocity(
    x: torch.Tensor, x0_hat: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Flow velocity pointing towards the data: ``u = (x0_hat - x) / sigma``."""
    s = _bview(sigma.to(torch.float32), x.ndim)
    return (x0_hat.to(torch.float32) - x.to(torch.float32)) / s


def divergence(trace_j: torch.Tensor, sigma: torch.Tensor, dim: int) -> torch.Tensor:
    """``div u = (Tr J - D) / sigma`` with ``J = d x0_hat / d x``.

    For distilled models this is the volume change rate of the learned map,
    not of a probability flow.
    """
    return (trace_j.to(torch.float32) - float(dim)) / sigma.to(torch.float32)


def posterior_variance(
    diag_j: torch.Tensor,
    sigma: torch.Tensor,
    profile: ModelProfile | None = None,
    sigma_range: tuple[float, float] = SIGMA_RANGE,
) -> torch.Tensor:
    """Tweedie posterior variance ``Var(x0 | x_sigma) = sigma^2/(1-sigma) diag J``.

    Valid only when the denoiser returns the posterior mean; pass ``profile``
    to have this checked. Values of ``diag_j`` are Monte Carlo estimates and
    may be slightly negative; they are returned unclipped.
    """
    require(profile, Quantity.POSTERIOR_VARIANCE)
    s = sigma.to(torch.float32)
    if bool((s >= 1.0).any()) or bool((s <= 0.0).any()):
        raise ValueError("sigma must lie in (0, 1)")
    lo, hi = sigma_range
    if bool((s < lo).any()) or bool((s > hi).any()):
        warnings.warn(
            f"sigma outside the recommended range {sigma_range}; the factor "
            "sigma^2/(1-sigma) makes the estimate unreliable there",
            stacklevel=2,
        )
    factor = _bview(s.pow(2) / (1.0 - s), diag_j.ndim)
    return factor * diag_j.to(torch.float32)
