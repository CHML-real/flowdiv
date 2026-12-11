from __future__ import annotations

import pytest
import torch


@pytest.fixture
def linear_denoiser():
    """f(x) = A x per sample, with a known Jacobian A (D x D)."""

    def make(shape: tuple[int, ...], seed: int = 0, scale: float = 0.3):
        gen = torch.Generator().manual_seed(seed)
        d = 1
        for s in shape[1:]:
            d *= s
        a = torch.randn(d, d, generator=gen, dtype=torch.float64) * scale / d**0.5
        a += torch.eye(d, dtype=torch.float64) * 0.5

        def f(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            flat = x.reshape(x.shape[0], -1).to(torch.float64)
            return (flat @ a.T).reshape(x.shape).to(x.dtype)

        return f, a

    return make
