"""Streaming mean / variance (Welford) for tensors of any shape."""

from __future__ import annotations

import torch


class RunningStat:
    """Element-wise running mean and unbiased variance.

    Each ``update`` adds one sample (a tensor of fixed shape). Memory is
    three tensors of that shape, independent of the number of samples.
    """

    def __init__(self) -> None:
        self.n = 0
        self._mean: torch.Tensor | None = None
        self._m2: torch.Tensor | None = None

    def update(self, value: torch.Tensor) -> None:
        v = value.detach().to(torch.float64)
        self.n += 1
        if self._mean is None or self._m2 is None:
            self._mean = v.clone()
            self._m2 = torch.zeros_like(v)
            return
        delta = v - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (v - self._mean)

    @property
    def mean(self) -> torch.Tensor:
        if self._mean is None:
            raise RuntimeError("no samples")
        return self._mean

    @property
    def var(self) -> torch.Tensor:
        """Unbiased sample variance (zero when n < 2)."""
        if self._m2 is None:
            raise RuntimeError("no samples")
        if self.n < 2:
            return torch.zeros_like(self._m2)
        return self._m2 / (self.n - 1)

    @property
    def sem(self) -> torch.Tensor:
        """Standard error of the mean, undefined (NaN) for one sample."""
        if self.n == 1:
            return torch.full_like(self.mean, float("nan"))
        return (self.var / self.n).sqrt()

    def relative_sem(self, eps: float = 1e-12) -> torch.Tensor:
        """``sem / |mean|``, used for early stopping."""
        return self.sem / self.mean.abs().clamp_min(eps)
