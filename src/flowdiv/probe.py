"""Random probe directions for Hutchinson-type estimators."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import torch

ProbeKind = Literal["rademacher", "gaussian"]


class ProbeStream:
    """Reproducible stream of probe directions, generated one at a time.

    Probe ``i`` depends only on ``(seed, i)``, so a run can be resumed or
    replayed without storing the probes. Only one probe lives in memory at
    any time.

    Parameters
    ----------
    shape:
        Shape of a single probe, identical to the latent shape (B, C, ...).
    kind:
        ``"rademacher"`` (entries +-1, lowest variance for trace estimation)
        or ``"gaussian"``.
    seed:
        Base seed.
    device, dtype:
        Where and in which precision the probes are created.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        kind: ProbeKind = "rademacher",
        seed: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if kind not in ("rademacher", "gaussian"):
            raise ValueError(f"unknown probe kind: {kind!r}")
        self.shape = tuple(shape)
        self.kind: ProbeKind = kind
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype

    def get(self, index: int) -> torch.Tensor:
        """Return probe number ``index``."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed * 1_000_003 + int(index))
        if self.kind == "rademacher":
            bits = torch.randint(0, 2, self.shape, generator=gen, dtype=torch.int8)
            probe = bits.to(torch.float32).mul_(2.0).sub_(1.0)
        else:
            probe = torch.randn(self.shape, generator=gen, dtype=torch.float32)
        return probe.to(device=self.device, dtype=self.dtype)

    def __iter__(self) -> Iterator[torch.Tensor]:
        index = 0
        while True:
            yield self.get(index)
            index += 1
