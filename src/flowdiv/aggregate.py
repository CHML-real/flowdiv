"""Reduce maps to per-frame scores and compare runs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

from flowdiv.models import ModelSpec

Reduce = Literal["mean", "max", "quantile"]


def frame_scores(
    score_map: torch.Tensor, reduce: Reduce = "mean", q: float = 0.9
) -> torch.Tensor:
    """Reduce a (B, T, H, W) map to (B, T) per-latent-frame scores."""
    if score_map.ndim != 4:
        raise ValueError("expected (B, T, H, W)")
    flat = score_map.reshape(*score_map.shape[:2], -1).to(torch.float32)
    if reduce == "mean":
        return flat.mean(dim=-1)
    if reduce == "max":
        return flat.amax(dim=-1)
    if reduce == "quantile":
        return torch.quantile(flat, q, dim=-1)
    raise ValueError(f"unknown reduce: {reduce!r}")


def expand_frames(scores: torch.Tensor, spec: ModelSpec) -> torch.Tensor:
    """Spread (B, T_latent) scores over the video frames they cover -> (B, F)."""
    if scores.ndim != 2:
        raise ValueError("expected (B, T)")
    slices = spec.frame_slices(scores.shape[1])
    total = slices[-1][1]
    out = scores.new_empty(scores.shape[0], total)
    for t, (a, b) in enumerate(slices):
        out[:, a:b] = scores[:, t : t + 1]
    return out


def rank_seeds(
    scores: Sequence[float] | torch.Tensor, lower_is_better: bool = True
) -> list[int]:
    """Indices of runs ordered from best to worst."""
    values = torch.as_tensor(
        list(scores) if not isinstance(scores, torch.Tensor) else scores
    )
    order = torch.argsort(values, descending=not lower_is_better)
    return [int(i) for i in order]
