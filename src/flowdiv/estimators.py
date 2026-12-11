"""Hutchinson-type estimators built on finite-difference JVPs.

One call to :func:`estimate` runs a single probe loop and accumulates three
quantities at once (see docs/dev/formulas.md):

* P2 sensitivity: ``E ||J e||^2 = ||J||_F^2`` and its per-voxel map
  ``E (J e)_i^2 = sum_j J_ij^2`` (row norms), pooled over channels/space.
* P3 trace: ``E e^T J e = Tr J``.
* diagonal: ``E e * (J e) = diag J`` (input to the Tweedie posterior variance).

Every quantity comes with its standard error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F

from flowdiv.fd import Denoiser, fd_jvp, fd_jvp_pair, step_size
from flowdiv.probe import ProbeKind, ProbeStream
from flowdiv.stats import RunningStat

_ALL = ("sensitivity", "trace", "diag")

SensitivityMethod = Literal["cross", "naive"]


def pool_map(v: torch.Tensor, pool: int) -> torch.Tensor:
    """Sum over channels, then average-pool the last two (spatial) axes.

    ``v`` has shape (B, C, *S) with ``len(S) >= 2``. The result has shape
    (B, *S[:-2], ceil(H / pool), ceil(W / pool)).
    """
    if v.ndim < 4:
        raise ValueError("expected (B, C, ..., H, W)")
    m = v.sum(dim=1)
    if pool <= 1:
        return m
    lead = m.shape[:-2]
    h, w = m.shape[-2:]
    flat = m.reshape(-1, 1, h, w)
    pooled = F.avg_pool2d(flat, kernel_size=pool, stride=pool, ceil_mode=True)
    return pooled.reshape(*lead, *pooled.shape[-2:])


@dataclass
class Estimate:
    """Result of one measurement at a fixed (x, sigma).

    With one probe, standard error tensors contain NaN because sampling
    variance cannot be estimated.
    """

    sigma: torch.Tensor
    h: torch.Tensor
    n_probes: int
    dim: int
    pool: int
    sensitivity_total: torch.Tensor | None = None
    sensitivity_total_sem: torch.Tensor | None = None
    sensitivity_map: torch.Tensor | None = None
    sensitivity_map_sem: torch.Tensor | None = None
    #: plain ``|d1|^2`` estimate, kept for comparison when the cross method runs
    sensitivity_naive_total: torch.Tensor | None = None
    sensitivity_naive_total_sem: torch.Tensor | None = None
    trace: torch.Tensor | None = None
    trace_sem: torch.Tensor | None = None
    diag: torch.Tensor | None = None
    diag_sem: torch.Tensor | None = None
    stopped_early: bool = False
    meta: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        """Plain-Python values for JSON, with null for undefined standard errors."""
        out: dict[str, object] = {
            "sigma": self.sigma.tolist(),
            "h": self.h.tolist(),
            "n_probes": self.n_probes,
            "dim": self.dim,
            "stopped_early": self.stopped_early,
        }
        for name in (
            "sensitivity_total",
            "sensitivity_total_sem",
            "sensitivity_naive_total",
            "sensitivity_naive_total_sem",
            "trace",
            "trace_sem",
        ):
            value = getattr(self, name)
            if value is not None:
                out[name] = (
                    [None] * value.numel()
                    if self.n_probes == 1 and name.endswith("_sem")
                    else value.tolist()
                )
        out.update(self.meta)
        return out


@torch.no_grad()
def estimate(
    f: Denoiser,
    x: torch.Tensor,
    sigma: torch.Tensor,
    num_probes: int = 8,
    *,
    quantities: tuple[str, ...] = _ALL,
    eta: float = 1e-2,
    central: bool = False,
    kind: ProbeKind = "rademacher",
    seed: int = 0,
    pool: int = 4,
    tol: float | None = None,
    min_probes: int = 4,
    fx: torch.Tensor | None = None,
    sensitivity_method: SensitivityMethod = "cross",
) -> Estimate:
    """Run one probe loop at ``(x, sigma)`` and return an :class:`Estimate`.

    Parameters
    ----------
    f:
        Denoiser ``f(x, sigma) -> x0_hat``. Called ``num_probes`` extra times
        (twice as many with ``central=True``), plus once if ``fx`` is None.
    x, sigma:
        Latent (B, C, ...) and noise level (B,). ``sigma`` is passed through
        unchanged; it must be a value the sampler itself uses.
    num_probes:
        Maximum number of probes.
    quantities:
        Subset of ``("sensitivity", "trace", "diag")``.
    eta:
        Relative finite-difference step, ``h = eta * rms(x)``.
    tol:
        If set, stop once the relative standard error of the primary scalar
        (trace if requested, else total sensitivity) is below ``tol`` for every
        batch item, after at least ``min_probes`` probes.
    fx:
        Already computed ``f(x, sigma)`` (e.g. from the sampler) to save one
        forward pass.
    sensitivity_method:
        ``"cross"`` (default) multiplies two finite differences taken at
        disjoint points, which cancels the rounding noise of bf16/fp8 models;
        it costs two extra passes per probe when sensitivity is requested.
        ``"naive"`` squares one difference: cheaper, but biased upward by
        ``|noise|^2 / h^2`` on low-precision models.
    """
    if sensitivity_method not in ("cross", "naive"):
        raise ValueError("sensitivity_method must be 'cross' or 'naive'")
    unknown = set(quantities) - set(_ALL)
    if unknown:
        raise ValueError(f"unknown quantities: {sorted(unknown)}")
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")
    if sigma.ndim != 1 or sigma.shape[0] != x.shape[0]:
        raise ValueError("sigma must have shape (B,)")

    want = set(quantities)
    h = step_size(x, eta)
    if fx is None and not central:
        fx = f(x, sigma)

    stream = ProbeStream(tuple(x.shape), kind=kind, seed=seed, device=x.device)
    st_trace = RunningStat()
    st_sens_total = RunningStat()
    st_sens_map = RunningStat()
    st_diag = RunningStat()
    st_sens_naive = RunningStat()
    cross = "sensitivity" in want and sensitivity_method == "cross"

    batch = x.shape[0]
    stopped_early = False
    n = 0
    for i in range(num_probes):
        e = stream.get(i)
        if cross:
            jv, jv2 = fd_jvp_pair(f, x, sigma, e, h, fx=fx, central=central)
        else:
            jv = fd_jvp(f, x, sigma, e, h, fx=fx, central=central)
        if "trace" in want:
            st_trace.update((e * jv).reshape(batch, -1).sum(dim=1))
        if "sensitivity" in want:
            naive = jv.pow(2)
            sq = jv * jv2 if cross else naive
            if cross:
                st_sens_naive.update(naive.reshape(batch, -1).sum(dim=1))
            st_sens_total.update(sq.reshape(batch, -1).sum(dim=1))
            st_sens_map.update(pool_map(sq, pool))
        if "diag" in want:
            st_diag.update(e * jv)
        n = i + 1

        if tol is not None and n >= max(min_probes, 2) and n < num_probes:
            primary = st_trace if "trace" in want else st_sens_total
            if primary.n >= 2 and bool((primary.relative_sem() < tol).all()):
                stopped_early = True
                break

    out = Estimate(
        sigma=sigma.detach().to(torch.float32).cpu(),
        h=h.cpu(),
        n_probes=n,
        dim=int(x[0].numel()),
        pool=pool,
        stopped_early=stopped_early,
        meta={
            "eta": eta,
            "central": central,
            "kind": kind,
            "seed": seed,
            "sensitivity_method": sensitivity_method if "sensitivity" in want else None,
        },
    )
    if "trace" in want:
        out.trace = st_trace.mean.float()
        out.trace_sem = st_trace.sem.float()
    if "sensitivity" in want:
        out.sensitivity_total = st_sens_total.mean.float()
        out.sensitivity_total_sem = st_sens_total.sem.float()
        out.sensitivity_map = st_sens_map.mean.float()
        out.sensitivity_map_sem = st_sens_map.sem.float()
        if cross:
            out.sensitivity_naive_total = st_sens_naive.mean.float()
            out.sensitivity_naive_total_sem = st_sens_naive.sem.float()
    if "diag" in want:
        out.diag = st_diag.mean.float()
        out.diag_sem = st_diag.sem.float()
    return out
