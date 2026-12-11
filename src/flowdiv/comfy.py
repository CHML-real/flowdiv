"""Non-invasive instrumentation of ComfyUI sampler functions.

This module does not import ComfyUI. It wraps a k-diffusion style sampler
function ``fn(model, x, sigmas, extra_args=None, callback=None, disable=None,
**opts)`` so that, at selected model calls, :func:`flowdiv.estimate` is run
with ``f = lambda x, s: model(x, s, **extra_args)``.

The sampler trajectory is not changed: the returned denoised output is the
unperturbed one, probe randomness uses its own generator, and no new sigma is
ever evaluated (probes reuse the sigma of the call being measured).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from flowdiv.estimators import Estimate, estimate


@dataclass
class ProbeConfig:
    """When and how to measure during sampling.

    sigma_min, sigma_max:
        Only model calls with ``sigma_min <= sigma <= sigma_max`` are measured.
    max_measurements:
        Stop measuring after this many calls (each measurement costs
        ``num_probes`` extra forward passes per eta value).
    etas:
        One or more relative step sizes. Several values give an h-sweep
        (Phase 0 check that the result is stable in eta).
    """

    sigma_min: float = 0.3
    sigma_max: float = 0.95
    max_measurements: int = 1
    num_probes: int = 8
    etas: tuple[float, ...] = (1e-2,)
    pool: int = 4
    seed: int = 0
    central: bool = False
    tol: float | None = None
    quantities: tuple[str, ...] = ("sensitivity", "trace", "diag")


@dataclass
class Measurement:
    call_index: int
    sigma: float
    eta: float
    result: Estimate


@dataclass
class Recorder:
    """Collects measurements made during one sampling run."""

    config: ProbeConfig
    measurements: list[Measurement] = field(default_factory=list)
    calls: int = 0

    def should_measure(self, sigma: torch.Tensor) -> bool:
        if len(self.measurements) >= self.config.max_measurements * len(
            self.config.etas
        ):
            return False
        s = float(sigma.reshape(-1)[0])
        return self.config.sigma_min <= s <= self.config.sigma_max


def instrument_model(
    model: Callable[..., torch.Tensor], recorder: Recorder
) -> Callable[..., torch.Tensor]:
    """Wrap a ComfyUI-style denoiser ``model(x, sigma, **kw) -> x0_hat``."""

    def wrapped(x: torch.Tensor, sigma: torch.Tensor, **kw: Any) -> torch.Tensor:
        out = model(x, sigma, **kw)
        index = recorder.calls
        recorder.calls += 1
        if recorder.should_measure(sigma):
            cfg = recorder.config
            s = sigma.reshape(-1)
            sig = s.expand(x.shape[0]) if s.numel() == 1 else s

            def f(xx: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
                return model(xx, sigma, **kw)

            for eta in cfg.etas:
                res = estimate(
                    f,
                    x,
                    sig,
                    cfg.num_probes,
                    quantities=cfg.quantities,
                    eta=eta,
                    central=cfg.central,
                    seed=cfg.seed,
                    pool=cfg.pool,
                    tol=cfg.tol,
                    fx=None if cfg.central else out,
                )
                recorder.measurements.append(
                    Measurement(index, float(sig[0]), eta, res)
                )
        return out

    return wrapped


def instrument_sampler_function(
    fn: Callable[..., torch.Tensor], recorder: Recorder
) -> Callable[..., torch.Tensor]:
    """Wrap a k-diffusion style sampler function (see module docstring)."""

    def wrapped(
        model: Callable[..., torch.Tensor],
        x: torch.Tensor,
        sigmas: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        return fn(instrument_model(model, recorder), x, sigmas, *args, **kwargs)

    return wrapped
