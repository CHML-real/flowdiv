"""Non-invasive instrumentation of ComfyUI sampler functions.

This module does not import ComfyUI. It wraps a k-diffusion style sampler
function ``fn(model, x, sigmas, extra_args=None, callback=None, disable=None,
**opts)`` so that, at selected model calls, :func:`flowdiv.estimate` is run
with ``f = lambda x, s: model(x, s, **extra_args)``.

The wrapper forwards sampler-facing attributes, returns the unperturbed
denoised output, and reuses the sigma of the call being measured. Perturbed
calls replay the original call's PyTorch RNG state on CPU and the latent's
CUDA device, when applicable.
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
    sensitivity_method: str = "cross"
    #: measure every ``stride``-th sampler call inside [sigma_min, sigma_max]
    stride: int = 1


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
    #: float64 sum of every model output, in call order (trajectory fingerprint)
    call_digests: list[float] = field(default_factory=list)
    #: per measured call: did probing mutate the output, and does a re-evaluation
    #: of the model at the same input reproduce it
    self_checks: list[dict[str, float]] = field(default_factory=list)
    final_digest: float | None = None
    in_range: int = 0

    def should_measure(self, sigma: torch.Tensor) -> bool:
        if len(self.measurements) >= self.config.max_measurements * len(
            self.config.etas
        ):
            return False
        s = float(sigma.reshape(-1)[0])
        if not self.config.sigma_min <= s <= self.config.sigma_max:
            return False
        k = self.in_range
        self.in_range += 1
        return k % max(1, self.config.stride) == 0


def _digest(t: torch.Tensor) -> float:
    return float(t.detach().double().sum())


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max())


class _InstrumentedModel:
    def __init__(self, model: Callable[..., torch.Tensor], recorder: Recorder) -> None:
        self._model = model
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **kw: Any) -> torch.Tensor:
        recorder = self._recorder
        if not recorder.should_measure(sigma):
            out = self._model(x, sigma, **kw)
            recorder.calls += 1
            recorder.call_digests.append(_digest(out))
            return out

        devices = [x.device] if x.is_cuda else []
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
        out = self._model(x, sigma, **kw)
        index = recorder.calls
        recorder.calls += 1
        recorder.call_digests.append(_digest(out))
        snapshot = out.detach().clone()

        cfg = recorder.config
        s = sigma.reshape(-1)
        sig = s.expand(x.shape[0]) if s.numel() == 1 else s

        def f(xx: torch.Tensor, _ss: torch.Tensor) -> torch.Tensor:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, x.device)
            return self._model(xx, sigma, **kw)

        with torch.random.fork_rng(devices=devices):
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
                    sensitivity_method=cfg.sensitivity_method,  # type: ignore[arg-type]
                )
                recorder.measurements.append(
                    Measurement(index, float(sig[0]), eta, res)
                )
            mutated = _max_abs_diff(out, snapshot)
            ref = f(x, sig)
        recorder.self_checks.append(
            {
                "call_index": float(index),
                "output_mutated_max_abs": mutated,
                "reeval_max_abs": _max_abs_diff(ref, snapshot),
                "output_rms": float(snapshot.float().pow(2).mean().sqrt()),
            }
        )
        # Return the untouched copy so probing can never leak into the trajectory.
        return snapshot


def instrument_model(
    model: Callable[..., torch.Tensor], recorder: Recorder
) -> Callable[..., torch.Tensor]:
    """Wrap a ComfyUI-style denoiser ``model(x, sigma, **kw) -> x0_hat``."""
    return _InstrumentedModel(model, recorder)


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
        result = fn(instrument_model(model, recorder), x, sigmas, *args, **kwargs)
        recorder.final_digest = _digest(result)
        return result

    return wrapped
