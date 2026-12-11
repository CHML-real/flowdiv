"""Which quantities are meaningful for a given model / sampling setup.

See docs/dev/formulas.md. Distilled models (e.g. Wan 2.2 Lightning LoRAs,
LTX-2.5 distilled, HunyuanVideo 1.5 step-distilled) do not output the
posterior mean E[x0 | x_sigma], so posterior interpretations are disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Quantity(str, Enum):
    SENSITIVITY = "sensitivity"
    TRACE = "trace"
    JACOBIAN_DIAG = "jacobian_diag"
    POSTERIOR_VARIANCE = "posterior_variance"
    LOG_DENSITY = "log_density"


@dataclass(frozen=True)
class ModelProfile:
    """How the denoiser being measured was run.

    distilled:
        A step-/CFG-distilled checkpoint or LoRA is active.
    cfg_mixed:
        The measured output mixes conditional and unconditional predictions
        (guidance scale != 1).
    num_steps:
        Number of sampling steps in the schedule.
    """

    distilled: bool
    cfg_mixed: bool
    num_steps: int


POSTERIOR_MIN_STEPS = 12
LOG_DENSITY_MIN_STEPS = 20


def allowed_quantities(profile: ModelProfile) -> frozenset[Quantity]:
    """Return the quantities whose interpretation is valid for ``profile``."""
    allowed = {Quantity.SENSITIVITY, Quantity.TRACE, Quantity.JACOBIAN_DIAG}
    posterior_ok = (
        not profile.distilled
        and not profile.cfg_mixed
        and profile.num_steps >= POSTERIOR_MIN_STEPS
    )
    if posterior_ok:
        allowed.add(Quantity.POSTERIOR_VARIANCE)
        if profile.num_steps >= LOG_DENSITY_MIN_STEPS:
            allowed.add(Quantity.LOG_DENSITY)
    return frozenset(allowed)


def require(profile: ModelProfile | None, quantity: Quantity) -> None:
    """Raise ``ValueError`` if ``quantity`` is not valid for ``profile``.

    ``profile=None`` means the caller takes responsibility.
    """
    if profile is None:
        return
    if quantity not in allowed_quantities(profile):
        raise ValueError(
            f"{quantity.value} is not meaningful for {profile}: it assumes the "
            "denoiser returns the posterior mean (base model, no CFG mixing, "
            "multi-step schedule). Use sensitivity or trace instead."
        )
