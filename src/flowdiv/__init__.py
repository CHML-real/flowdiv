"""flowdiv: forward-only divergence and sensitivity estimators for flow models.

All quantities are computed in the model's own latent space from the denoiser
output x0_hat(x, sigma), using finite-difference Jacobian-vector products.
No backpropagation through the generative model is required.
"""

from flowdiv.aggregate import expand_frames, frame_scores, rank_seeds
from flowdiv.estimators import Estimate, estimate
from flowdiv.fd import fd_jvp, step_size
from flowdiv.gating import ModelProfile, Quantity, allowed_quantities
from flowdiv.models import MODEL_SPECS, ModelSpec, get_spec
from flowdiv.probe import ProbeStream
from flowdiv.stats import RunningStat
from flowdiv.tweedie import divergence, posterior_variance, velocity

__version__ = "0.1.0"
__author__ = "Chaemun Lee"

__all__ = [
    "Estimate",
    "MODEL_SPECS",
    "ModelProfile",
    "ModelSpec",
    "ProbeStream",
    "Quantity",
    "RunningStat",
    "allowed_quantities",
    "divergence",
    "estimate",
    "expand_frames",
    "fd_jvp",
    "frame_scores",
    "get_spec",
    "posterior_variance",
    "rank_seeds",
    "step_size",
    "velocity",
]
