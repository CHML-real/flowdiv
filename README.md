# flowdiv

Forward-only divergence and sensitivity estimators for flow-matching video
diffusion models.

`flowdiv` measures **where and how strongly a generation is unstable**, directly
in the model's own latent space. It works from the denoiser output
`x0_hat(x, sigma)` that every flow model in ComfyUI exposes, and it never
backpropagates through the model: Jacobian-vector products are taken by finite
differences, so peak VRAM stays at the level of ordinary sampling.

> Status: pre-alpha (v0.1). APIs may change.

## What it computes 

With `J = d x0_hat / d x` at a fixed noise level `sigma`:

| Quantity | Estimator | Valid for |
|---|---|---|
| Sensitivity map `E (J e)_i^2` and total `‖J‖_F^2` | Hutchinson, pooled | every model, including distilled checkpoints and LoRAs |
| Trace `Tr J` and divergence `(Tr J - D) / sigma` | Hutchinson | every model (for distilled models: volume change of the learned map) |
| Posterior variance `sigma^2 / (1 - sigma) · diag J` (Tweedie) | diagonal Hutchinson | base models, unguided prediction, multi-step schedules only |

Every estimate is returned together with its standard error. With one
probe the standard error is undefined (`NaN` in tensors, `null` in JSON).

## Installation

Install the pre-alpha from GitHub:

```bash
pip install git+https://github.com/CHML-real/flowdiv.git
```

Requires Python 3.10+ and PyTorch 2.4+.

## Quick start

```python
import torch
from flowdiv import estimate

def denoiser(x, sigma):          # any f(x, sigma) -> x0_hat
    ...

x = ...                          # latent (B, C, T, H, W) at a sampler step
sigma = torch.full((x.shape[0],), 0.6)

est = estimate(denoiser, x, sigma, num_probes=8, pool=4, tol=0.1)
est.sensitivity_map              # (B, T, H/4, W/4)
est.trace, est.trace_sem         # (B,), (B,)
```

### Inside a ComfyUI sampler

```python
from flowdiv.comfy import ProbeConfig, Recorder, instrument_sampler_function

recorder = Recorder(ProbeConfig(sigma_min=0.3, sigma_max=0.95, num_probes=8))
sampler_fn = instrument_sampler_function(base_sampler_fn, recorder)
# run sampling with sampler_fn
recorder.measurements           # one Estimate per measured model call
```

## Design rules

- Forward passes only.
- The model is only ever evaluated at sigmas the sampler itself uses.
- Perturbed calls replay the original denoiser's PyTorch RNG on CPU and
  the latent's CUDA device, then restore the RNG state for sampling.
- Posterior interpretations are gated by the model profile
  (`flowdiv.gating.allowed_quantities`).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests scripts
mypy src/flowdiv
```

## License

MIT
