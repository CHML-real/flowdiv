# flowdiv

[![PyPI](https://img.shields.io/pypi/v/flowdiv)](https://pypi.org/project/flowdiv/)
[![Python](https://img.shields.io/pypi/pyversions/flowdiv)](https://pypi.org/project/flowdiv/)
[![CI](https://github.com/CHML-real/flowdiv/actions/workflows/ci.yml/badge.svg)](https://github.com/CHML-real/flowdiv/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![HF dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-flowdiv--bench-yellow)](https://huggingface.co/datasets/CHML-real/flowdiv-bench)

Forward-only divergence and sensitivity estimators for flow-matching diffusion models
(video and image).

`flowdiv` measures **how strongly a model's prediction reacts to its own input**, at a
given noise level, directly in the model's latent space. It works from the denoiser output
`x0_hat(x, sigma)` that every flow model in ComfyUI exposes and never backpropagates through
the model: Jacobian-vector products are taken by finite differences, so memory stays at the
level of ordinary sampling.

> Status: alpha. **v0.1.0 is on [PyPI](https://pypi.org/project/flowdiv/0.1.0/)** (released 2026-12-11).
> APIs may change before 1.0.

## What it computes

With `J = d x0_hat / d x` at a fixed noise level `sigma` and latent size `D`:

| Quantity | Estimator | Valid for |
|---|---|---|
| Trace `Tr J` and divergence `(Tr J - D) / sigma` | Hutchinson | every model (for distilled models: volume change of the learned map) |
| Sensitivity map `E (J e)_i^2` and total `‖J‖_F^2` | Hutchinson, cross differences, pooled | every model; **scale-dependent**, always read together with `eta` |
| Posterior variance `sigma^2 / (1 - sigma) · diag J` (Tweedie) | diagonal Hutchinson | base models, unguided prediction, multi-step schedules only |

Every estimate is returned together with its standard error. With one probe the standard
error is undefined (`NaN` in tensors, `null` in JSON).

**Trace is the primary quantity.** On real models it is stable across a 10x range of the
finite-difference step. Sensitivity is not: see [Reading sensitivity](#reading-sensitivity).

## Installation

```bash
pip install flowdiv
```

Requires Python 3.10+ and PyTorch 2.4+. Install PyTorch with the CUDA build for your GPU first
(see pytorch.org); `pip install flowdiv` does not change an existing torch. The development
version installs from GitHub: `pip install git+https://github.com/CHML-real/flowdiv.git`.

## Quick start

```python
import torch
from flowdiv import estimate

def denoiser(x, sigma):          # any f(x, sigma) -> x0_hat
    ...

x = ...                          # latent (B, C, T, H, W) for video or (B, C, H, W) for images
sigma = torch.full((x.shape[0],), 0.6)

est = estimate(denoiser, x, sigma, num_probes=8, eta=1e-2, pool=4)
est.trace, est.trace_sem         # (B,), (B,)
est.sensitivity_map              # (B, T, H/4, W/4) or (B, H/4, W/4)
est.summary()                    # plain values for JSON
```

`sigma` is passed to the model unchanged: only evaluate at noise levels your sampler uses.

### Inside a ComfyUI sampler

```python
from flowdiv.comfy import ProbeConfig, Recorder, instrument_sampler_function

recorder = Recorder(ProbeConfig(sigma_min=0.3, sigma_max=0.95, max_measurements=7,
                                stride=2, num_probes=8, etas=(1e-2,)))
sampler_fn = instrument_sampler_function(base_sampler_fn, recorder)
# run sampling with sampler_fn
recorder.measurements    # one Estimate per measured model call and eta
recorder.call_digests    # float64 sum of every model output (trajectory fingerprint)
recorder.self_checks     # per measured call: output mutation and re-evaluation checks
```

The instrumented model returns an untouched copy of every measured output, so probing cannot
change the sampling trajectory. `scripts/comfy_phase0/` contains a test node
(`FlowDivPhase0Probe`) that wraps a `SAMPLER` and writes `summary.json` per run.

## Cost

Each probe costs one extra model call for trace and diagonal. Sensitivity with the default
`sensitivity_method="cross"` costs three calls per probe (four with `central=True`);
`"naive"` costs one. With classifier-free guidance every call is a guided call.

| Setting | Extra model calls per measurement |
|---|---|
| trace only, 8 probes | 8 |
| trace + cross sensitivity, 8 probes | 24 |
| 3 etas x 8 probes, cross | 72 |

## Validation (RTX 3060 12 GB, torch 2.14 + cu130)

Raw data: [CHML-real/flowdiv-bench](https://huggingface.co/datasets/CHML-real/flowdiv-bench).

| Check | Z-Image Turbo (bf16, 8 steps) | Wan 2.2 TI2V-5B (fp16, 20 steps, CFG 5) |
|---|---|---|
| Trajectory with probing on vs off | bit-identical at every call | bit-identical at every call |
| Re-evaluation at the same input | identical | identical |
| Trace across eta 0.01 / 0.03 / 0.1 | 44567 / 44172 / 43831 (±157–453) | 13773 / 13605 / 13755 (±202–568) |
| Relative SEM of trace, 8 probes | 0.2–1.0 % | 0.5–4.1 % |
| Extra GPU memory | +15 MB | +46 MB (0.4 % of 12 GB) |
| Time per probe call | ≈ one sampler step | ≈ one guided sampler step |

`Tr J / D` rises smoothly as noise falls on both models (Z-Image 0.17 → 0.32 from sigma 0.9
to 0.3; Wan 5B 0.020 → 0.097 from sigma 0.95 to 0.47).

## Reading sensitivity

`‖J‖_F^2` from finite differences depends on the step `h = eta · rms(x)`:

- Low-precision models add rough, input-dependent rounding error to every output. Squaring one
  difference turns it into a `|error|^2 / h^2` bias. The default cross estimator multiplies two
  differences taken at disjoint points, which removes that bias (on a bf16 linear model with
  `‖J‖_F^2 = 1024`: naive 2280, cross 1041 at `eta = 0.003`).
- On real models the cross estimate still falls with `h` (roughly `h^(-1/2)` on Wan 2.2 5B), so
  the prediction is rough at small scales. Report sensitivity with its `eta` and compare only
  values measured at the same `eta`. Use `eta >= 0.01` for bf16/fp16 models.

## Design rules

- Forward passes only.
- The model is only ever evaluated at sigmas the sampler itself uses.
- Every estimate comes with its standard error.
- Perturbed calls replay the original call's PyTorch RNG state (CPU and the latent's CUDA
  device), then restore it for sampling.
- Posterior interpretations are gated by the model profile
  (`flowdiv.gating.allowed_quantities`).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests scripts
mypy src/flowdiv
```

GPU runs and their raw results (every `summary.json`, sensitivity maps, analyses and the ComfyUI
workflows used) are published as the Hugging Face dataset
[CHML-real/flowdiv-bench](https://huggingface.co/datasets/CHML-real/flowdiv-bench).

## License

MIT
