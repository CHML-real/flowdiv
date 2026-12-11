# Changelog

## [0.1.0] - unreleased

### Fixed
- Preserve denoiser attribute access for samplers such as Euler Ancestral.
- Replay PyTorch RNG states across finite differences and restore them before
  sampling continues.
- Report single-probe standard errors as undefined.

### Added
- `ProbeStream`: reproducible Rademacher / Gaussian probes, generated one at a time.
- `fd_jvp`, `step_size`: forward / central finite-difference Jacobian-vector products
  with float32 differencing.
- `RunningStat`: Welford streaming mean, variance and standard error.
- `estimate`: single probe loop producing sensitivity map and total, Jacobian trace
  and Jacobian diagonal, each with standard errors, optional early stopping.
- `velocity`, `divergence`, `posterior_variance` (Tweedie) with sigma-range checks.
- `ModelProfile`, `allowed_quantities`: gating of posterior quantities for distilled /
  guided / few-step setups.
- `ModelSpec` for Wan 2.2, LTX-2.5 and HunyuanVideo 1.5 latent conventions.
- `frame_scores`, `expand_frames`, `rank_seeds`.
- `flowdiv.comfy`: non-invasive instrumentation of k-diffusion style sampler functions.
- Phase 0 ComfyUI test node in `scripts/comfy_phase0/`.
- `sensitivity_method="cross"` (default): product of two finite differences at disjoint points,
  robust to bf16/fp8 rounding noise. `"naive"` keeps the squared difference; both are reported.
- ComfyUI instrumentation returns a copy of measured outputs and records call digests and self-checks.
- `ProbeConfig.stride` spreads measurements across the sigma range.
