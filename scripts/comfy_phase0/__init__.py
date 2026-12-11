"""Phase 0 test node for ComfyUI (not part of the published package).

Install:
    1. In ComfyUI's Python environment: pip install -e <path to flowdiv repo>
    2. Copy this folder to ComfyUI/custom_nodes/flowdiv_phase0/
    3. Restart ComfyUI.

Use with SamplerCustomAdvanced:
    KSamplerSelect -> FlowDiv Phase0 Probe -> SamplerCustomAdvanced (sampler input)

Results are written to ComfyUI/output/flowdiv_phase0/<run_name>_<time>/:
    summary.json  scalars per measurement, timing, peak VRAM
    maps.pt       sensitivity maps (B, T, H', W') per measurement
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import comfy.samplers  # type: ignore[import-not-found]
import folder_paths  # type: ignore[import-not-found]
import torch

from flowdiv.comfy import ProbeConfig, Recorder, instrument_sampler_function


def _parse_etas(text: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in text.replace(" ", "").split(",") if v)
    if not values:
        raise ValueError("etas must contain at least one number")
    return values


def _save(recorder: Recorder, run_name: str, extra: dict[str, Any]) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(
        folder_paths.get_output_directory(), "flowdiv_phase0", f"{run_name}_{stamp}"
    )
    os.makedirs(out_dir, exist_ok=True)
    summary = {
        "config": recorder.config.__dict__,
        "model_calls": recorder.calls,
        "measurements": [
            {
                "call_index": m.call_index,
                "sigma": m.sigma,
                "eta": m.eta,
                **m.result.summary(),
            }
            for m in recorder.measurements
        ],
        **extra,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    maps = {
        f"call{m.call_index}_eta{m.eta}": m.result.sensitivity_map
        for m in recorder.measurements
        if m.result.sensitivity_map is not None
    }
    torch.save(maps, os.path.join(out_dir, "maps.pt"))
    return out_dir


class FlowDivPhase0Probe:
    CATEGORY = "flowdiv/phase0"
    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "wrap"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 (ComfyUI API)
        return {
            "required": {
                "sampler": ("SAMPLER",),
                "sigma_min": (
                    "FLOAT",
                    {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "sigma_max": (
                    "FLOAT",
                    {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "max_measurements": ("INT", {"default": 1, "min": 1, "max": 50}),
                "num_probes": ("INT", {"default": 8, "min": 1, "max": 256}),
                "etas": ("STRING", {"default": "0.003,0.01,0.03"}),
                "pool": ("INT", {"default": 4, "min": 1, "max": 64}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "run_name": ("STRING", {"default": "run"}),
            }
        }

    def wrap(
        self,
        sampler: Any,
        sigma_min: float,
        sigma_max: float,
        max_measurements: int,
        num_probes: int,
        etas: str,
        pool: int,
        seed: int,
        run_name: str,
    ) -> tuple[Any]:
        config = ProbeConfig(
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            max_measurements=max_measurements,
            num_probes=num_probes,
            etas=_parse_etas(etas),
            pool=pool,
            seed=seed,
        )
        base_fn = sampler.sampler_function

        def fn(
            model: Any, x: torch.Tensor, sigmas: torch.Tensor, *args: Any, **kw: Any
        ) -> Any:
            recorder = Recorder(config)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            result = instrument_sampler_function(base_fn, recorder)(
                model, x, sigmas, *args, **kw
            )
            extra = {
                "seconds": time.time() - t0,
                "sigmas": [float(s) for s in sigmas],
                "latent_shape": list(x.shape),
                "peak_vram_gb": (
                    torch.cuda.max_memory_allocated() / 2**30
                    if torch.cuda.is_available()
                    else None
                ),
            }
            out_dir = _save(recorder, run_name, extra)
            print(f"[flowdiv] phase0 results -> {out_dir}")
            return result

        wrapped = comfy.samplers.KSAMPLER(
            fn,
            extra_options=getattr(sampler, "extra_options", {}),
            inpaint_options=getattr(sampler, "inpaint_options", {}),
        )
        return (wrapped,)


NODE_CLASS_MAPPINGS = {"FlowDivPhase0Probe": FlowDivPhase0Probe}
NODE_DISPLAY_NAME_MAPPINGS = {"FlowDivPhase0Probe": "FlowDiv Phase0 Probe"}
