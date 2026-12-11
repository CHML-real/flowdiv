"""Known latent conventions of supported video models.

Values marked ``None`` are not yet confirmed and are filled in during the
Phase 0 local checks (see docs/dev/models.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    latent_channels: int | None
    temporal_ratio: int | None
    spatial_ratio: int | None
    causal_first_frame: bool
    moe_boundary: float | None = None
    distilled_steps: tuple[int, ...] = ()
    notes: str = ""

    def pixel_frames(self, latent_frames: int) -> int:
        """Number of video frames covered by ``latent_frames`` latent frames."""
        if self.temporal_ratio is None:
            raise ValueError(f"temporal_ratio of {self.name} is not confirmed yet")
        r = self.temporal_ratio
        if self.causal_first_frame:
            return 1 + (latent_frames - 1) * r
        return latent_frames * r

    def frame_slices(self, latent_frames: int) -> list[tuple[int, int]]:
        """Half-open pixel-frame range ``[start, stop)`` for each latent frame."""
        if self.temporal_ratio is None:
            raise ValueError(f"temporal_ratio of {self.name} is not confirmed yet")
        r = self.temporal_ratio
        out: list[tuple[int, int]] = []
        for t in range(latent_frames):
            if self.causal_first_frame:
                out.append((0, 1) if t == 0 else (1 + (t - 1) * r, 1 + t * r))
            else:
                out.append((t * r, (t + 1) * r))
        return out


MODEL_SPECS: dict[str, ModelSpec] = {
    "wan22_t2v_a14b": ModelSpec(
        name="wan22_t2v_a14b",
        latent_channels=16,
        temporal_ratio=4,
        spatial_ratio=8,
        causal_first_frame=True,
        moe_boundary=0.875,
        distilled_steps=(4,),
        notes=(
            "MoE high/low-noise experts; Lightning/lightx2v LoRAs are 4-step, CFG-free."
        ),
    ),
    "wan22_i2v_a14b": ModelSpec(
        name="wan22_i2v_a14b",
        latent_channels=16,
        temporal_ratio=4,
        spatial_ratio=8,
        causal_first_frame=True,
        moe_boundary=None,
        distilled_steps=(4,),
        notes="MoE boundary for I2V to be confirmed in Phase 0.",
    ),
    "wan22_ti2v_5b": ModelSpec(
        name="wan22_ti2v_5b",
        latent_channels=48,
        temporal_ratio=4,
        spatial_ratio=16,
        causal_first_frame=True,
        notes="Wan2.2-VAE, 16x16x4 compression. Fits a 12 GB GPU without offloading.",
    ),
    "ltx25": ModelSpec(
        name="ltx25",
        latent_channels=128,
        temporal_ratio=8,
        spatial_ratio=32,
        causal_first_frame=True,
        distilled_steps=(8,),
        notes=(
            "Conv video VAE shared with LTX-2.3 (128 ch, 32x spatial, 8x temporal, "
            "F' = 1 + (F-1)/8). Distilled: fixed 8 sigmas, CFG 1. Two-stage "
            "(half-res 8 steps, x2 latent upscaler, 3-4 refine steps). Stage 1 is "
            "ancestral. Exclude the upscaler."
        ),
    ),
    "hunyuan15": ModelSpec(
        name="hunyuan15",
        latent_channels=32,
        temporal_ratio=4,
        spatial_ratio=16,
        causal_first_frame=True,
        distilled_steps=(8, 12),
        notes=(
            "VAE: 32 ch, 16x spatial, 4x temporal; causal first frame assumed "
            "(confirm in Phase 0). SSTA sparse attention may make the denoiser "
            "piecewise; disable it or raise eta."
        ),
    ),
}


def get_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}; known: {sorted(MODEL_SPECS)}"
        ) from None
