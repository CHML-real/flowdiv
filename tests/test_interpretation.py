from __future__ import annotations

import pytest
import torch

from flowdiv import (
    ModelProfile,
    Quantity,
    allowed_quantities,
    divergence,
    estimate,
    expand_frames,
    frame_scores,
    get_spec,
    posterior_variance,
    rank_seeds,
    velocity,
)

BASE = ModelProfile(distilled=False, cfg_mixed=False, num_steps=30)


def test_velocity_and_divergence_formulas():
    x = torch.ones(2, 3)
    x0 = torch.zeros(2, 3)
    sigma = torch.tensor([0.5, 0.25])
    u = velocity(x, x0, sigma)
    assert torch.allclose(u, torch.tensor([[-2.0] * 3, [-4.0] * 3]))
    div = divergence(torch.tensor([1.0, 2.0]), sigma, dim=3)
    assert torch.allclose(div, torch.tensor([-4.0, -4.0]))


def test_tweedie_matches_gaussian_closed_form():
    # x0 ~ N(0, s0^2 I): E[x0 | x] = c x with c = a s0^2 / (a^2 s0^2 + sigma^2),
    # Var(x0 | x) = s0^2 sigma^2 / (a^2 s0^2 + sigma^2), a = 1 - sigma.
    s0, sig = 1.3, 0.6
    a = 1.0 - sig
    c = a * s0**2 / (a**2 * s0**2 + sig**2)
    shape = (1, 2, 1, 4, 4)

    def f(x, sigma):
        return c * x

    x = torch.randn(shape, dtype=torch.float64)
    sigma = torch.tensor([sig])
    est = estimate(f, x, sigma, 4, quantities=("diag",))
    assert est.diag is not None
    var = posterior_variance(est.diag, sigma, profile=BASE)
    expected = s0**2 * sig**2 / (a**2 * s0**2 + sig**2)
    assert torch.allclose(var, torch.full_like(var, expected), atol=1e-4)


def test_posterior_variance_gating_and_range():
    diag = torch.ones(1, 2, 2)
    distilled = ModelProfile(distilled=True, cfg_mixed=False, num_steps=4)
    with pytest.raises(ValueError):
        posterior_variance(diag, torch.tensor([0.5]), profile=distilled)
    with pytest.raises(ValueError):
        posterior_variance(diag, torch.tensor([1.0]))
    with pytest.warns(UserWarning):
        posterior_variance(diag, torch.tensor([0.95]))


def test_allowed_quantities():
    assert Quantity.POSTERIOR_VARIANCE in allowed_quantities(BASE)
    assert Quantity.LOG_DENSITY in allowed_quantities(BASE)
    for profile in (
        ModelProfile(distilled=True, cfg_mixed=False, num_steps=30),
        ModelProfile(distilled=False, cfg_mixed=True, num_steps=30),
        ModelProfile(distilled=False, cfg_mixed=False, num_steps=8),
    ):
        allowed = allowed_quantities(profile)
        assert Quantity.SENSITIVITY in allowed and Quantity.TRACE in allowed
        assert Quantity.POSTERIOR_VARIANCE not in allowed
        assert Quantity.LOG_DENSITY not in allowed


def test_wan_frame_mapping():
    spec = get_spec("wan22_t2v_a14b")
    assert spec.pixel_frames(21) == 81
    slices = spec.frame_slices(21)
    assert slices[0] == (0, 1) and slices[1] == (1, 5) and slices[-1] == (77, 81)
    scores = torch.arange(21, dtype=torch.float32).unsqueeze(0)
    frames = expand_frames(scores, spec)
    assert frames.shape == (1, 81)
    assert float(frames[0, 0]) == 0.0 and float(frames[0, 4]) == 1.0
    assert float(frames[0, 80]) == 20.0


def test_ltx_and_hunyuan_frame_mapping():
    assert get_spec("ltx25").pixel_frames(16) == 121
    assert get_spec("ltx25").frame_slices(3) == [(0, 1), (1, 9), (9, 17)]
    assert get_spec("hunyuan15").pixel_frames(31) == 121


def test_unconfirmed_spec_raises():
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(get_spec("ltx25"), temporal_ratio=None).pixel_frames(10)
    with pytest.raises(KeyError):
        get_spec("nope")


def test_frame_scores_and_ranking():
    m = torch.zeros(1, 3, 2, 2)
    m[0, 1, 0, 0] = 4.0
    assert torch.allclose(frame_scores(m), torch.tensor([[0.0, 1.0, 0.0]]))
    assert torch.allclose(frame_scores(m, "max"), torch.tensor([[0.0, 4.0, 0.0]]))
    assert frame_scores(m, "quantile", 0.5).shape == (1, 3)
    with pytest.raises(ValueError):
        frame_scores(m, "median")  # type: ignore[arg-type]
    assert rank_seeds([3.0, 1.0, 2.0]) == [1, 2, 0]
    assert rank_seeds(torch.tensor([3.0, 1.0, 2.0]), lower_is_better=False) == [0, 2, 1]


def test_wan5b_spec_is_complete():
    spec = get_spec("wan22_ti2v_5b")
    ratios = (spec.latent_channels, spec.spatial_ratio, spec.temporal_ratio)
    assert ratios == (48, 16, 4)
    assert spec.pixel_frames(31) == 121
