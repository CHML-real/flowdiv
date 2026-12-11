from __future__ import annotations

import pytest
import torch

from flowdiv import estimate
from flowdiv.estimators import pool_map

SHAPE = (2, 2, 2, 4, 4)  # B, C, T, H, W -> D = 64


@pytest.fixture
def setup(linear_denoiser):
    f, a = linear_denoiser(SHAPE, seed=1)
    x = torch.randn(
        SHAPE, dtype=torch.float64, generator=torch.Generator().manual_seed(2)
    )
    sigma = torch.full((2,), 0.5)
    return f, a, x, sigma


def test_trace_unbiased_within_error(setup):
    f, a, x, sigma = setup
    est = estimate(f, x, sigma, 2000, pool=2, seed=4)
    true = float(torch.trace(a))
    assert est.trace is not None and est.trace_sem is not None
    for b in range(2):
        assert abs(float(est.trace[b]) - true) < 5 * float(est.trace_sem[b]) + 1e-6


def test_sensitivity_total_and_map(setup):
    f, a, x, sigma = setup
    est = estimate(f, x, sigma, 3000, pool=2, seed=5)
    fro2 = float((a**2).sum())
    assert est.sensitivity_total is not None and est.sensitivity_total_sem is not None
    for b in range(2):
        assert (
            abs(float(est.sensitivity_total[b]) - fro2)
            < 5 * float(est.sensitivity_total_sem[b]) + 1e-6
        )
    row_norms = (a**2).sum(dim=1).reshape(SHAPE[1:]).unsqueeze(0).float()
    expected = pool_map(row_norms, 2)[0]
    assert est.sensitivity_map is not None
    assert est.sensitivity_map.shape == (2, 2, 2, 2)
    assert torch.allclose(est.sensitivity_map[0], expected, rtol=0.15, atol=0.02)


def test_diag(setup):
    f, a, x, sigma = setup
    est = estimate(f, x, sigma, 3000, quantities=("diag",), seed=6)
    assert est.diag is not None and est.trace is None and est.sensitivity_map is None
    expected = torch.diagonal(a).reshape(SHAPE[1:]).float()
    assert torch.allclose(est.diag[0], expected, atol=0.08)


def test_gaussian_probes_also_unbiased(setup):
    f, a, x, sigma = setup
    est = estimate(f, x, sigma, 3000, kind="gaussian", quantities=("trace",), seed=7)
    assert est.trace is not None and est.trace_sem is not None
    assert abs(float(est.trace[0]) - float(torch.trace(a))) < 5 * float(
        est.trace_sem[0]
    )


def test_early_stopping(setup):
    f, _, x, sigma = setup
    est = estimate(f, x, sigma, 500, tol=0.05, min_probes=4, seed=8)
    assert est.stopped_early
    assert 4 <= est.n_probes < 500
    assert est.trace is not None and est.trace_sem is not None
    assert bool((est.trace_sem / est.trace.abs() < 0.05).all())


def test_fx_is_reused(setup):
    f, _, x, sigma = setup
    calls = {"n": 0}

    def counted(xx, ss):
        calls["n"] += 1
        return f(xx, ss)

    fx = f(x, sigma)
    estimate(counted, x, sigma, 5, fx=fx, sensitivity_method="naive")
    assert calls["n"] == 5
    calls["n"] = 0
    estimate(counted, x, sigma, 5, central=True, sensitivity_method="naive")
    assert calls["n"] == 10
    calls["n"] = 0
    estimate(counted, x, sigma, 5, fx=fx)  # cross: three passes per probe
    assert calls["n"] == 15
    calls["n"] = 0
    estimate(counted, x, sigma, 5, central=True)  # cross: four passes per probe
    assert calls["n"] == 20


def test_sigma_is_never_changed(setup):
    f, _, x, sigma = setup
    seen = []

    def spy(xx, ss):
        seen.append(ss.clone())
        return f(xx, ss)

    estimate(spy, x, sigma, 3)
    assert all(torch.equal(s, sigma) for s in seen)


def test_input_validation(setup):
    f, _, x, sigma = setup
    with pytest.raises(ValueError):
        estimate(f, x, sigma, 0)
    with pytest.raises(ValueError):
        estimate(f, x, sigma, 2, quantities=("hessian",))
    with pytest.raises(ValueError):
        estimate(f, x, torch.ones(3), 2)


def test_summary_is_json_friendly(setup):
    import json

    f, _, x, sigma = setup
    json.dumps(estimate(f, x, sigma, 3).summary())


def test_single_probe_standard_errors_are_undefined(setup):
    import json

    f, _, x, sigma = setup
    result = estimate(f, x, sigma, 1, kind="gaussian")
    for sem in (
        result.trace_sem,
        result.sensitivity_total_sem,
        result.sensitivity_map_sem,
        result.diag_sem,
    ):
        assert sem is not None and bool(sem.isnan().all())

    summary = json.loads(json.dumps(result.summary(), allow_nan=False))
    assert summary["trace_sem"] == summary["sensitivity_total_sem"] == [None, None]


def test_sensitivity_map_localizes_unstable_region():
    """A region with a high local gain must light up in the map."""
    shape = (1, 4, 6, 16, 16)
    gain = torch.ones(shape)
    gain[:, :, 3, 8:12, 4:8] = 6.0  # frame 3, one 4x4 patch

    def f(x, sigma):
        return torch.tanh(x * gain)

    x = 0.1 * torch.randn(shape, generator=torch.Generator().manual_seed(0))
    est = estimate(f, x, torch.tensor([0.6]), 8, pool=4, seed=1)
    m = est.sensitivity_map
    assert m is not None and m.shape == (1, 6, 4, 4)
    t, rest = divmod(int(m[0].argmax()), 16)
    i, j = divmod(rest, 4)
    assert (t, i, j) == (3, 2, 1)
    assert float(m[0, 3, 2, 1]) > 10 * float(m[0].median())


def test_bf16_model_with_fp32_differencing():
    """bf16 rounding: a too-small step is dominated by noise, eta=1e-2 is not."""
    shape = (1, 2, 2, 8, 8)

    def f(x, sigma):
        return (0.7 * x.float()).to(torch.bfloat16)

    x = torch.randn(shape).to(torch.bfloat16)
    sigma = torch.tensor([0.5])
    good = estimate(f, x, sigma, 16, quantities=("trace",), eta=1e-2)
    bad = estimate(f, x, sigma, 16, quantities=("trace",), eta=1e-5)
    d = x[0].numel()
    assert good.trace is not None and bad.trace is not None
    assert abs(float(good.trace[0]) / d - 0.7) < 0.05
    assert abs(float(bad.trace[0]) / d - 0.7) > 0.05


def _bf16_linear(dim: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(dim, dim, generator=g) / dim**0.5).to(torch.bfloat16)

    def f(x, sigma):
        return (
            (x.reshape(x.shape[0], -1).to(torch.bfloat16) @ w).float().reshape(x.shape)
        )

    return f, float(w.double().pow(2).sum())


@pytest.mark.parametrize("central", [False, True])
def test_cross_sensitivity_cancels_bf16_rounding(central):
    f, truth = _bf16_linear(1024)
    x = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    sigma = torch.tensor([0.5])
    res = estimate(
        f, x, sigma, 128, quantities=("sensitivity",), eta=3e-3, central=central
    )
    cross = float(res.sensitivity_total[0])
    naive = float(res.sensitivity_naive_total[0])
    assert abs(cross - truth) / truth < 0.05
    assert naive > 1.3 * truth  # the plain square is badly biased at this step
    assert res.summary()["sensitivity_method"] == "cross"


def test_naive_method_skips_extra_passes(setup):
    f, _, x, sigma = setup
    calls = 0

    def counted(x, s):
        nonlocal calls
        calls += 1
        return f(x, s)

    estimate(
        counted, x, sigma, 4, quantities=("sensitivity",), sensitivity_method="naive"
    )
    assert calls == 1 + 4
    calls = 0
    estimate(counted, x, sigma, 4, quantities=("trace",))
    assert calls == 1 + 4  # cross only applies when sensitivity is requested
    calls = 0
    estimate(counted, x, sigma, 4, quantities=("sensitivity",))
    assert calls == 1 + 3 * 4
    with pytest.raises(ValueError):
        estimate(f, x, sigma, 2, sensitivity_method="bogus")
