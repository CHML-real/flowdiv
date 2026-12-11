from __future__ import annotations

import pytest
import torch

from flowdiv import ProbeStream, RunningStat, fd_jvp, step_size
from flowdiv.estimators import pool_map


def test_rademacher_probe_values_and_reproducibility():
    stream = ProbeStream((2, 3, 4, 4), seed=7)
    p = stream.get(5)
    assert set(p.unique().tolist()) <= {-1.0, 1.0}
    assert torch.equal(p, ProbeStream((2, 3, 4, 4), seed=7).get(5))
    assert not torch.equal(p, stream.get(6))


def test_gaussian_probe_and_bad_kind():
    p = ProbeStream((1000,), kind="gaussian", seed=1).get(0)
    assert abs(float(p.mean())) < 0.15
    assert abs(float(p.std()) - 1.0) < 0.1
    with pytest.raises(ValueError):
        ProbeStream((2,), kind="uniform")  # type: ignore[arg-type]


def test_running_stat_matches_batch_statistics():
    data = torch.randn(50, 3, 4, dtype=torch.float64)
    st = RunningStat()
    for row in data:
        st.update(row)
    assert torch.allclose(st.mean, data.mean(0))
    assert torch.allclose(st.var, data.var(0, unbiased=True))
    assert torch.allclose(st.sem, (data.var(0, unbiased=True) / 50).sqrt())


def test_running_stat_single_sample_has_zero_variance():
    st = RunningStat()
    st.update(torch.ones(3))
    assert torch.equal(st.var, torch.zeros(3, dtype=torch.float64))


def test_step_size_shape_and_value():
    x = torch.full((2, 4), 2.0)
    h = step_size(x, eta=0.1)
    assert h.shape == (2,)
    assert torch.allclose(h, torch.full((2,), 0.2))
    with pytest.raises(ValueError):
        step_size(x, eta=0.0)


def test_fd_jvp_exact_for_linear(linear_denoiser):
    shape = (2, 2, 2, 3, 3)
    f, a = linear_denoiser(shape)
    x = torch.randn(shape, dtype=torch.float64)
    sigma = torch.full((2,), 0.5)
    e = ProbeStream(shape, seed=3, dtype=torch.float64).get(0)
    h = step_size(x)
    expected = (e.reshape(2, -1) @ a.T).reshape(shape)
    for central in (False, True):
        jv = fd_jvp(f, x, sigma, e, h, central=central)
        assert jv.dtype == torch.float32
        assert torch.allclose(jv.double(), expected, atol=1e-4)


def test_fd_jvp_matches_autograd_for_nonlinear():
    torch.manual_seed(0)
    w = torch.randn(12, 12, dtype=torch.float64) * 0.4

    def f(x, sigma):
        return torch.tanh(x.reshape(x.shape[0], -1) @ w.T).reshape(x.shape)

    x = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    e = torch.randn_like(x)
    _, exact = torch.func.jvp(lambda z: f(z, None), (x,), (e,))
    # differences are taken in float32, so the achievable accuracy is ~1e-3 here
    approx = fd_jvp(f, x, torch.ones(1), e, step_size(x, 1e-2), central=True)
    assert torch.allclose(approx.double(), exact, atol=2e-3)


def test_fd_jvp_rejects_bad_h():
    x = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        fd_jvp(lambda a, b: a, x, torch.ones(2), x, torch.ones(3))


def test_pool_map_shapes():
    v = torch.ones(2, 4, 5, 9, 7)
    m = pool_map(v, 4)
    assert m.shape == (2, 5, 3, 2)
    assert torch.allclose(m, torch.full_like(m, 4.0))
    assert pool_map(v, 1).shape == (2, 5, 9, 7)
    assert pool_map(torch.ones(2, 3, 8, 8), 2).shape == (2, 4, 4)
    with pytest.raises(ValueError):
        pool_map(torch.ones(2, 3, 4), 2)
