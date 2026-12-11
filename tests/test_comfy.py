from __future__ import annotations

import pytest
import torch

from flowdiv.comfy import ProbeConfig, Recorder, instrument_sampler_function


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Minimal k-diffusion style Euler sampler (flow convention)."""
    extra_args = extra_args or {}
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        d = (x - denoised) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x


def make_model(seen):
    w = torch.linspace(0.5, 1.5, 32).reshape(1, 2, 1, 4, 4)

    def model(x, sigma, **kw):
        seen.append(float(sigma.reshape(-1)[0]))
        return torch.tanh(x * w) * (1.0 - sigma.reshape(-1, 1, 1, 1, 1))

    return model


def test_instrumentation_does_not_change_trajectory_and_reuses_sigmas():
    sigmas = torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
    x = torch.randn(1, 2, 1, 4, 4, generator=torch.Generator().manual_seed(0))

    plain_seen: list[float] = []
    plain = euler(make_model(plain_seen), x.clone(), sigmas)

    seen: list[float] = []
    config = ProbeConfig(
        sigma_min=0.3,
        sigma_max=0.7,
        max_measurements=2,
        num_probes=3,
        etas=(0.01, 0.03),
        pool=2,
    )
    rec = Recorder(config)
    out = instrument_sampler_function(euler, rec)(make_model(seen), x.clone(), sigmas)

    assert torch.equal(out, plain)
    assert rec.calls == 5
    assert len(rec.measurements) == 4  # 2 calls x 2 etas
    assert {m.sigma for m in rec.measurements} == {float(sigmas[2]), float(sigmas[3])}
    # probes never evaluate the model at a sigma the sampler does not use
    assert set(seen) == {float(s) for s in sigmas[:-1]} == set(plain_seen)
    for m in rec.measurements:
        assert m.result.sensitivity_map is not None
        assert m.result.trace_sem is not None


@pytest.mark.parametrize("central", [False, True])
def test_instrumentation_preserves_model_attributes_and_rng(central):
    class Denoiser:
        inner_model = object()

        def __call__(self, x, sigma, **options):
            return 0.75 * x + torch.randn_like(x)

    model = Denoiser()
    x = torch.ones((1, 2, 1, 4, 4))
    sigmas = torch.tensor([0.9, 0.6, 0.2, 0.0])

    def sampler(denoiser, latent, schedule):
        assert denoiser.inner_model is model.inner_model
        return euler(denoiser, latent, schedule)

    recorder = Recorder(ProbeConfig(central=central, num_probes=3, etas=(0.01, 0.03)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        baseline = sampler(model, x, sigmas)
        expected_rng = torch.get_rng_state()

        torch.manual_seed(42)
        measured = instrument_sampler_function(sampler, recorder)(model, x, sigmas)

        assert torch.equal(measured, baseline)
        assert torch.equal(torch.get_rng_state(), expected_rng)

    assert len(recorder.measurements) == 2
    for measurement in recorder.measurements:
        torch.testing.assert_close(
            measurement.result.trace, torch.tensor([0.75 * x.numel()])
        )


def test_digests_and_self_checks_detect_aliasing():
    """A model that reuses one output buffer would corrupt the returned tensor
    during probing; the instrumented call must still return the original values
    and report the mutation."""
    sigmas = torch.tensor([1.0, 0.6, 0.3, 0.0])
    x = torch.randn(1, 2, 1, 4, 4, generator=torch.Generator().manual_seed(1))
    buffer = torch.empty_like(x)

    def aliasing_model(xx, sigma, **kw):
        torch.tanh(xx, out=buffer)
        return buffer

    def fresh_model(xx, sigma, **kw):
        return torch.tanh(xx)

    plain = euler(fresh_model, x.clone(), sigmas)
    rec = Recorder(ProbeConfig(sigma_min=0.5, sigma_max=0.7, num_probes=2))
    out = instrument_sampler_function(euler, rec)(aliasing_model, x.clone(), sigmas)

    torch.testing.assert_close(out, plain)
    assert len(rec.call_digests) == 3
    assert rec.final_digest == pytest.approx(float(out.double().sum()))
    (check,) = rec.self_checks
    assert check["output_mutated_max_abs"] > 0
    assert check["reeval_max_abs"] == 0


def test_stride_spreads_measurements_over_the_sigma_range():
    sigmas = torch.linspace(1.0, 0.0, 11)
    x = torch.randn(1, 2, 1, 4, 4, generator=torch.Generator().manual_seed(2))
    seen: list[float] = []
    rec = Recorder(
        ProbeConfig(
            sigma_min=0.25, sigma_max=0.95, max_measurements=10, num_probes=2, stride=3
        )
    )
    instrument_sampler_function(euler, rec)(make_model(seen), x.clone(), sigmas)
    measured = [round(m.sigma, 2) for m in rec.measurements]
    assert measured == [0.9, 0.6, 0.3]
