"""``to_velocity`` / ``to_denoised``: the rectified-flow conversions.

Reading of the algebra (it is the one upstream ``ltx_core.utils`` implements and
the one the sampler loops rely on): with the flow-matching parameterization
``x_t = (1 - sigma) * x0 + sigma * noise`` and ``v = noise - x0``,

    x_t - x0 = sigma * v      ->  v  = (x_t - x0) / sigma
                                  x0 = x_t - sigma * v

so ``to_velocity`` divides by sigma (undefined at sigma = 0, hence the guard)
while ``to_denoised`` multiplies by it (sigma = 0 simply returns the sample).
Both compute in fp32 and cast back to ``sample.dtype``; ``sigma`` may be a
Python float or a scalar ``mx.array``.
"""

import mlx.core as mx
import pytest

from ltx_core_mlx.components.diffusion_steps import EulerDiffusionStep
from ltx_core_mlx.utils.diffusion import to_denoised, to_velocity


def _sample() -> mx.array:
    return mx.array([[0.5, -1.25, 3.0, 0.0], [2.0, 0.125, -0.75, 4.5]], dtype=mx.float32)


class TestToVelocity:
    def test_matches_the_rectified_flow_definition(self):
        sample = _sample()
        denoised = sample * 0.25 - 0.5
        out = to_velocity(sample, 0.5, denoised)
        assert mx.allclose(out, (sample - denoised) / 0.5, atol=1e-6).item()

    def test_pure_noise_sample_gives_sample_over_sigma(self):
        sample = _sample()
        out = to_velocity(sample, 0.25, mx.zeros_like(sample))
        assert mx.allclose(out, sample * 4.0, atol=1e-6).item()

    def test_scalar_array_sigma_matches_the_float_sigma(self):
        sample = _sample()
        denoised = sample * 0.5 + 1.0
        expected = to_velocity(sample, 0.75, denoised)
        assert mx.array_equal(to_velocity(sample, mx.array(0.75), denoised), expected).item()
        assert mx.array_equal(to_velocity(sample, mx.array([0.75]), denoised), expected).item()

    def test_zero_sigma_raises(self):
        sample = _sample()
        with pytest.raises(ValueError, match=r"Sigma can't be 0\.0"):
            to_velocity(sample, 0.0, sample)
        with pytest.raises(ValueError, match=r"Sigma can't be 0\.0"):
            to_velocity(sample, mx.array(0.0), sample)

    @pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
    def test_output_dtype_follows_the_sample(self, dtype):
        sample = _sample().astype(dtype)
        out = to_velocity(sample, 0.5, sample * 0.5)
        assert out.dtype == dtype
        # fp32 reference, rounded to the sample dtype (the helpers compute in fp32).
        reference = ((sample.astype(mx.float32) - (sample * 0.5).astype(mx.float32)) / 0.5).astype(dtype)
        assert mx.array_equal(out, reference).item()


class TestToDenoised:
    def test_matches_the_rectified_flow_definition(self):
        sample = _sample()
        velocity = sample * 0.5 + 0.25
        out = to_denoised(sample, 0.4, velocity)
        assert mx.allclose(out, sample - 0.4 * velocity, atol=1e-6).item()

    def test_scalar_array_sigma_matches_the_float_sigma(self):
        sample = _sample()
        velocity = sample * 0.5 + 0.25
        expected = to_denoised(sample, 0.4, velocity)
        assert mx.array_equal(to_denoised(sample, mx.array(0.4), velocity), expected).item()

    def test_zero_sigma_returns_the_sample_unchanged(self):
        """No guard here (unlike ``to_velocity``): sigma = 0 is the fully denoised end of the schedule."""
        sample = _sample()
        out = to_denoised(sample, 0.0, mx.ones_like(sample) * 7.0)
        assert mx.array_equal(out, sample).item()

    @pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
    def test_output_dtype_follows_the_sample(self, dtype):
        sample = _sample().astype(dtype)
        velocity = (sample * 0.5 + 0.25).astype(dtype)
        out = to_denoised(sample, 0.4, velocity)
        assert out.dtype == dtype
        reference = (sample.astype(mx.float32) - 0.4 * velocity.astype(mx.float32)).astype(dtype)
        assert mx.array_equal(out, reference).item()


class TestRoundTrip:
    @pytest.mark.parametrize("sigma", [1.0, 0.5, 0.1, 0.01])
    def test_velocity_then_denoised_returns_the_denoised_sample(self, sigma):
        sample = _sample()
        denoised = sample * 0.25 - 0.5
        out = to_denoised(sample, sigma, to_velocity(sample, sigma, denoised))
        assert mx.allclose(out, denoised, atol=1e-5).item()

    @pytest.mark.parametrize("sigma", [1.0, 0.5, 0.1, 0.01])
    def test_denoised_then_velocity_returns_the_velocity(self, sigma):
        sample = _sample()
        velocity = sample * 0.5 + 0.25
        out = to_velocity(sample, sigma, to_denoised(sample, sigma, velocity))
        assert mx.allclose(out, velocity, atol=1e-5).item()


class TestEulerStepUsesTheSameVelocity:
    def test_euler_step_advances_along_to_velocity(self):
        """``EulerDiffusionStep`` is the helpers' only call site: step = sample + v * (sigma_next - sigma)."""
        sample = _sample()
        denoised = sample * 0.25 - 0.5
        sigmas = mx.array([0.8, 0.3, 0.0], dtype=mx.float32)
        out = EulerDiffusionStep().step(sample, denoised, sigmas, 0)
        expected = sample + to_velocity(sample, sigmas[0], denoised) * float(sigmas[1] - sigmas[0])
        assert mx.allclose(out, expected, atol=1e-6).item()
