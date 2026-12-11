"""``AudioProcessor``: the Slaney mel filterbank, the STFT window and ``waveform_to_mel``.

The processor mirrors ``torchaudio.transforms.MelSpectrogram(mel_scale="slaney",
norm="slaney", center=True, pad_mode="reflect", power=1.0)``. These tests pin
what the code does rather than re-deriving the filterbank: geometry, the
non-negativity / single-triangle shape of every band, the area normalization,
the two Slaney regions (linear below 1 kHz, logarithmic above), the periodic
Hann window, and the full waveform -> log-mel chain against an independent
NumPy reference. Inputs are tiny, so no weights and no large arrays are needed.
"""

import mlx.core as mx
import numpy as np
import pytest

from ltx_core_mlx.model.audio_vae.processor import AudioProcessor

LOG_FLOOR = float(np.log(1e-5))


def _filterbank(**kwargs) -> np.ndarray:
    return np.array(AudioProcessor(**kwargs).mel_basis)


def _is_single_triangle(row: np.ndarray) -> bool:
    """True when ``row`` rises at most once and then falls at most once (ignoring flat zero stretches)."""
    steps = np.diff(row)
    steps = steps[steps != 0]
    return int((np.diff(np.sign(steps)) != 0).sum()) <= 1


class TestMelFilterbank:
    def test_default_shape_and_dtype(self):
        basis = AudioProcessor().mel_basis
        assert basis.shape == (64, 1024 // 2 + 1)
        assert basis.dtype == mx.float32

    def test_custom_shape(self):
        assert _filterbank(sample_rate=8000, n_fft=64, n_mels=16).shape == (16, 33)

    def test_weights_are_non_negative_and_every_band_has_support(self):
        basis = _filterbank()
        assert basis.min() >= 0.0
        assert (basis.sum(axis=1) > 0.0).all()

    def test_peak_bin_increases_with_the_band_index(self):
        basis = _filterbank()
        assert (np.diff(basis.argmax(axis=1)) > 0).all()

    def test_every_band_is_a_single_triangle(self):
        basis = _filterbank()
        assert all(_is_single_triangle(row) for row in basis)

    def test_nothing_outside_f_min_and_f_max(self):
        basis = _filterbank(f_min=100.0, f_max=4000.0)
        freqs = np.linspace(0.0, 8000.0, basis.shape[1])
        outside = (freqs < 100.0) | (freqs > 4000.0)
        assert basis[:, outside].max() == 0.0
        assert basis.max() > 0.0

    def test_area_normalization_peaks_at_two_over_the_bandwidth(self):
        """Slaney area normalization: a filter's height is ``2 / (upper - lower)``.

        With a single band the triangle spans ``f_min .. f_max`` exactly, so its
        height is ``2 / (f_max - f_min)``; the FFT bins sample it slightly off
        the apex, hence the 1 % tolerance.
        """
        basis = _filterbank(n_mels=1)
        assert basis.max() == pytest.approx(2.0 / 8000.0, rel=1e-2)

    def test_below_1khz_the_bands_are_uniformly_spaced_in_hz(self):
        """Slaney mel is linear below 1 kHz: equal mel steps are equal Hz steps."""
        basis = _filterbank(n_mels=8, f_min=0.0, f_max=1000.0)
        spacing = np.diff(basis.argmax(axis=1))
        assert spacing.max() - spacing.min() <= 1

    def test_above_1khz_the_band_spacing_grows(self):
        """Slaney mel is logarithmic above 1 kHz: equal mel steps are growing Hz steps."""
        basis = _filterbank(n_mels=8, f_min=2000.0, f_max=8000.0)
        spacing = np.diff(basis.argmax(axis=1))
        assert (np.diff(spacing) > 0).all()


class TestWindow:
    def test_is_a_periodic_hann_window(self):
        n_fft = 1024
        window = np.array(AudioProcessor(n_fft=n_fft).window)
        assert window.shape == (n_fft,)
        assert window[0] == 0.0
        assert window[n_fft // 2] == pytest.approx(1.0, abs=1e-6)
        expected = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
        assert np.allclose(window, expected, atol=1e-6)


class TestWaveformToMel:
    @pytest.mark.parametrize("num_samples", [1024, 1600, 16000])
    def test_frame_count_for_a_2d_input(self, num_samples):
        """center=True: one frame per hop plus the trailing one, i.e. ``T // hop + 1``."""
        mel = AudioProcessor().waveform_to_mel(mx.zeros((1, num_samples)))
        assert mel.shape == (1, num_samples // 160 + 1, 64)
        assert mel.dtype == mx.float32

    def test_keeps_the_channel_axis_for_a_3d_input(self):
        mel = AudioProcessor().waveform_to_mel(mx.zeros((2, 2, 1600)))
        assert mel.shape == (2, 2, 11, 64)

    def test_batches_and_channels_are_independent(self):
        rng = np.random.default_rng(0)
        waveform = mx.array(rng.standard_normal((2, 2, 1600)).astype(np.float32))
        mel = AudioProcessor().waveform_to_mel(waveform)
        single = AudioProcessor().waveform_to_mel(waveform[1, 0][None])
        assert np.allclose(np.array(mel[1, 0]), np.array(single[0]), atol=1e-5)

    def test_silence_maps_to_the_log_floor(self):
        mel = np.array(AudioProcessor().waveform_to_mel(mx.zeros((1, 2, 1600))))
        assert np.isfinite(mel).all()
        assert np.allclose(mel, LOG_FLOOR, atol=1e-5)

    def test_a_1khz_tone_lands_in_the_band_that_responds_to_1khz(self):
        processor = AudioProcessor()
        basis = np.array(processor.mel_basis)
        bin_1khz = round(1000.0 / (16000 / 2) * (basis.shape[1] - 1))  # == 64
        expected_band = int(basis[:, bin_1khz].argmax())  # == 21: 1 kHz sits at that band's apex

        t = np.arange(16000) / 16000.0
        tone = mx.array(np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32))[None]
        mel = np.array(processor.waveform_to_mel(tone))[0]

        assert expected_band == 21
        assert int(mel.mean(axis=0).argmax()) == expected_band
        assert mel.max() > LOG_FLOOR + 5.0

    @pytest.mark.parametrize("position", [4000, 8000, 7999])
    def test_frames_are_centred_on_the_hop_grid(self, position):
        """A unit impulse peaks in the frame whose window centre is nearest: frame ``round(pos / hop)``."""
        waveform = np.zeros(16000, dtype=np.float32)
        waveform[position] = 1.0
        mel = np.array(AudioProcessor().waveform_to_mel(mx.array(waveform)[None]))[0]
        energy = mel.max(axis=1)
        assert int(energy.argmax()) == round(position / 160)

    def test_matches_an_independent_numpy_reference(self):
        """Full chain: reflect padding, framing, Hann window, rFFT magnitude, mel projection, log floor."""
        processor = AudioProcessor(sample_rate=8000, n_fft=16, hop_length=8, n_mels=4, f_min=0.0, f_max=4000.0)
        signal = np.random.default_rng(0).standard_normal(64).astype(np.float32)
        got = np.array(processor.waveform_to_mel(mx.array(signal)[None]))[0]

        pad = processor.n_fft // 2
        padded = np.concatenate([signal[1 : pad + 1][::-1], signal, signal[-(pad + 1) : -1][::-1]])
        num_frames = (len(padded) - processor.n_fft) // processor.hop_length + 1
        indices = np.arange(processor.n_fft)[None, :] + np.arange(num_frames)[:, None] * processor.hop_length
        frames = padded[indices] * np.array(processor.window)
        magnitude = np.abs(np.fft.rfft(frames, axis=-1))
        expected = np.log(np.maximum(magnitude @ np.array(processor.mel_basis).T, 1e-5))

        assert got.shape == expected.shape == (num_frames, 4)
        assert np.allclose(got, expected, atol=5e-3, rtol=1e-3)

    @pytest.mark.parametrize("length", [0, 1, 512])
    def test_short_waveform_raises_value_error(self, length):
        """G29: waveforms of length <= n_fft // 2 cannot be reflect-padded and must raise ValueError."""
        processor = AudioProcessor(n_fft=1024)
        with pytest.raises(ValueError, match="must be greater than n_fft // 2"):
            processor.waveform_to_mel(mx.zeros((1, length)))
