"""Core RF DSP metrics computed from a complex64 IQ frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis as scipy_kurtosis

_EPS = 1e-18


@dataclass(frozen=True)
class DspMetrics:
    snr_db: float
    spectral_ent: float
    kurtosis: float
    phase_coherence: float
    clipping_ratio: float
    mean_power_db: float
    num_peaks: int
    frame_valid: bool

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "snr_db": round(self.snr_db, 4),
            "spectral_ent": round(self.spectral_ent, 6),
            "kurtosis": round(self.kurtosis, 4),
            "phase_coherence": round(self.phase_coherence, 6),
            "clipping_ratio": round(self.clipping_ratio, 6),
            "mean_power_db": round(self.mean_power_db, 4),
            "num_peaks": int(self.num_peaks),
            "frame_valid": bool(self.frame_valid),
        }


def compute_metrics(
    samples: np.ndarray,
    *,
    clip_threshold: float = 0.98,
    structural_valid: bool = True,
) -> DspMetrics:
    """Compute RF DSP metrics from a 1-D complex64 IQ array.

    Parameters
    ----------
    samples:
        Complex IQ window normalized to [-1.0, 1.0].
    clip_threshold:
        Rail overload threshold per I/Q component (default 0.98 per contract).
    structural_valid:
        Result of preamble/CRC structural validation (distinguishes 0x01 T vs 0x02 F).
    """
    iq = np.asarray(samples, dtype=np.complex64).ravel()
    if iq.size == 0:
        return DspMetrics(
            snr_db=0.0,
            spectral_ent=1.0,
            kurtosis=1.0,
            phase_coherence=0.0,
            clipping_ratio=0.0,
            mean_power_db=-120.0,
            num_peaks=0,
            frame_valid=bool(structural_valid),
        )

    # 1. Clipping ratio (samples where |I| > 0.98 or |Q| > 0.98).
    clipped = (np.abs(iq.real) > clip_threshold) | (np.abs(iq.imag) > clip_threshold)
    clipping_ratio = float(np.mean(clipped))

    # 2. Mean signal power in dBFS.
    mag = np.abs(iq).astype(np.float64)
    mean_power = float(np.mean(mag * mag))
    mean_power_db = float(10.0 * np.log10(max(mean_power, _EPS)))

    # 3. Pearson (non-Fisher) kurtosis of IQ magnitude envelope.
    if float(np.var(mag)) < _EPS:
        kurt = 1.0
    else:
        kurt_val = float(scipy_kurtosis(mag, fisher=False, bias=True))
        kurt = kurt_val if np.isfinite(kurt_val) else 1.0

    # 4. Windowed FFT power spectrum, normalized Shannon spectral entropy, SNR, and peaks.
    centered = iq.astype(np.complex128) - np.mean(iq.astype(np.complex128))
    window = np.hanning(iq.size)
    spectrum = np.fft.fft(centered * window)
    power = np.abs(spectrum) ** 2
    total_spec_power = float(np.sum(power))

    if total_spec_power <= _EPS:
        spectral_ent = 1.0
        snr_db = 0.0
        num_peaks = 0
    else:
        prob = power / total_spec_power
        spectral_ent = float(
            -np.sum(prob * np.log2(prob + _EPS)) / np.log2(float(prob.size))
        )
        spectral_ent = float(np.clip(spectral_ent, 0.0, 1.0))

        # Peak-to-median FFT PSD ratio in dB (normalized for exponential bin median).
        noise_median = float(np.median(power))
        noise_mean_est = max(noise_median / np.log(2.0), _EPS)
        peak_power = float(np.max(power))
        snr_db = float(10.0 * np.log10(max(peak_power / noise_mean_est, _EPS)))

        peak_height = noise_mean_est * (10.0 ** 1.8)
        min_distance = max(32, iq.size // 256)
        peaks, _ = find_peaks(power, height=peak_height, distance=min_distance)
        num_peaks = int(peaks.size)

    # 5. Phase coherence: abs(mean(exp(1j * angle(iq[1:] * conj(iq[:-1]))))).
    if iq.size < 2:
        phase_coherence = 0.0
    else:
        prod = iq[1:].astype(np.complex128) * np.conj(iq[:-1].astype(np.complex128))
        mags = np.abs(prod)
        valid = mags > _EPS
        if not np.any(valid):
            phase_coherence = 0.0
        else:
            unit_steps = prod[valid] / mags[valid]
            phase_coherence = float(np.clip(np.abs(np.mean(unit_steps)), 0.0, 1.0))

    return DspMetrics(
        snr_db=snr_db,
        spectral_ent=spectral_ent,
        kurtosis=kurt,
        phase_coherence=phase_coherence,
        clipping_ratio=clipping_ratio,
        mean_power_db=mean_power_db,
        num_peaks=num_peaks,
        frame_valid=bool(structural_valid),
    )
