"""
core/dsp/fde9_classifier.py

Computes five plain-contract RF DSP invariants on complex64 IQ windows and
maps each frame to the nine-valued FDE9/LK9 classification lattice (0x00..0x08).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis

EULER_MASCHERONI = 0.5772156649


def compute_dsp_metrics(iq: np.ndarray) -> dict[str, float]:
    """Compute five core RF invariants on a normalized complex64 IQ window."""
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    if n < 2:
        raise ValueError("IQ frame must contain at least 2 samples.")

    mag = np.abs(iq)
    noise_floor_bias_db = float(
        10.0 * np.log10((np.log(n) + EULER_MASCHERONI) / np.log(2.0))
    )

    # Zero-buffer / USB dropout guard
    if float(np.max(mag)) <= 1e-12:
        return {
            "snr_db": round(-noise_floor_bias_db, 3),
            "spectral_ent": 1.0,
            "kurtosis": 0.0,
            "phase_coherence": 0.0,
            "clipping_ratio": 0.0,
        }

    # 1. ADC rail clipping ratio
    clipping_ratio = float(
        np.mean((np.abs(iq.real) > 0.98) | (np.abs(iq.imag) > 0.98))
    )

    # 2. Normalized Shannon entropy of FFT power spectral density (0.0..1.0)
    psd = np.abs(np.fft.fft(iq)) ** 2
    psd_norm = psd / (np.sum(psd) + 1e-12)
    spectral_ent = float(
        -np.sum(psd_norm * np.log2(psd_norm + 1e-12)) / np.log2(n)
    )

    # 3. Extreme-value debiased peak-to-median PSD SNR in dB (pure AWGN centers at ~0.0 dB)
    median_floor = float(np.median(psd)) + 1e-12
    peak_power = float(np.max(psd)) + 1e-12
    snr_db = float(10.0 * np.log10(peak_power / median_floor) - noise_floor_bias_db)

    # 4. Pearson (non-Fisher) kurtosis of IQ magnitude envelope (Rayleigh AWGN ~ 3.245)
    kurt = (
        0.0
        if float(np.ptp(mag)) <= 1e-12
        else float(scipy_kurtosis(mag, fisher=False))
    )

    # 5. Instantaneous phase coherence (0.0 chaotic .. 1.0 locked)
    phase_diff = np.angle(iq[1:] * np.conj(iq[:-1]))
    phase_coherence = float(np.abs(np.mean(np.exp(1j * phase_diff))))

    return {
        "snr_db": round(snr_db, 3),
        "spectral_ent": round(spectral_ent, 4),
        "kurtosis": round(kurt, 3),
        "phase_coherence": round(phase_coherence, 4),
        "clipping_ratio": round(clipping_ratio, 5),
    }


def classify_fde9(
    iq: np.ndarray, structural_valid: bool = True
) -> tuple[str, str, dict[str, float]]:
    """Map an IQ frame to (fde9_code, fde9_state, metrics) in strict priority order."""
    m = compute_dsp_metrics(iq)

    snr = m["snr_db"]
    ent = m["spectral_ent"]
    kurt = m["kurtosis"]
    coh = m["phase_coherence"]
    clip = m["clipping_ratio"]

    if clip > 0.02:
        return "0x07", "S", m  # Saturated / ADC rail overload
    if kurt > 10.0:
        return "0x08", "X", m  # Extreme / impulsive broadband transient
    if snr < 3.0 and ent > 0.92:
        return "0x00", "N", m  # Null / thermal noise floor
    if snr > 10.0 and ent > 0.85 and coh < 0.25:
        return "0x06", "D", m  # Degraded / wideband interference
    if snr > 12.0 and coh > 0.75 and not structural_valid:
        return "0x02", "F", m  # False / coherent lock failing structural check
    if snr > 12.0 and coh > 0.75 and ent < 0.50:
        return "0x01", "T", m  # True / clean locked carrier
    if snr > 10.0 and 0.35 <= coh <= 0.75:
        return "0x03", "B", m  # Both / co-channel superposition collision
    if 3.0 <= snr <= 10.0 and ent < 0.88:
        return "0x04", "Q", m  # Quasi-True / weak sub-noise structure
    return "0x05", "U", m      # Uncertain / multipath fading fallback


def validate_carrier_structure(iq: np.ndarray, dc_guard_bins: int = 2) -> bool:
    """
    Plain-contract LIVE-mode structural check for coherent carriers.
    Flags RTL-SDR DC-offset / LO-leakage spikes sitting within +-dc_guard_bins
    of bin 0 as structurally invalid (0x02 F) rather than a valid carrier (0x01 T).
    """
    iq = np.asarray(iq, dtype=np.complex64)
    n = len(iq)
    if n < 2 or float(np.max(np.abs(iq))) <= 1e-12:
        return True

    psd = np.abs(np.fft.fft(iq)) ** 2
    peak_bin = int(np.argmax(psd))
    dist_from_dc = min(peak_bin, n - peak_bin)
    return dist_from_dc > dc_guard_bins
