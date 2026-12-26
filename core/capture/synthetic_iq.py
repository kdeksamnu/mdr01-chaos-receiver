"""
core/capture/synthetic_iq.py

Deterministic 9-state RF IQ signal generator for testing the MDR-01
FDE9/LK9 DSP classifier and Lex I Merkle ledger without SDR hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

DEFAULT_SAMPLE_RATE = 2_048_000
DEFAULT_NUM_SAMPLES = 24_576  # ~12.0 ms @ 2.048 MSPS (~83.3 Hz / ML84_RING aligned)


@dataclass(frozen=True)
class SyntheticFrame:
    fde9_code: str
    fde9_state: str
    description: str
    iq: np.ndarray
    structural_valid: bool = True


def _time_axis(n: int, fs: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / float(fs)


def _awgn(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    return sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)


def gen_0x00_null(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 100
) -> SyntheticFrame:
    """0x00 N — Thermal noise floor (debiased SNR ~0 dB, high spectral entropy)."""
    rng = np.random.default_rng(seed)
    iq = _awgn(rng, n, sigma=0.04)
    return SyntheticFrame("0x00", "N", "Thermal noise floor / dead air", iq.astype(np.complex64))


def gen_0x01_true(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 101
) -> SyntheticFrame:
    """0x01 T — Clean locked narrowband carrier."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    carrier = 0.55 * np.exp(1j * 2.0 * np.pi * 125_000.0 * t)
    iq = carrier + _awgn(rng, n, sigma=0.015)
    return SyntheticFrame("0x01", "T", "Clean locked narrowband carrier", iq.astype(np.complex64))


def gen_0x02_false(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 102
) -> SyntheticFrame:
    """0x02 F — Coherent carrier failing structural/CRC check."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    carrier = -0.55 * np.exp(1j * 2.0 * np.pi * 125_000.0 * t)
    iq = carrier + _awgn(rng, n, sigma=0.015)
    return SyntheticFrame(
        "0x02", "F", "Coherent carrier failing structural/CRC check",
        iq.astype(np.complex64), structural_valid=False
    )


def gen_0x03_both(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 103
) -> SyntheticFrame:
    """0x03 B — Co-channel superposition collision (balanced amplitudes break FM capture)."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    sig_a = 0.40 * np.exp(1j * 2.0 * np.pi * 90_000.0 * t)
    sig_b = 0.38 * np.exp(1j * 2.0 * np.pi * -260_000.0 * t + 1j * 0.7)
    iq = sig_a + sig_b + _awgn(rng, n, sigma=0.02)
    return SyntheticFrame("0x03", "B", "Co-channel two-carrier collision", iq.astype(np.complex64))


def gen_0x04_quasi(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 104
) -> SyntheticFrame:
    """0x04 Q — Weak spread-spectrum LoRa-like linear chirp (debiased SNR ~8 dB, ent < 0.88)."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    bw = 125_000.0
    duration = n / float(fs)
    chirp_phase = 2.0 * np.pi * (-bw / 2.0 * t + (bw / (2.0 * duration)) * (t ** 2))
    weak_chirp = 0.145 * np.exp(1j * chirp_phase)
    iq = weak_chirp + _awgn(rng, n, sigma=0.10)
    return SyntheticFrame("0x04", "Q", "Weak sub-noise spread-spectrum chirp", iq.astype(np.complex64))


def gen_0x05_uncertain(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 105
) -> SyntheticFrame:
    """0x05 U — Severe multipath fading and Doppler smear (low coherence, moderate entropy)."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    iq = np.zeros(n, dtype=np.complex128)
    for _ in range(6):
        f_doppler = rng.uniform(-850_000.0, 850_000.0)
        phase_walk = np.cumsum(rng.normal(0.0, 0.65, size=n))
        amp = rng.uniform(0.08, 0.16)
        iq += amp * np.exp(1j * (2.0 * np.pi * f_doppler * t + phase_walk))
    iq += _awgn(rng, n, sigma=0.06)
    return SyntheticFrame("0x05", "U", "Severe multipath fading / Doppler smear", iq.astype(np.complex64))


def gen_0x06_degraded(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 106
) -> SyntheticFrame:
    """0x06 D — Wideband barrage jamming / microwave leakage."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    wideband_jam = _awgn(rng, n, sigma=0.38)
    leakage_ridge = 0.08 * np.exp(1j * 2.0 * np.pi * 410_000.0 * t)
    iq = np.clip((wideband_jam + leakage_ridge).real, -0.95, 0.95) + 1j * np.clip(
        (wideband_jam + leakage_ridge).imag, -0.95, 0.95
    )
    return SyntheticFrame("0x06", "D", "Wideband interference / microwave leakage", iq.astype(np.complex64))


def gen_0x07_saturated(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 107
) -> SyntheticFrame:
    """0x07 S — ADC rail overload / RF self-loop saturation (clipping_ratio > 0.02)."""
    rng = np.random.default_rng(seed)
    t = _time_axis(n, fs)
    overdriven = 1.65 * np.exp(1j * 2.0 * np.pi * 80_000.0 * t) + _awgn(rng, n, sigma=0.05)
    iq = np.clip(overdriven.real, -1.0, 1.0) + 1j * np.clip(overdriven.imag, -1.0, 1.0)
    return SyntheticFrame("0x07", "S", "ADC rail saturation / self-loop overload", iq.astype(np.complex64))


def gen_0x08_extreme(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE, seed: int = 108
) -> SyntheticFrame:
    """0x08 X — Impulsive non-Gaussian transient / EMP burst (kurtosis >> 10)."""
    rng = np.random.default_rng(seed)
    iq = _awgn(rng, n, sigma=0.025)
    for idx in (3000, 9500, 15200, 21000):
        iq[idx : idx + 3] = (0.82 + 0.45j)
    return SyntheticFrame("0x08", "X", "Impulsive broadband transient / EMP burst", iq.astype(np.complex64))


STATE_GENERATORS: dict[str, Callable[..., SyntheticFrame]] = {
    "N": gen_0x00_null,
    "T": gen_0x01_true,
    "F": gen_0x02_false,
    "B": gen_0x03_both,
    "Q": gen_0x04_quasi,
    "U": gen_0x05_uncertain,
    "D": gen_0x06_degraded,
    "S": gen_0x07_saturated,
    "X": gen_0x08_extreme,
}


def generate_all_states(
    n: int = DEFAULT_NUM_SAMPLES, fs: int = DEFAULT_SAMPLE_RATE
) -> list[SyntheticFrame]:
    """Return one deterministic SyntheticFrame for each of the 9 FDE9/LK9 states."""
    return [fn(n=n, fs=fs) for fn in STATE_GENERATORS.values()]
