"""
core/capture/sdr_source.py

Plain-contract RTL-SDR Blog V4 capture wrapper.
Enforces manual float gain (IF AGC disabled) for repeatable power metrics.
"""

from __future__ import annotations

import numpy as np
from rtlsdr import RtlSdr


class SdrCaptureSource:
    def __init__(
        self,
        center_freq_hz: int = 915_000_000,
        sample_rate_hz: int = 2_048_000,
        gain_db: float = 20.7,
    ) -> None:
        if isinstance(gain_db, str) and gain_db.strip().lower() == "auto":
            raise ValueError("Manual float gain_db is required; 'auto' AGC is forbidden.")

        self.center_freq_hz = int(center_freq_hz)
        self.sample_rate_hz = int(sample_rate_hz)
        self.gain_db = float(gain_db)

        self._sdr = RtlSdr()
        self._sdr.sample_rate = self.sample_rate_hz
        self._sdr.center_freq = self.center_freq_hz
        self._sdr.gain = self.gain_db

    def read_frame(self, num_samples: int = 24_576) -> np.ndarray:
        """Read a single normalized complex64 IQ window."""
        samples = self._sdr.read_samples(num_samples)
        return np.asarray(samples, dtype=np.complex64)

    def close(self) -> None:
        if self._sdr is not None:
            self._sdr.close()
            self._sdr = None

    def __enter__(self) -> "SdrCaptureSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
