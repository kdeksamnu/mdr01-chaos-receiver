"""Environment-backed runtime configuration for MDR-01."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    """Minimal .env loader that does not override existing environment variables."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def parse_gain_db(raw_value: str) -> float:
    """Strictly parse GAIN_DB as a finite float; reject 'auto' or AGC strings."""
    cleaned = raw_value.strip()
    if cleaned.lower() in {"auto", "agc", "none", ""}:
        raise ValueError(
            f"GAIN_DB must be an explicit numeric dB value; automatic gain ({raw_value!r}) is forbidden."
        )
    try:
        gain = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"GAIN_DB must be a valid float in dB, got {raw_value!r}.") from exc
    if gain != gain or gain in (float("inf"), float("-inf")):
        raise ValueError(f"GAIN_DB must be finite, got {raw_value!r}.")
    return gain


@dataclass(frozen=True)
class ReceiverConfig:
    mode: str = "SYNTHETIC"
    center_freq_hz: int = 915_000_000
    sample_rate_hz: int = 2_048_000
    samples_per_frame: int = 24_576
    gain_db: float = 29.7
    db_path: str = "ash_archive_stratum.db"
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8765

    @property
    def frame_duration_s(self) -> float:
        return self.samples_per_frame / float(self.sample_rate_hz)

    @property
    def cadence_hz(self) -> float:
        return float(self.sample_rate_hz) / float(self.samples_per_frame)

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None) -> "ReceiverConfig":
        if dotenv_path is not None:
            _load_dotenv(Path(dotenv_path))
        else:
            _load_dotenv(Path.cwd() / ".env")

        mode = os.environ.get("MODE", "SYNTHETIC").strip().upper()
        if mode not in {"SYNTHETIC", "LIVE"}:
            raise ValueError(f"Unsupported MODE={mode!r}; expected 'SYNTHETIC' or 'LIVE'.")

        gain_db = parse_gain_db(os.environ.get("GAIN_DB", "29.7"))

        return cls(
            mode=mode,
            center_freq_hz=int(os.environ.get("CENTER_FREQ_HZ", "915000000")),
            sample_rate_hz=int(os.environ.get("SAMPLE_RATE_HZ", "2048000")),
            samples_per_frame=int(os.environ.get("SAMPLES_PER_FRAME", "24576")),
            gain_db=gain_db,
            db_path=os.environ.get("DB_PATH", "ash_archive_stratum.db"),
            gateway_host=os.environ.get("GATEWAY_HOST", "127.0.0.1"),
            gateway_port=int(os.environ.get("GATEWAY_PORT", "8765")),
        )
