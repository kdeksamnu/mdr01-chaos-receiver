"""
core/capture/audio_source.py

Hardware-free acoustic chaos capture source for MDR-01.
Converts real-valued PCM audio (built-in macOS microphone or .wav files) into
complex64 analytic IQ windows via the Hilbert transform so the entire
FDE9/LK9 classifier, Lex I Merkle ledger, FastAPI gateway, and Godot 4 shader
pipeline operate unchanged on real physical sound.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

DEFAULT_AUDIO_SAMPLE_RATE = 48_000
DEFAULT_AUDIO_FRAME_SIZE = 2_048  # ~42.7 ms window @ 48 kHz


def hilbert_to_iq(samples: np.ndarray) -> np.ndarray:
    """Convert a 1-D real audio frame in [-1.0, 1.0] to a complex64 analytic IQ signal.

    Preserves amplitude clipping rails on the real (in-phase) component so
    overdriven microphone/WAV saturation still triggers 0x07 (S).
    """
    real = np.asarray(samples, dtype=np.float32).ravel()
    if real.size < 2:
        raise ValueError("Audio frame must contain at least 2 samples.")
    if float(np.max(np.abs(real))) <= 1e-12:
        return np.zeros(real.size, dtype=np.complex64)

    n = real.size
    x = real.astype(np.float64)
    # Trim FFT-Hilbert boundary ringing on the interior slice so constant-amplitude
    # tones don't produce spurious edge kurtosis spikes while clipping rails remain exact.
    guard = min(64, n // 8)
    z = hilbert(x)
    iq = z[guard : n - guard] if guard > 0 and (n - 2 * guard) >= 2 else z
    return np.asarray(iq, dtype=np.complex64)


class WavAudioSource:
    """Stream normalized complex64 analytic IQ frames from a standard PCM .wav file."""

    def __init__(
        self,
        wav_path: str | Path,
        frame_size: int = DEFAULT_AUDIO_FRAME_SIZE,
        *,
        loop: bool = False,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.frame_size = int(frame_size)
        self.loop = bool(loop)
        if not self.wav_path.is_file():
            raise FileNotFoundError(f"WAV file not found: {self.wav_path}")

        self._wav = wave.open(str(self.wav_path), "rb")
        self.channels = self._wav.getnchannels()
        self.sample_width = self._wav.getsampwidth()
        self.sample_rate_hz = self._wav.getframerate()
        if self.sample_width not in (1, 2, 4):
            self._wav.close()
            raise ValueError(f"Unsupported PCM sample width: {self.sample_width} bytes.")

    def _decode_pcm(self, raw: bytes) -> np.ndarray:
        if self.sample_width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif self.sample_width == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

        if self.channels > 1:
            data = data.reshape(-1, self.channels).mean(axis=1)
        return data

    def read_frame(self, num_samples: int | None = None) -> np.ndarray | None:
        """Read one analytic complex64 IQ frame, or return None at EOF (if loop=False)."""
        n = self.frame_size if num_samples is None else int(num_samples)
        raw = self._wav.readframes(n)
        if not raw:
            if not self.loop:
                return None
            self._wav.rewind()
            raw = self._wav.readframes(n)
            if not raw:
                return None

        pcm = self._decode_pcm(raw)
        if pcm.size < 2:
            return None
        if pcm.size < n:
            if self.loop:
                self._wav.rewind()
            pcm = np.pad(pcm, (0, n - pcm.size))
        return hilbert_to_iq(pcm)

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None

    def __enter__(self) -> "WavAudioSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class MicAudioSource:
    """Live macOS microphone capture source powered by optional `sounddevice`."""

    def __init__(
        self,
        sample_rate_hz: int = DEFAULT_AUDIO_SAMPLE_RATE,
        frame_size: int = DEFAULT_AUDIO_FRAME_SIZE,
        device: int | str | None = None,
    ) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is required for live microphone capture. "
                "Install it with `pip install sounddevice`, or set AUDIO_WAV_PATH=/path/to/file.wav."
            ) from exc

        self.sample_rate_hz = int(sample_rate_hz)
        self.frame_size = int(frame_size)
        self._stream = sd.InputStream(
            samplerate=self.sample_rate_hz,
            channels=1,
            dtype="float32",
            blocksize=self.frame_size,
            device=device,
        )
        self._stream.start()

    def read_frame(self, num_samples: int | None = None) -> np.ndarray:
        n = self.frame_size if num_samples is None else int(num_samples)
        block, _overflow = self._stream.read(n)
        return hilbert_to_iq(block[:, 0])

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "MicAudioSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def write_pcm16_wav(path: str | Path, samples: np.ndarray, sample_rate_hz: int = DEFAULT_AUDIO_SAMPLE_RATE) -> Path:
    """Utility to write normalized float audio [-1.0, 1.0] to a mono 16-bit PCM .wav file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate_hz))
        wf.writeframes(pcm16.tobytes())
    return out
