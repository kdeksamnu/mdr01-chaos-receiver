"""
core/clean_audio.py

Universal audio cleanup CLI built on top of the MDR-01 FDE9/LK9 classifier.
Supports any audio/video container (via ffmpeg) and native PCM .wav files.

Removal stages driven by FDE9/LK9 frame analysis:
  1. Clicks, pops, claps, mic bumps (0x08 X) -> local spike detection + linear interpolation
  2. Steady hum / buzz / whine     (0x01 T) -> surgical zero-phase IIR notch filters
  3. Room hiss / fan noise         (0x06 D) -> STFT spectral subtraction with smooth floor
  4. Dead air / silence            (0x00 N) -> mute (default), trim, or keep

Usage:
    python3 -m core.clean_audio input.m4a output.wav
    python3 -m core.clean_audio input.wav output.wav --silence trim --notch-q 35
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import filtfilt, iirnotch, istft, stft

from core.capture.audio_source import hilbert_to_iq, write_pcm16_wav
from core.dsp.fde9_classifier import classify_fde9
from core.ledger.wal_ledger import append_stratum, init_ledger

DEFAULT_FRAME_SIZE = 2_048


@dataclass
class CleanReport:
    input_path: str
    output_path: str
    sample_rate_hz: int
    duration_in_s: float
    duration_out_s: float
    frame_size: int
    states_before: dict[str, int] = field(default_factory=dict)
    states_after: dict[str, int] = field(default_factory=dict)
    declick_events: int = 0
    declick_samples: int = 0
    notched_freqs_hz: list[float] = field(default_factory=list)
    hiss_frames_profiled: int = 0
    silence_frames_muted: int = 0
    silence_seconds_trimmed: float = 0.0
    rms_in_db: float = -120.0
    rms_out_db: float = -120.0

    def format(self) -> str:
        lines = [
            "=== MDR-01 AUDIO CLEANUP REPORT ===",
            f"Input         : {self.input_path} ({self.duration_in_s:.2f}s @ {self.sample_rate_hz} Hz)",
            f"Output        : {self.output_path} ({self.duration_out_s:.2f}s)",
            f"RMS Level     : {self.rms_in_db:.2f} dBFS -> {self.rms_out_db:.2f} dBFS",
            f"De-click (X)  : {self.declick_events} bursts ({self.declick_samples} samples interpolated)",
            f"Notched (T)   : {self.notched_freqs_hz if self.notched_freqs_hz else 'none'}",
            f"Hiss Prof (D) : {self.hiss_frames_profiled} noise frames used for spectral gate",
            f"Silence (N)   : {self.silence_frames_muted} frames muted, {self.silence_seconds_trimmed:.2f}s trimmed",
            f"States Before : {dict(sorted(self.states_before.items()))}",
            f"States After  : {dict(sorted(self.states_after.items()))}",
        ]
        return "\n".join(lines)


def _rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        fs = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes.")

    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data.astype(np.float32), int(fs)


def load_audio_any(path: str | Path, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load any audio/video file into mono float32 samples in [-1.0, 1.0]."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")

    if src.suffix.lower() == ".wav" and target_sample_rate is None:
        return _read_wav_mono(src)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        if src.suffix.lower() == ".wav":
            return _read_wav_mono(src)
        raise RuntimeError(
            "ffmpeg is required to decode non-WAV audio/video formats. "
            "Install it with `brew install ffmpeg`."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = Path(tmp) / "decoded.wav"
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-ac", "1"]
        if target_sample_rate is not None:
            cmd += ["-ar", str(int(target_sample_rate))]
        cmd += ["-c:a", "pcm_s16le", str(tmp_wav)]
        try:
            subprocess.run(cmd, check=True, timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"ffmpeg timed out after 60s decoding {src}. "
                "On macOS this usually means the file is evicted to iCloud Drive "
                "or waiting on a Documents permission prompt."
            ) from exc
        return _read_wav_mono(tmp_wav)


def save_audio_any(path: str | Path, samples: np.ndarray, sample_rate_hz: int) -> Path:
    """Save mono float32 samples to .wav natively or any container supported by ffmpeg."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.suffix.lower() == ".wav":
        return write_pcm16_wav(dst, samples, sample_rate_hz=sample_rate_hz)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"ffmpeg is required to encode output format {dst.suffix!r}. "
            "Use a .wav output path or install ffmpeg."
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_wav = Path(tmp) / "cleaned.wav"
        write_pcm16_wav(tmp_wav, samples, sample_rate_hz=sample_rate_hz)
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_wav),
            str(dst),
        ]
        subprocess.run(cmd, check=True)
    return dst


def classify_frames(samples: np.ndarray, frame_size: int) -> list[str]:
    """Classify sequential non-overlapping audio frames using FDE9/LK9."""
    states: list[str] = []
    n = samples.size
    for start in range(0, n, frame_size):
        chunk = samples[start : start + frame_size]
        if chunk.size < 16:
            states.append("N")
            continue
        _, state, _ = classify_fde9(hilbert_to_iq(chunk))
        states.append(state)
    return states


def remove_clicks(
    samples: np.ndarray,
    frame_states: list[str],
    frame_size: int,
    sigma_mult: float = 6.0,
    margin: int = 2,
) -> tuple[np.ndarray, int, int]:
    """De-click impulsive transient bursts (0x08 X) via local linear interpolation."""
    out = samples.astype(np.float64, copy=True)
    n = out.size
    events = 0
    replaced_total = 0

    for idx, state in enumerate(frame_states):
        if state != "X":
            continue
        start = idx * frame_size
        end = min(n, start + frame_size)
        seg = out[start:end]
        if seg.size < 8:
            continue

        # Second-difference high-pass emphasizes 1..3 sample clicks/pops while
        # cancelling slow hum and voice waveforms that would inflate raw MAD.
        d2 = np.diff(seg, n=2, prepend=seg[0], append=seg[-1])
        med_d2 = float(np.median(d2))
        abs_dev = np.abs(d2 - med_d2)
        mad = float(np.median(abs_dev)) * 1.4826
        thresh = max(sigma_mult * mad, 0.08)
        spike_mask = abs_dev > thresh
        if not np.any(spike_mask):
            continue

        # Expand each detected spike slightly to include transient ring-down.
        indices = np.flatnonzero(spike_mask)
        runs: list[tuple[int, int]] = []
        run_s = int(indices[0])
        run_e = int(indices[0])
        for pos in indices[1:]:
            p = int(pos)
            if p <= run_e + 2 * margin + 1:
                run_e = p
            else:
                runs.append((max(0, start + run_s - margin), min(n - 1, start + run_e + margin)))
                run_s = p
                run_e = p
        runs.append((max(0, start + run_s - margin), min(n - 1, start + run_e + margin)))

        for a, b in runs:
            left_idx = max(0, a - 1)
            right_idx = min(n - 1, b + 1)
            left_val = out[left_idx]
            right_val = out[right_idx]
            if a == 0:
                out[a : b + 1] = right_val
            elif b == n - 1:
                out[a : b + 1] = left_val
            else:
                out[a : b + 1] = np.linspace(left_val, right_val, num=b - a + 1)
            events += 1
            replaced_total += b - a + 1

    return out.astype(np.float32), events, replaced_total


def detect_persistent_hum_freqs(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_states: list[str],
    frame_size: int,
    *,
    max_notches: int = 4,
    prominence_db: float = 20.0,
) -> list[float]:
    """Identify persistent narrowband hum/buzz/whine peaks suitable for surgical notching."""
    n = samples.size
    if n < frame_size:
        return []

    win_len = min(n, max(frame_size, 4096))
    hop = win_len // 2
    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sample_rate_hz))

    # Build a per-bin persistence count across overlapping STFT windows.
    active_counts = np.zeros(freqs.size, dtype=np.int32)
    total_windows = 0
    for start in range(0, max(1, n - win_len + 1), hop):
        seg = samples[start : start + win_len]
        if seg.size < win_len:
            break
        if float(np.max(np.abs(seg))) <= 1e-5:
            continue
        mag_sq = np.abs(np.fft.rfft(seg * window)) ** 2
        floor = float(np.median(mag_sq)) + 1e-18
        ratio_db = 10.0 * np.log10((mag_sq + 1e-18) / floor)
        active_counts += (ratio_db >= prominence_db).astype(np.int32)
        total_windows += 1

    if total_windows == 0:
        return []

    # Require the tone to be present in at least 60% of non-silent windows (or >= 1
    # when the clip is only a single window classified as 0x01 T).
    if total_windows == 1:
        min_hits = 1 if ("T" in frame_states) else 2
    else:
        min_hits = max(2, int(np.ceil(0.60 * total_windows)))

    candidate_bins = np.flatnonzero(active_counts >= min_hits)
    if candidate_bins.size == 0:
        return []

    # Group adjacent bins and pick the strongest peak per group.
    mean_psd = np.abs(np.fft.rfft(samples[:win_len] * window)) ** 2
    if total_windows > 1:
        acc = np.zeros_like(mean_psd)
        for start in range(0, max(1, n - win_len + 1), hop):
            seg = samples[start : start + win_len]
            if seg.size == win_len:
                acc += np.abs(np.fft.rfft(seg * window)) ** 2
        mean_psd = acc / float(total_windows)

    groups: list[list[int]] = [[int(candidate_bins[0])]]
    for b in candidate_bins[1:]:
        bi = int(b)
        if bi - groups[-1][-1] <= 3:
            groups[-1].append(bi)
        else:
            groups.append([bi])

    peaks: list[tuple[float, float]] = []
    nyquist = 0.5 * float(sample_rate_hz)
    df = float(sample_rate_hz) / float(win_len)
    log_psd = np.log(mean_psd + 1e-18)
    for g in groups:
        best_bin = max(g, key=lambda idx: float(mean_psd[idx]))
        # 3-point parabolic log-magnitude interpolation gives sub-bin frequency accuracy
        # (~+-0.05 Hz) so high-Q surgical notches hit 50/60/120 Hz hum dead-center.
        if 0 < best_bin < mean_psd.size - 1:
            alpha = float(log_psd[best_bin - 1])
            beta = float(log_psd[best_bin])
            gamma = float(log_psd[best_bin + 1])
            denom = alpha - 2.0 * beta + gamma
            delta = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-12 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            f_hz = (float(best_bin) + delta) * df
        else:
            f_hz = float(freqs[best_bin])
        if 20.0 <= f_hz <= nyquist - 50.0:
            peaks.append((float(mean_psd[best_bin]), f_hz))

    peaks.sort(key=lambda item: item[0], reverse=True)
    return [round(f, 2) for _, f in peaks[:max_notches]]


def apply_notch_filters(
    samples: np.ndarray,
    sample_rate_hz: int,
    notch_freqs_hz: list[float],
    quality: float = 30.0,
) -> np.ndarray:
    """Apply zero-phase surgical IIR notch filters for each detected hum/whine tone."""
    out = samples.astype(np.float64, copy=True)
    for f0 in notch_freqs_hz:
        b, a = iirnotch(w0=f0, Q=quality, fs=float(sample_rate_hz))
        if out.size > 3 * max(len(a), len(b)):
            out = filtfilt(b, a, out)
    return out.astype(np.float32)


def reduce_hiss(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_states: list[str],
    frame_size: int,
    *,
    strength: float = 1.6,
    spectral_floor: float = 0.08,
) -> tuple[np.ndarray, int]:
    """Gentle STFT spectral subtraction profiled from quiet/noise frames (0x00 N, 0x06 D)."""
    n = samples.size
    nperseg = min(1024, max(256, n // 4))
    noverlap = int(nperseg * 0.75)

    _, _, zxx = stft(samples.astype(np.float64), fs=sample_rate_hz, nperseg=nperseg, noverlap=noverlap)
    mag = np.abs(zxx)
    phase = np.angle(zxx)

    # Identify STFT columns that overlap 0x00 N or 0x06 D frames.
    stft_hop = nperseg - noverlap
    noise_cols: list[int] = []
    for col in range(mag.shape[1]):
        sample_idx = min(n - 1, col * stft_hop)
        frame_idx = min(len(frame_states) - 1, sample_idx // frame_size)
        if frame_states[frame_idx] in {"D", "N"}:
            col_energy = float(np.mean(mag[:, col] ** 2))
            if col_energy > 1e-12:
                noise_cols.append(col)

    if not noise_cols:
        return samples.astype(np.float32, copy=True), 0

    # Require enough non-silent noise frames; otherwise skip subtraction so clean
    # tones/speech are never hollowed out.
    if len(noise_cols) < 2 and "D" not in frame_states:
        return samples.astype(np.float32, copy=True), 0

    noise_profile = np.median(mag[:, noise_cols], axis=1, keepdims=True)
    # Apply gentle over-subtraction with a non-zero floor to avoid musical noise.
    sub_mag = np.maximum(mag - strength * noise_profile, spectral_floor * mag)
    cleaned_zxx = sub_mag * np.exp(1j * phase)
    _, reconstructed = istft(cleaned_zxx, fs=sample_rate_hz, nperseg=nperseg, noverlap=noverlap)
    reconstructed = reconstructed[:n]
    if reconstructed.size < n:
        reconstructed = np.pad(reconstructed, (0, n - reconstructed.size))
    return reconstructed.astype(np.float32), len(noise_cols)


def handle_silence(
    samples: np.ndarray,
    sample_rate_hz: int,
    frame_states: list[str],
    frame_size: int,
    mode: str = "mute",
    rms_silence_db: float = -48.0,
) -> tuple[np.ndarray, int, float]:
    """Mute or trim dead-air frames (0x00 N or below rms_silence_db)."""
    if mode == "keep":
        return samples, 0, 0.0

    out = samples.astype(np.float32, copy=True)
    n = out.size
    muted_frames = 0
    keep_mask = np.ones(n, dtype=bool)
    fade_len = min(64, frame_size // 8)

    for idx, state in enumerate(frame_states):
        start = idx * frame_size
        end = min(n, start + frame_size)
        seg = out[start:end]
        if seg.size == 0:
            continue
        is_silent = state == "N" or _rms_db(seg) <= rms_silence_db
        if not is_silent:
            continue
        muted_frames += 1
        if mode == "mute":
            seg[:] = 0.0
            # Apply short fade edges to avoid clicks at mute boundaries.
            if start > 0 and fade_len > 0:
                f_start = max(0, start - fade_len)
                out[f_start:start] *= np.linspace(1.0, 0.0, start - f_start, dtype=np.float32)
            if end < n and fade_len > 0:
                f_end = min(n, end + fade_len)
                out[end:f_end] *= np.linspace(0.0, 1.0, f_end - end, dtype=np.float32)
        elif mode == "trim":
            keep_mask[start:end] = False

    if mode == "trim":
        trimmed_samples = int(n - np.sum(keep_mask))
        trimmed_s = trimmed_samples / float(sample_rate_hz)
        kept = out[keep_mask]
        return kept, muted_frames, trimmed_s

    return out, muted_frames, 0.0


def clean_audio_array(
    samples: np.ndarray,
    sample_rate_hz: int,
    *,
    input_label: str = "<array>",
    output_label: str = "<array>",
    frame_size: int = DEFAULT_FRAME_SIZE,
    enable_declick: bool = True,
    enable_notch: bool = True,
    enable_hiss: bool = True,
    silence_mode: str = "mute",
    notch_q: float = 30.0,
    hiss_strength: float = 1.6,
    max_notches: int = 4,
    ledger_db: str | None = None,
) -> tuple[np.ndarray, CleanReport]:
    """Run full MDR-01 FDE9/LK9-guided cleanup pipeline on mono float32 audio."""
    work = np.asarray(samples, dtype=np.float32).ravel()
    rms_in = _rms_db(work)
    dur_in = work.size / float(sample_rate_hz)

    states_before = classify_frames(work, frame_size)
    report = CleanReport(
        input_path=input_label,
        output_path=output_label,
        sample_rate_hz=int(sample_rate_hz),
        duration_in_s=dur_in,
        duration_out_s=dur_in,
        frame_size=frame_size,
        states_before=dict(Counter(states_before)),
        rms_in_db=rms_in,
    )

    # 1. Remove clicks / pops / claps (0x08 X)
    if enable_declick:
        work, ev, repl = remove_clicks(work, states_before, frame_size)
        report.declick_events = ev
        report.declick_samples = repl

    # 2. Surgical notch filter for steady hum / buzz / whine (0x01 T)
    if enable_notch:
        post_click_states = classify_frames(work, frame_size)
        freqs = detect_persistent_hum_freqs(
            work, sample_rate_hz, post_click_states, frame_size, max_notches=max_notches
        )
        if freqs:
            work = apply_notch_filters(work, sample_rate_hz, freqs, quality=notch_q)
            report.notched_freqs_hz = freqs

    # 3. Gentle spectral subtraction for broadband room hiss / fan noise (0x06 D)
    if enable_hiss:
        post_notch_states = classify_frames(work, frame_size)
        work, n_cols = reduce_hiss(
            work, sample_rate_hz, post_notch_states, frame_size, strength=hiss_strength
        )
        report.hiss_frames_profiled = n_cols

    # 4. Mute or trim silence / dead air (0x00 N from pre-clean OR post-clean scan)
    post_hiss_states = classify_frames(work, frame_size)
    combined_silence_states = [
        "N" if (b == "N" or a == "N") else a
        for b, a in zip(states_before, post_hiss_states)
    ]
    work, muted, trimmed_s = handle_silence(
        work, sample_rate_hz, combined_silence_states, frame_size, mode=silence_mode
    )
    report.silence_frames_muted = muted
    report.silence_seconds_trimmed = trimmed_s

    work = np.clip(work, -1.0, 1.0).astype(np.float32)
    states_after = classify_frames(work, frame_size) if work.size >= 16 else []
    report.states_after = dict(Counter(states_after))
    report.rms_out_db = _rms_db(work)
    report.duration_out_s = work.size / float(sample_rate_hz)

    if ledger_db:
        conn = init_ledger(ledger_db)
        try:
            for start in range(0, work.size, frame_size):
                chunk = work[start : start + frame_size]
                if chunk.size >= 16:
                    append_stratum(conn, freq_hz=0, rate_hz=sample_rate_hz, iq=hilbert_to_iq(chunk))
        finally:
            conn.close()

    return work, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean hum, clicks/pops, room hiss, and silence from any audio/video file."
    )
    parser.add_argument("input", help="Input audio/video path (.wav, .mp3, .m4a, .flac, .mp4, etc.)")
    parser.add_argument("output", help="Output audio path (.wav, .mp3, .m4a, .flac, etc.)")
    parser.add_argument("--frame-size", type=int, default=DEFAULT_FRAME_SIZE)
    parser.add_argument("--silence", choices=("mute", "trim", "keep"), default="mute")
    parser.add_argument("--notch-q", type=float, default=30.0, help="Notch filter Q factor (higher = narrower)")
    parser.add_argument("--max-notches", type=int, default=4, help="Maximum simultaneous hum/whine notches")
    parser.add_argument("--hiss-strength", type=float, default=1.6, help="Spectral subtraction factor")
    parser.add_argument("--no-declick", action="store_true", help="Disable click/pop removal")
    parser.add_argument("--no-notch", action="store_true", help="Disable steady hum/whine notch filtering")
    parser.add_argument("--no-hiss", action="store_true", help="Disable broadband hiss reduction")
    parser.add_argument("--db", default=None, help="Optional SQLite WAL ledger path to record cleaned frames")
    args = parser.parse_args(argv)

    samples, sr = load_audio_any(args.input)
    cleaned, report = clean_audio_array(
        samples,
        sr,
        input_label=args.input,
        output_label=args.output,
        frame_size=args.frame_size,
        enable_declick=not args.no_declick,
        enable_notch=not args.no_notch,
        enable_hiss=not args.no_hiss,
        silence_mode=args.silence,
        notch_q=args.notch_q,
        hiss_strength=args.hiss_strength,
        max_notches=args.max_notches,
        ledger_db=args.db,
    )
    save_audio_any(args.output, cleaned, sr)
    print(report.format())
    return 0


if __name__ == "__main__":
    sys.exit(main())
