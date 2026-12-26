"""
core/tests/test_pipeline.py

End-to-end verification of:
1. All 9 FDE9/LK9 RF states via deterministic synthetic IQ frames.
2. Lex I SQLite WAL append-only enforcement (UPDATE/DELETE aborts).
3. Genesis-to-head SHA-256 Merkle chain integrity.
4. FastAPI gateway /healthz and /ledger/verify contracts.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core.capture.synthetic_iq import (
    DEFAULT_SAMPLE_RATE,
    STATE_GENERATORS,
    generate_all_states,
)
from core.dsp.fde9_classifier import classify_fde9
from core.gateway.app import create_app
from core.ledger.wal_ledger import GENESIS_HASH, append_stratum, get_head_hash, init_ledger


@pytest.fixture()
def ledger_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test_ash_archive.db"
    conn = init_ledger(str(db_path))
    conn.close()
    return db_path


@pytest.mark.parametrize("state_key", list(STATE_GENERATORS.keys()))
def test_all_nine_fde9_states_classify_deterministically(state_key: str) -> None:
    """Every synthetic RF chaos vector must land on its exact FDE9/LK9 code and state."""
    frame = STATE_GENERATORS[state_key]()
    code, state, metrics = classify_fde9(frame.iq, structural_valid=frame.structural_valid)

    assert code == frame.fde9_code, (
        f"Expected {frame.fde9_code} ({frame.fde9_state}), got {code} ({state}) | metrics={metrics}"
    )
    assert state == frame.fde9_state
    assert 0.0 <= metrics["spectral_ent"] <= 1.0
    assert 0.0 <= metrics["phase_coherence"] <= 1.0
    assert 0.0 <= metrics["clipping_ratio"] <= 1.0


def test_lex_i_wal_mode_and_immutability_triggers(ledger_db: Path) -> None:
    """SQLite must run in WAL mode and abort any UPDATE or DELETE with LEX_I_VIOLATION."""
    conn = init_ledger(str(ledger_db))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        frame = STATE_GENERATORS["T"]()
        append_stratum(
            conn,
            freq_hz=915_000_000,
            rate_hz=DEFAULT_SAMPLE_RATE,
            iq=frame.iq,
            structural_valid=frame.structural_valid,
        )

        with pytest.raises(sqlite3.DatabaseError, match="LEX_I_VIOLATION"):
            conn.execute("UPDATE rf_chaos_stratum SET fde9_state = 'N' WHERE id = 1;")

        with pytest.raises(sqlite3.DatabaseError, match="LEX_I_VIOLATION"):
            conn.execute("DELETE FROM rf_chaos_stratum WHERE id = 1;")
    finally:
        conn.close()


def test_merkle_chain_genesis_to_head(ledger_db: Path) -> None:
    """Appending all 9 states must produce a valid, unbroken SHA-256 Merkle chain."""
    conn = init_ledger(str(ledger_db))
    try:
        assert get_head_hash(conn) == GENESIS_HASH

        for frame in generate_all_states():
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )

        rows = conn.execute(
            """
            SELECT ts_utc, center_freq_hz, sample_rate_hz, fde9_code, fde9_state,
                   snr_db, spectral_ent, kurtosis, phase_coherence, clipping_ratio,
                   iq_sha256, prev_hash, entry_hash
            FROM rf_chaos_stratum
            ORDER BY id ASC
            """
        ).fetchall()

        assert len(rows) == 9
        expected_prev = GENESIS_HASH

        for row in rows:
            (
                ts, freq, rate, code, state,
                snr, ent, kurt, coh, clip,
                iq_sha, prev_hash, entry_hash,
            ) = row
            assert prev_hash == expected_prev

            canonical = json.dumps(
                {
                    "ts_utc": ts,
                    "freq_hz": freq,
                    "rate_hz": rate,
                    "fde9_code": code,
                    "fde9_state": state,
                    "metrics": {
                        "snr_db": snr,
                        "spectral_ent": ent,
                        "kurtosis": kurt,
                        "phase_coherence": coh,
                        "clipping_ratio": clip,
                    },
                    "iq_sha256": iq_sha,
                    "prev_hash": prev_hash,
                },
                sort_keys=True,
            )
            recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            assert entry_hash == recomputed
            expected_prev = entry_hash

        assert get_head_hash(conn) == expected_prev
    finally:
        conn.close()


def test_gateway_healthz_and_ledger_verify(ledger_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FastAPI /healthz and /ledger/verify must report accurate ledger state."""
    monkeypatch.setenv("MODE", "SYNTHETIC")
    monkeypatch.setenv("DB_PATH", str(ledger_db))

    conn = init_ledger(str(ledger_db))
    try:
        for frame in generate_all_states():
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )
    finally:
        conn.close()

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["mode"] == "SYNTHETIC"
        assert h_data["frame_count"] == 9

        verify = client.get("/ledger/verify")
        assert verify.status_code == 200
        v_data = verify.json()
        assert v_data["valid"] is True
        assert v_data["rows_checked"] == 9
        assert len(v_data["state_counts"]) == 9


def test_zero_buffer_usb_dropout_safe_and_persists(ledger_db: Path) -> None:
    """An all-zero complex64 IQ dropout must classify as 0x00 N with finite metrics and persist cleanly."""
    import math
    import numpy as np

    zeros = np.zeros(24_576, dtype=np.complex64)
    code, state, metrics = classify_fde9(zeros, structural_valid=True)

    assert code == "0x00"
    assert state == "N"
    assert all(math.isfinite(v) for v in metrics.values())

    conn = init_ledger(str(ledger_db))
    try:
        record = append_stratum(
            conn,
            freq_hz=915_000_000,
            rate_hz=DEFAULT_SAMPLE_RATE,
            iq=zeros,
            structural_valid=True,
        )
        assert record["fde9_code"] == "0x00"
        assert record["fde9_state"] == "N"
    finally:
        conn.close()


def test_live_structural_validator_flags_dc_leakage_as_false() -> None:
    """A coherent DC-offset / LO-leakage spike must fail structural validation and map to 0x02 F."""
    import numpy as np
    from core.dsp.fde9_classifier import validate_carrier_structure

    rng = np.random.default_rng(202)
    dc_leak = (0.55 + 0.0j) + 0.015 * (
        rng.standard_normal(24_576) + 1j * rng.standard_normal(24_576)
    ) / np.sqrt(2.0)
    iq = dc_leak.astype(np.complex64)

    is_valid = validate_carrier_structure(iq)
    assert is_valid is False

    code, state, _ = classify_fde9(iq, structural_valid=is_valid)
    assert code == "0x02"
    assert state == "F"


def test_necro_audit_detects_cross_state_anomaly_burst(
    ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """necro_audit must detect consecutive {B, D, S, X} bursts and report VALID."""
    from core.ledger.necro_audit import audit_ledger

    conn = init_ledger(str(ledger_db))
    try:
        for key in ("N", "B", "D", "S", "X", "T"):
            frame = STATE_GENERATORS[key]()
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )
    finally:
        conn.close()

    exit_code = audit_ledger(str(ledger_db), cluster_min=3)
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Status       : VALID" in out
    assert "ids 2..5 (4 frames): B->D->S->X" in out


def test_necro_audit_flags_tampered_entry_hash(
    ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """necro_audit must exit with code 1 when an entry is altered out-of-band."""
    from core.ledger.necro_audit import audit_ledger

    conn = init_ledger(str(ledger_db))
    try:
        for key in ("N", "T", "B"):
            frame = STATE_GENERATORS[key]()
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )
        # Simulate hostile out-of-band tampering after dropping the Lex I guard trigger
        conn.execute("DROP TRIGGER lex_i_no_update;")
        conn.execute("UPDATE rf_chaos_stratum SET snr_db = 999.0 WHERE id = 2;")
        conn.commit()
    finally:
        conn.close()

    exit_code = audit_ledger(str(ledger_db))
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "[FAIL] Tamper detected at id=2" in out


def test_necro_audit_flags_broken_prev_hash(
    ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """necro_audit must exit with code 1 when prev_hash linking is broken."""
    from core.ledger.necro_audit import audit_ledger

    conn = init_ledger(str(ledger_db))
    try:
        for key in ("N", "T"):
            frame = STATE_GENERATORS[key]()
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )
        conn.execute("DROP TRIGGER lex_i_no_update;")
        conn.execute("UPDATE rf_chaos_stratum SET prev_hash = 'deadbeef' WHERE id = 2;")
        conn.commit()
    finally:
        conn.close()

    exit_code = audit_ledger(str(ledger_db))
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "[FAIL] Chain break at id=2" in out


def test_necro_audit_flags_mixed_state_anomaly_burst(
    ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """necro_audit must flag a consecutive D->S->X run across {B, D, S, X} as a single cluster."""
    from core.ledger.necro_audit import audit_ledger

    conn = init_ledger(str(ledger_db))
    try:
        # Sequence: N, T, D, S, X, N -> single 3-frame mixed burst at ids 3..5
        for key in ("N", "T", "D", "S", "X", "N"):
            frame = STATE_GENERATORS[key]()
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )
    finally:
        conn.close()

    exit_code = audit_ledger(str(ledger_db), cluster_min=3)
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "VALID (Lex I Merkle Chain Verified)" in out
    assert "ids 3..5 (3 frames): D->S->X" in out


def test_necro_audit_returns_1_on_tampered_ledger(
    ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Out-of-band tampering with a persisted row must cause audit_ledger() to return exit code 1."""
    from core.ledger.necro_audit import audit_ledger

    conn = init_ledger(str(ledger_db))
    try:
        for key in ("N", "T", "B"):
            frame = STATE_GENERATORS[key]()
            append_stratum(
                conn,
                freq_hz=915_000_000,
                rate_hz=DEFAULT_SAMPLE_RATE,
                iq=frame.iq,
                structural_valid=frame.structural_valid,
            )

        # Simulate out-of-band disk tampering by dropping the trigger on the temp test DB
        conn.execute("DROP TRIGGER lex_i_no_update;")
        conn.execute("UPDATE rf_chaos_stratum SET fde9_state = 'X' WHERE id = 2;")
        conn.commit()
    finally:
        conn.close()

    exit_code = audit_ledger(str(ledger_db), cluster_min=3)
    out = capsys.readouterr().out

    assert exit_code == 1
    assert "[FAIL] Tamper detected at id=2" in out


def test_audio_hilbert_to_iq_classifies_acoustic_states() -> None:
    """Real PCM audio mapped via Hilbert analytic signal classifies cleanly into FDE9/LK9."""
    import numpy as np
    from core.capture.audio_source import DEFAULT_AUDIO_FRAME_SIZE, DEFAULT_AUDIO_SAMPLE_RATE, hilbert_to_iq

    n = DEFAULT_AUDIO_FRAME_SIZE
    fs = DEFAULT_AUDIO_SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / float(fs)
    rng = np.random.default_rng(303)

    # Silence -> 0x00 (N)
    c, s, _ = classify_fde9(hilbert_to_iq(np.zeros(n, dtype=np.float32)))
    assert (c, s) == ("0x00", "N")

    # Pure 1 kHz acoustic whistle -> 0x01 (T)
    whistle = 0.5 * np.sin(2.0 * np.pi * 1_000.0 * t) + 0.005 * rng.standard_normal(n)
    c, s, _ = classify_fde9(hilbert_to_iq(whistle))
    assert (c, s) == ("0x01", "T")

    # Two well-separated balanced notes -> 0x03 (B)
    chord = 0.35 * np.sin(2.0 * np.pi * 2_000.0 * t) + 0.33 * np.sin(2.0 * np.pi * 14_000.0 * t)
    c, s, _ = classify_fde9(hilbert_to_iq(chord))
    assert (c, s) == ("0x03", "B")

    # Overdriven clipped audio -> 0x07 (S)
    clipped = np.clip(2.0 * np.sin(2.0 * np.pi * 440.0 * t), -1.0, 1.0)
    c, s, _ = classify_fde9(hilbert_to_iq(clipped))
    assert (c, s) == ("0x07", "S")

    # Sharp acoustic clap/snap impulse -> 0x08 (X)
    clap = 0.01 * rng.standard_normal(n)
    clap[500:502] = 0.85
    c, s, _ = classify_fde9(hilbert_to_iq(clap))
    assert (c, s) == ("0x08", "X")


def test_wav_audio_source_streams_to_ledger_and_audits(
    tmp_path: Path, ledger_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """WavAudioSource reads a 16-bit PCM .wav file and appends a VALID Merkle chain."""
    import numpy as np
    from core.capture.audio_source import (
        DEFAULT_AUDIO_FRAME_SIZE,
        DEFAULT_AUDIO_SAMPLE_RATE,
        WavAudioSource,
        write_pcm16_wav,
    )
    from core.ledger.necro_audit import audit_ledger

    n = DEFAULT_AUDIO_FRAME_SIZE
    fs = DEFAULT_AUDIO_SAMPLE_RATE
    t = np.arange(n, dtype=np.float64) / float(fs)
    rng = np.random.default_rng(404)

    silence = np.zeros(n, dtype=np.float32)
    tone = (0.5 * np.sin(2.0 * np.pi * 1_000.0 * t) + 0.005 * rng.standard_normal(n)).astype(np.float32)
    clap = (0.01 * rng.standard_normal(n)).astype(np.float32)
    clap[400:402] = 0.85
    audio = np.concatenate([silence, tone, clap])

    wav_path = write_pcm16_wav(tmp_path / "demo.wav", audio, sample_rate_hz=fs)

    conn = init_ledger(str(ledger_db))
    seen_states: list[str] = []
    try:
        with WavAudioSource(wav_path, frame_size=n, loop=False) as src:
            while (iq := src.read_frame()) is not None:
                rec = append_stratum(conn, freq_hz=0, rate_hz=src.sample_rate_hz, iq=iq)
                seen_states.append(rec["fde9_state"])
    finally:
        conn.close()

    assert seen_states == ["N", "T", "X"]
    assert audit_ledger(str(ledger_db)) == 0
    assert "VALID (Lex I Merkle Chain Verified)" in capsys.readouterr().out


def test_clean_audio_removes_hum_clicks_hiss_and_silence(tmp_path: Path) -> None:
    """clean_audio must notch 60 Hz hum, interpolate clicks, suppress hiss, and trim silence."""
    import numpy as np
    from core.clean_audio import clean_audio_array, load_audio_any, save_audio_any

    fs = 16_000
    dur = 2.0
    n = int(fs * dur)
    t = np.arange(n, dtype=np.float64) / float(fs)
    rng = np.random.default_rng(505)

    # Combine: 0.5s dead air + 1.5s noisy signal with steady 60 Hz hum + broadband hiss + clicks
    hum = 0.25 * np.sin(2.0 * np.pi * 60.0 * t)
    hiss = 0.04 * rng.standard_normal(n)
    sig = (hum + hiss).astype(np.float32)
    sig[: int(0.5 * fs)] = 0.0
    # Inject 3 sharp clicks in the active region
    for pos in (12_000, 18_000, 24_000):
        sig[pos : pos + 2] = 0.90

    in_wav = tmp_path / "dirty.wav"
    out_wav = tmp_path / "clean.wav"
    save_audio_any(in_wav, sig, fs)

    raw, sr = load_audio_any(in_wav)
    cleaned, report = clean_audio_array(
        raw, sr, frame_size=1024, silence_mode="trim", input_label=str(in_wav), output_label=str(out_wav)
    )
    save_audio_any(out_wav, cleaned, sr)

    # 1. Clicks detected & interpolated
    assert report.declick_events >= 2
    assert report.declick_samples >= 4
    # 2. Persistent 60 Hz hum detected & notched
    assert any(55.0 <= f <= 65.0 for f in report.notched_freqs_hz), f"notched={report.notched_freqs_hz}"
    # 3. Dead air trimmed & overall RMS reduced substantially
    assert report.silence_seconds_trimmed > 0.3
    assert report.rms_out_db < report.rms_in_db - 10.0
    assert out_wav.exists() and out_wav.stat().st_size > 44


def test_clean_audio_handles_mp3_via_ffmpeg(tmp_path: Path) -> None:
    """clean_audio loads and cleans non-WAV formats (e.g. .mp3) via ffmpeg when available."""
    import shutil
    import numpy as np
    from core.clean_audio import clean_audio_array, load_audio_any, save_audio_any

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    fs = 16_000
    t = np.arange(fs, dtype=np.float64) / float(fs)
    hum = (0.3 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)

    in_mp3 = tmp_path / "hum_test.mp3"
    out_wav = tmp_path / "hum_cleaned.wav"
    save_audio_any(in_mp3, hum, fs)

    raw, sr = load_audio_any(in_mp3)
    cleaned, report = clean_audio_array(raw, sr, frame_size=1024, silence_mode="keep")
    save_audio_any(out_wav, cleaned, sr)

    assert any(115.0 <= f <= 125.0 for f in report.notched_freqs_hz)
    assert report.rms_out_db < report.rms_in_db - 15.0
    assert out_wav.exists()
