"""
core/gateway/app.py

Plain-contract FastAPI + WebSocket (:8765) telemetry gateway for MDR-01.
Streams FDE9/LK9 RF frames at configurable cadence and exposes Lex I
health and Merkle chain verification endpoints.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from core.capture.audio_source import (
    DEFAULT_AUDIO_FRAME_SIZE,
    DEFAULT_AUDIO_SAMPLE_RATE,
    MicAudioSource,
    WavAudioSource,
)
from core.capture.synthetic_iq import generate_all_states
from core.dsp.fde9_classifier import validate_carrier_structure
from core.ledger.wal_ledger import GENESIS_HASH, append_stratum, get_head_hash, init_ledger

try:
    from core.capture.sdr_source import SdrCaptureSource
except ImportError:
    SdrCaptureSource = None  # Optional in SYNTHETIC mode


@dataclass(frozen=True)
class GatewayConfig:
    mode: str
    center_freq_hz: int
    sample_rate_hz: int
    samples_per_frame: int
    gain_db: float
    db_path: str
    frame_interval_s: float
    audio_wav_path: str = ""

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        mode = os.getenv("MODE", "SYNTHETIC").strip().upper()
        if mode not in {"SYNTHETIC", "LIVE", "AUDIO"}:
            raise ValueError(
                f"Invalid MODE={mode!r}; expected 'SYNTHETIC', 'LIVE', or 'AUDIO'."
            )
        gain_raw = os.getenv("GAIN_DB", "20.7").strip()
        if gain_raw.lower() == "auto":
            raise ValueError("GAIN_DB='auto' is forbidden for RTL-SDR Blog V4; set a float.")
        default_rate = str(DEFAULT_AUDIO_SAMPLE_RATE) if mode == "AUDIO" else "2048000"
        default_frame = str(DEFAULT_AUDIO_FRAME_SIZE) if mode == "AUDIO" else "24576"
        return cls(
            mode=mode,
            center_freq_hz=int(os.getenv("CENTER_FREQ_HZ", "0" if mode == "AUDIO" else "915000000")),
            sample_rate_hz=int(os.getenv("SAMPLE_RATE_HZ", default_rate)),
            samples_per_frame=int(os.getenv("SAMPLES_PER_FRAME", default_frame)),
            gain_db=float(gain_raw),
            db_path=os.getenv("DB_PATH", "ash_archive_stratum.db"),
            # 1 / 84.0 Hz ≈ 0.01190476 s
            frame_interval_s=float(os.getenv("FRAME_INTERVAL_S", "0.01190476")),
            audio_wav_path=os.getenv("AUDIO_WAV_PATH", "").strip(),
        )


def verify_merkle_chain(db_path: str) -> dict[str, Any]:
    """Recompute every SHA-256 entry_hash from genesis to head."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, ts_utc, center_freq_hz, sample_rate_hz, fde9_code, fde9_state,
                   snr_db, spectral_ent, kurtosis, phase_coherence, clipping_ratio,
                   iq_sha256, prev_hash, entry_hash
            FROM rf_chaos_stratum
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    expected_prev = GENESIS_HASH
    counts: Counter[str] = Counter()

    for row in rows:
        (
            row_id, ts, freq, rate, code, state,
            snr, ent, kurt, coh, clip,
            iq_sha, prev_hash, entry_hash,
        ) = row

        if prev_hash != expected_prev:
            return {
                "valid": False,
                "broken_at_id": row_id,
                "reason": "prev_hash mismatch",
                "rows_checked": row_id,
            }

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
        if entry_hash != recomputed:
            return {
                "valid": False,
                "broken_at_id": row_id,
                "reason": "entry_hash tamper detected",
                "rows_checked": row_id,
            }

        expected_prev = entry_hash
        counts[f"{code}:{state}"] += 1

    return {
        "valid": True,
        "rows_checked": len(rows),
        "head_hash": expected_prev,
        "state_counts": dict(counts),
    }


def create_app() -> FastAPI:
    cfg = GatewayConfig.from_env()
    # Ensure WAL schema and Lex I triggers exist on boot
    boot_conn = init_ledger(cfg.db_path)
    boot_conn.close()

    app = FastAPI(title="MDR-01 Telemetry Gateway", version="1.0.0")
    app.state.config = cfg

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        conn = sqlite3.connect(cfg.db_path)
        try:
            count = conn.execute("SELECT COUNT(*) FROM rf_chaos_stratum").fetchone()[0]
            last_row = conn.execute(
                "SELECT fde9_code, fde9_state, ts_utc FROM rf_chaos_stratum ORDER BY id DESC LIMIT 1"
            ).fetchone()
            head = get_head_hash(conn)
        finally:
            conn.close()

        return {
            "status": "ok",
            "mode": cfg.mode,
            "center_freq_hz": cfg.center_freq_hz,
            "sample_rate_hz": cfg.sample_rate_hz,
            "frame_count": count,
            "head_hash": head,
            "last_state": (
                {"code": last_row[0], "state": last_row[1], "ts_utc": last_row[2]}
                if last_row
                else None
            ),
        }

    @app.get("/ledger/verify")
    def ledger_verify() -> dict[str, Any]:
        return verify_merkle_chain(cfg.db_path)

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        conn = init_ledger(cfg.db_path)
        sdr = None

        try:
            if cfg.mode == "LIVE":
                if SdrCaptureSource is None:
                    await websocket.send_json({"error": "SdrCaptureSource unavailable"})
                    await websocket.close(code=1011)
                    return
                sdr = SdrCaptureSource(
                    center_freq_hz=cfg.center_freq_hz,
                    sample_rate_hz=cfg.sample_rate_hz,
                    gain_db=cfg.gain_db,
                )
                while True:
                    iq = await asyncio.to_thread(sdr.read_frame, cfg.samples_per_frame)
                    record = append_stratum(
                        conn,
                        cfg.center_freq_hz,
                        cfg.sample_rate_hz,
                        iq,
                        structural_valid=validate_carrier_structure(iq),
                    )
                    await websocket.send_json(record)
                    await asyncio.sleep(cfg.frame_interval_s)
            elif cfg.mode == "AUDIO":
                if cfg.audio_wav_path:
                    source = WavAudioSource(
                        cfg.audio_wav_path, frame_size=cfg.samples_per_frame, loop=True
                    )
                    rate_hz = source.sample_rate_hz
                else:
                    source = MicAudioSource(
                        sample_rate_hz=cfg.sample_rate_hz, frame_size=cfg.samples_per_frame
                    )
                    rate_hz = cfg.sample_rate_hz
                try:
                    while True:
                        iq = await asyncio.to_thread(source.read_frame, cfg.samples_per_frame)
                        if iq is None:
                            break
                        record = append_stratum(
                            conn,
                            cfg.center_freq_hz,
                            rate_hz,
                            iq,
                            structural_valid=validate_carrier_structure(iq),
                        )
                        await websocket.send_json(record)
                        await asyncio.sleep(cfg.frame_interval_s)
                finally:
                    source.close()
            else:
                synthetic_cycle = generate_all_states(
                    n=cfg.samples_per_frame, fs=cfg.sample_rate_hz
                )
                idx = 0
                while True:
                    frame = synthetic_cycle[idx % len(synthetic_cycle)]
                    record = append_stratum(
                        conn,
                        cfg.center_freq_hz,
                        cfg.sample_rate_hz,
                        frame.iq,
                        structural_valid=frame.structural_valid,
                    )
                    await websocket.send_json(record)
                    idx += 1
                    await asyncio.sleep(cfg.frame_interval_s)
        except WebSocketDisconnect:
            pass
        finally:
            if sdr is not None:
                sdr.close()
            conn.close()

    return app
