"""
core/ledger/wal_ledger.py

Append-only SQLite WAL Merkle DAG ledger (Lex I Never-Overwrite Doctrine).
Hashes raw complex64 IQ bytes into iq_sha256 without bloating the database.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import numpy as np

from ash_ledger_core import (
    GENESIS_HASH,
    install_lex_i_triggers,
    open_wal_connection,
)
from core.dsp.fde9_classifier import classify_fde9

DEFAULT_DB_PATH = "ash_archive_stratum.db"


def init_ledger(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite WAL database and Lex I immutability triggers."""
    conn = open_wal_connection(db_path, timeout=10.0, busy_timeout_ms=10000)
    conn.execute("BEGIN IMMEDIATE;")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rf_chaos_stratum (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_utc          TEXT    NOT NULL,
                center_freq_hz  INTEGER NOT NULL,
                sample_rate_hz  INTEGER NOT NULL,
                fde9_code       TEXT    NOT NULL,
                fde9_state      TEXT    NOT NULL,
                snr_db          REAL    NOT NULL,
                spectral_ent    REAL    NOT NULL,
                kurtosis        REAL    NOT NULL,
                phase_coherence REAL    NOT NULL,
                clipping_ratio  REAL    NOT NULL,
                iq_sha256       TEXT    NOT NULL,
                prev_hash       TEXT    NOT NULL,
                entry_hash      TEXT    NOT NULL UNIQUE
            );
            """
        )
        install_lex_i_triggers(
            conn,
            "rf_chaos_stratum",
            update_trigger_name="lex_i_no_update",
            delete_trigger_name="lex_i_no_delete",
            update_message="LEX_I_VIOLATION: Ash Archive is append-only; UPDATE forbidden.",
            delete_message="LEX_I_VIOLATION: Ash Archive is append-only; DELETE forbidden.",
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return conn


def get_head_hash(conn: sqlite3.Connection) -> str:
    """Return the latest entry_hash in the chain, or GENESIS_HASH if empty."""
    row = conn.execute(
        "SELECT entry_hash FROM rf_chaos_stratum ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return str(row[0]) if row else GENESIS_HASH


def append_stratum(
    conn: sqlite3.Connection,
    freq_hz: int,
    rate_hz: int,
    iq: np.ndarray,
    structural_valid: bool = True,
) -> dict[str, Any]:
    """Classify an IQ frame, chain its SHA-256 hash, and append to SQLite WAL."""
    code, state, m = classify_fde9(iq, structural_valid=structural_valid)
    ts = datetime.now(timezone.utc).isoformat()
    iq_sha256 = hashlib.sha256(np.asarray(iq, dtype=np.complex64).tobytes()).hexdigest()

    conn.execute("BEGIN IMMEDIATE;")
    try:
        prev_hash = get_head_hash(conn)
        canonical = json.dumps(
            {
                "ts_utc": ts,
                "freq_hz": int(freq_hz),
                "rate_hz": int(rate_hz),
                "fde9_code": code,
                "fde9_state": state,
                "metrics": m,
                "iq_sha256": iq_sha256,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
        )
        entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        conn.execute(
            """
            INSERT INTO rf_chaos_stratum (
                ts_utc, center_freq_hz, sample_rate_hz, fde9_code, fde9_state,
                snr_db, spectral_ent, kurtosis, phase_coherence, clipping_ratio,
                iq_sha256, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                int(freq_hz),
                int(rate_hz),
                code,
                state,
                m["snr_db"],
                m["spectral_ent"],
                m["kurtosis"],
                m["phase_coherence"],
                m["clipping_ratio"],
                iq_sha256,
                prev_hash,
                entry_hash,
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    return {
        "ts_utc": ts,
        "fde9_code": code,
        "fde9_state": state,
        "iq_sha256": iq_sha256,
        "prev_hash": prev_hash,
        "entry_hash": entry_hash,
        **m,
    }
