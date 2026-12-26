"""
core/ledger/necro_audit.py

Standalone CLI Merkle chain verifier and RF chaos forensic auditor
for ash_archive_stratum.db.

Usage:
    python -m core.ledger.necro_audit --db ash_archive_stratum.db
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter

from core.ledger.wal_ledger import DEFAULT_DB_PATH, GENESIS_HASH

ANOMALY_STATES = {"B", "D", "S", "X"}


def _format_cluster_seq(seq: list[str], max_inline: int = 12) -> str:
    """Format an anomaly state sequence cleanly for terminal output."""
    if len(seq) <= max_inline:
        return "->".join(seq)
    counts = ", ".join(f"{k}:{v}" for k, v in sorted(Counter(seq).items()))
    head = "->".join(seq[:6])
    return f"{head}->... ({counts})"


def audit_ledger(db_path: str, cluster_min: int = 3) -> int:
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

    total = len(rows)
    if total == 0:
        print(f"[NECRO-AUDIT] Ledger '{db_path}' is empty (0 frames). Genesis intact.")
        return 0

    expected_prev = GENESIS_HASH
    state_counts: Counter[str] = Counter()
    clusters: list[tuple[int, int, list[str]]] = []

    streak_states: list[str] = []
    streak_start_id: int | None = None
    streak_end_id: int | None = None

    for row in rows:
        (
            row_id, ts, freq, rate, code, state,
            snr, ent, kurt, coh, clip,
            iq_sha, prev_hash, entry_hash,
        ) = row

        if prev_hash != expected_prev:
            print(f"[FAIL] Chain break at id={row_id}: prev_hash mismatch.")
            return 1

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
            print(f"[FAIL] Tamper detected at id={row_id}: entry_hash mismatch.")
            return 1

        expected_prev = entry_hash
        state_counts[f"{code} ({state})"] += 1

        # Track any consecutive anomaly burst across {B, D, S, X}
        if state in ANOMALY_STATES:
            if not streak_states:
                streak_start_id = row_id
            streak_states.append(state)
            streak_end_id = row_id
        else:
            if len(streak_states) >= cluster_min and streak_start_id is not None and streak_end_id is not None:
                clusters.append((streak_start_id, streak_end_id, list(streak_states)))
            streak_states.clear()
            streak_start_id = None
            streak_end_id = None

    if len(streak_states) >= cluster_min and streak_start_id is not None and streak_end_id is not None:
        clusters.append((streak_start_id, streak_end_id, list(streak_states)))

    # Print Audit Report
    print(f"=== MDR-01 NECRO-AUDIT REPORT ({db_path}) ===")
    print("Status       : VALID (Lex I Merkle Chain Verified)")
    print(f"Frames       : {total}")
    print(f"Head Hash    : {expected_prev}")
    print("\nState Distribution:")
    for label, count in sorted(state_counts.items()):
        pct = (count / total) * 100.0
        bar = "#" * max(1, int(pct / 2.5))
        print(f"  {label:<10} | {count:6d} ({pct:5.1f}%) | {bar}")

    print(f"\nAnomaly Clusters (consecutive frames >= {cluster_min} across {sorted(ANOMALY_STATES)}):")
    if not clusters:
        print("  None detected.")
    else:
        for start_id, end_id, seq in clusters:
            print(
                f"  - ids {start_id}..{end_id} ({len(seq)} frames): {_format_cluster_seq(seq)}"
            )

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="MDR-01 Lex I Merkle Chain & RF Chaos Auditor")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to SQLite WAL ledger")
    parser.add_argument(
        "--cluster-min",
        type=int,
        default=3,
        help="Minimum consecutive anomaly frames across {B, D, S, X} to flag as a cluster",
    )
    args = parser.parse_args()
    sys.exit(audit_ledger(args.db, cluster_min=args.cluster_min))


if __name__ == "__main__":
    main()
