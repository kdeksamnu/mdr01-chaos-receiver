# MDR-01 Mortar Domain Chaos Receiver — Omni-Codex Ω Architectural Specification

> **Separation Notice:** This document resides exclusively under `codex/` and bridges the plain-contract RF DSP / ledger implementation in `core/` to MLAOS-Prime / Omni-Codex Ω semantics and downstream Godot 4 visualization consumers. No mythic terminology is embedded in `core/` APIs, schemas, or DSP logic.

## 1. System Overview

MDR-01 is a turnkey RF spectrum sensing and discrete-state classification receiver aligned to the ~84 Hz cadence (`SAMPLE_RATE_HZ = 2,048,000`, `SAMPLES_PER_FRAME = 24,576`, frame window $\approx 12.0\text{ ms}$, rate $83.33\text{ Hz}$).

- **Synthetic Mode (`MODE=SYNTHETIC`):** Deterministic `complex64` IQ frame generation across all 9 `FDE9/LK9` states (`0x00`..`0x08`) with zero attached hardware.
- **Hardware Mode (`MODE=LIVE`):** `pyrtlsdr` wrapper targeting RTL-SDR Blog V4 at `915 MHz` ISM center frequency with mandatory fixed manual float gain (`GAIN_DB`). Automatic gain control (`'auto'` / IF AGC) is strictly forbidden and rejected at config parsing and wrapper initialization.

## 2. FDE9/LK9 Discrete State Mapping

| Code | Symbol | Plain RF Contract (`core/`) | Omni-Codex Ω Domain Reading (`codex/`) |
| :--- | :--- | :--- | :--- |
| `0x00` | `N` | Null / thermal noise floor (low SNR, high entropy) | Baseline quiescent manifold |
| `0x01` | `T` | True / coherent locked carrier (valid Barker-13 preamble) | Coherent phase-locked witness |
| `0x02` | `F` | False / coherent carrier failing structural preamble check | Spoofed or corrupted assertion |
| `0x03` | `B` | Both / co-channel superposition collision ($\ge 2$ peaks) | Dialetheic dual-carrier overlap |
| `0x04` | `Q` | Quasi-True / weak sub-noise tone via FFT gain | Threshold liminal carrier |
| `0x05` | `U` | Uncertain / multipath fading, low phase coherence | Unresolved dispersive fading |
| `0x06` | `D` | Degraded / wideband interference (high power + entropy) | Broadband entropy wash |
| `0x07` | `S` | Saturated / ADC clipping $> 2\%$ of samples | Receiver front-end rail saturation |
| `0x08` | `X` | Extreme / impulsive transient (Pearson kurtosis $> 10.0$) | Impulsive boundary rupture |

## 3. Lex I Immutability Contract

The SQLite ledger (`ash_archive_stratum.db`) enforces append-only integrity:

1. `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = FULL;`
2. `BEFORE UPDATE` trigger raising `ABORT` with `LEX_I_VIOLATION`
3. `BEFORE DELETE` trigger raising `ABORT` with `LEX_I_VIOLATION`
4. SHA-256 hash of raw `complex64` IQ bytes stored as `iq_sha256` (no raw IQ blobs persisted)
5. Genesis-to-head Merkle chaining (`prev_hash` $\rightarrow$ canonical JSON $\rightarrow$ `entry_hash`), audited independently by `core/ledger/necro_audit.py`.

## 4. Godot 4 Telemetry Bridge

Downstream Godot 4 clients consume live JSON frames from `WS /ws/telemetry` on `ws://127.0.0.1:8765/ws/telemetry` and inspect node health / audit proofs via:

- `GET /healthz` — mode, cadence, frame count, head hash, last state code/label
- `GET /ledger/verify` — full genesis-to-head SHA-256 chain verification result

Each WebSocket frame carries `seq`, `timestamp_ns`, `state_code`, `state_hex`, `state_label`, `iq_sha256`, `prev_hash`, `entry_hash`, and the full `metrics` object (`snr_db`, `spectral_ent`, `kurtosis`, `phase_coherence`, `clipping_ratio`, `mean_power_db`, `num_peaks`, `frame_valid`).

## 5. Lex E Provenance Matrix

| Component | Path | Status | Verification Basis |
| :--- | :--- | :--- | :--- |
| Synthetic IQ Generator (`0x00`..`0x08`) | `core/capture/synthetic_iq.py` | `VALIDATED` | Deterministic complex64 generation verified by `pytest` |
| RF DSP Metrics & Priority Tree | `core/dsp/metrics.py`, `core/dsp/fde9_classifier.py` | `VALIDATED` | All 9 `FDE9/LK9` states classified accurately in unit suite |
| Lex I WAL Ledger & Merkle Chain | `core/ledger/wal_ledger.py` | `VALIDATED` | `WAL`, `synchronous=FULL`, `LEX_I_VIOLATION` triggers verified |
| Chain Auditor CLI | `core/ledger/necro_audit.py` | `VALIDATED` | Full genesis-to-head recomputation verified in tests & soak |
| FastAPI Gateway & WS Stream | `core/gateway/app.py` | `VALIDATED` | `/healthz` and `/ledger/verify` verified via `TestClient` |
| RTL-SDR Blog V4 Hardware Wrapper | `core/capture/sdr_source.py` | `IMPLEMENTED` | Fixed-gain enforcement tested; live USB capture requires hardware |
| Live RF ISM Band Propagation | N/A (`MODE=LIVE`) | `MEASURED` (pending) | Requires attached RTL-SDR Blog V4 and antenna capture |
| macOS `launchd` Daemon Template | `ops/com.dallmier.mdr01.plist` | `SPECIFIED` | Template provided; requires user path & `launchctl load` |
| Godot 4 Live Consumer Scene | External repo bridge | `MODELED` | JSON telemetry contract defined for `WS /ws/telemetry` |
