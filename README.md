# MDR-01 Signal Classifier, Audio Cleaner & Immutable Ledger

A local-first, hardware-agnostic Python pipeline that classifies real-time signals into a 9-state discrete lattice (`0x00`–`0x08`), restores noisy audio files, streams telemetry over WebSocket (`:8780`), and persists every frame to an append-only SQLite WAL ledger protected by SHA-256 Merkle hash chaining.

Runs completely hardware-free in `MODE=SYNTHETIC` or `MODE=AUDIO` (`.wav`/`.mp3`/`.m4a`/`.mov` via `ffmpeg`, or live macOS mic via optional `sounddevice`), with optional `MODE=LIVE` support for RTL-SDR Blog V4 (`pyrtlsdr`).

## Architecture

```text
Capture (Synthetic IQ | WAV/FFmpeg Audio | Mac Mic | RTL-SDR V4)
        │
        ▼
DSP Feature Extraction (Hilbert analytic IQ, Euler-Mascheroni debiased SNR,
        │               Shannon FFT entropy, Pearson kurtosis, phase coherence)
        ▼
9-State Classifier (`0x00 N` .. `0x08 X`)
        │
        ├──► Audio Restoration CLI (`core/clean_audio.py`)
        │      • De-click (`0x08 X`): 2nd-diff MAD spike detection + linear interpolation
        │      • Notch (`0x01 T`): parabolic sub-bin peak finding + zero-phase IIR notch
        │      • Hiss gate (`0x06 D`): STFT spectral subtraction with smooth floor
        │      • Silence (`0x00 N`): fade-mute or trim dead air
        │
        ├──► Append-Only Ledger (`core/ledger/wal_ledger.py` + `necro_audit.py`)
        │      • SQLite `WAL` (`synchronous=FULL`) + `BEFORE UPDATE/DELETE` abort triggers
        │      • SHA-256 `iq_sha256` + genesis-to-head Merkle chain verification (CI exit 1 on tamper)
        │
        └──► FastAPI Gateway (`:8780`) ──► Optional Godot 4 Shader Bridge (`codex/godot_bridge/`)
               • `GET /healthz`, `GET /ledger/verify`, `WS /ws/telemetry`
```

## Quickstart (Zsh)

```zsh
# Run full test suite (23 deterministic tests, no hardware required)
pytest -v

# Clean hum, clicks, hiss, and dead air from any audio/video file
python3 -m core.clean_audio input.m4a output.wav --silence trim --db audit.db

# Audit ledger integrity & detect cross-state anomaly bursts
python3 -m core.ledger.necro_audit --db audit.db

# Start telemetry gateway in synthetic mode
MODE=SYNTHETIC uvicorn core.gateway.app:create_app --factory --host 127.0.0.1 --port 8780
```

## Verified Results & Honest Limits

- **Test suite:** `23 passed` (all 9 states, Lex I trigger aborts, Merkle chain integrity, tamper detection, anomaly bursts, zero-buffer dropouts, DC leakage check, `.wav` & `.mp3` cleanup). `MODE=LIVE` (physical RTL-SDR V4 hardware) is **not verified in CI** (`MODE=SYNTHETIC` only).
- **Ledger threat model:** SQLite `WAL` (`synchronous=FULL`) + `BEFORE UPDATE`/`DELETE` triggers enforce immutability at the **application/SQL layer**; detecting filesystem-level tail truncation requires anchoring the head hash externally.
- **Audio restoration demo (`demo_dirty.wav` → `demo_clean.wav`):** `-16.96 dBFS → -28.92 dBFS` (`-12 dB`), `60.1 Hz` hum notched, `3/3` clicks interpolated (`27` samples), `0.38s` dead air trimmed.
- **Known limits:** Classical notch/spectral filters handle hum, clicks, hiss, and silence — not overlapping human voices or heavy reverb (which require ML source separation). On short speech clips, pass `--no-notch` so vocal harmonics aren't treated as steady hum.
- **macOS note:** `ffmpeg` enforces a 60s timeout to fail clearly on iCloud-evicted (`dataless`) files.

## Layout Boundaries

- `core/` — Plain-contract DSP, audio restoration, SQLite WAL Merkle ledger, FastAPI gateway, and pytest suite.
- `codex/` — Optional architectural spec (`MDR01_SPEC.md`) and Godot 4 WebSocket/shader visualizer bridge.
- `ops/` — macOS `launchd` daemon template and bootstrap script.
