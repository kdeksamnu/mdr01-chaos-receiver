# MDR-01 Chaos Receiver — Project Instructions

## Architecture Boundaries
- **`core/` (Track A — Plain-Contract Engineering):** Strictly standard RF DSP, SQLite WAL Merkle ledger, FastAPI `:8765` gateway, and Pytest suites. No mythic or liturgical naming in APIs, JSON keys, or database schemas.
- **`codex/` (Track B — MLAOS-Prime / Omni-Codex Ω):** Formal doctrine (`MDR01_SPEC.md`) and Godot 4 spatial visualizer bridge.

## Non-Negotiable Invariants
1. **Lex I (Append-Only Persistence):** SQLite MUST run in `WAL` mode with `PRAGMA synchronous = FULL`, `BEFORE UPDATE` and `BEFORE DELETE` `RAISE(ABORT, 'LEX_I_VIOLATION: ...')` triggers, and genesis-to-head SHA-256 Merkle chaining.
2. **Synthetic-First Testing:** Default to `MODE=SYNTHETIC`. Every commit must pass `pytest -v` across all 9 `FDE9/LK9` states and Lex I abort tests without physical SDR hardware attached.
3. **Environment Safety:** Retain all keys in `.env.example` (`MODE`, `CENTER_FREQ_HZ`, `SAMPLE_RATE_HZ`, `SAMPLES_PER_FRAME`, `GAIN_DB`, `DB_PATH`, `GATEWAY_HOST`, `GATEWAY_PORT`). Never hardcode secrets or enable RTL-SDR `IF AGC`.
4. **Local Skill:** Always apply `.agent/skills/mdr01-rf-dsp-transducer/SKILL.md` for DSP math, `FDE9/LK9` thresholds, and RTL-SDR Blog V4 handling.
