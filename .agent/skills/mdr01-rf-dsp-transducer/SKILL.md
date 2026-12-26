---
name: mdr01-rf-dsp-transducer
description: Paraconsistent RF DSP-to-FDE9/LK9 transducer rules, 9-state synthetic IQ test vectors, Apple Silicon RTL-SDR Blog V4 hardware constraints, and Lex E provenance tagging for MDR-01.
---

# MDR-01 RF DSP Transducer Skill

## 1. Hardware & Sampling Constraints (RTL-SDR Blog V4 on Apple Silicon)
- **Sample Rate:** `2,048,000` Hz (`2.048 MSPS`)
- **Frame Size:** `24,576` complex64 samples (~`12.0 ms` window, aligned to `84.000 Hz` `ML84_RING` cadence)
- **Default Band:** `915,000,000` Hz (Unlicensed US 915 MHz ISM band)
- **Gain Rule (CRITICAL):** NEVER use `'auto'` gain or `IF AGC` on the RTL-SDR Blog V4. Always pass an explicit float `GAIN_DB` (default `20.7`) from `.env` so power measurements remain repeatable across frames.
- **Pre-Flight Check:** Verify driver recognition via `rtl_test -t` (zero `PLL not locked` errors) before switching `.env` from `MODE=SYNTHETIC` to `MODE=LIVE`.

## 2. DSP Metrics Contract (`core/dsp/metrics.py`)
Every IQ window (`np.ndarray`, `complex64`, normalized to `[-1.0, 1.0]`) must compute:
1. `snr_db`: Peak-to-median FFT power spectral density ratio in dB.
2. `spectral_ent`: Normalized Shannon entropy of the FFT PSD (`0.0` pure tone to `1.0` flat white noise).
3. `kurtosis`: Pearson (non-Fisher) kurtosis of the IQ magnitude envelope (`~3.0` Gaussian, `>10.0` impulsive).
4. `phase_coherence`: `abs(mean(exp(1j * angle(iq[1:] * conj(iq[:-1])))))` (`0.0` chaotic to `1.0` locked).
5. `clipping_ratio`: Fraction of samples where `|I| > 0.98` or `|Q| > 0.98`.

## 3. Nine-Valued `FDE9/LK9` RF Mapping (`0x00`–`0x08`)
Evaluate in strict priority order:
- `0x07 S` (**Saturated**): `clipping_ratio > 0.02` (ADC rail overload / self-loop)
- `0x08 X` (**Extreme**): `kurtosis > 10.0` (EMP / spark-gap / impulsive transient)
- `0x00 N` (**Null**): `snr_db < 3.0` and `spectral_ent > 0.92` (thermal noise floor)
- `0x06 D` (**Degraded**): `snr_db > 10.0`, `spectral_ent > 0.85`, `phase_coherence < 0.25` (wideband jamming / microwave leakage)
- `0x02 F` (**False**): Coherent lock (`snr_db > 12.0`, `phase_coherence > 0.75`) failing preamble/CRC structural validation
- `0x01 T` (**True**): `snr_db > 12.0`, `phase_coherence > 0.75`, `spectral_ent < 0.50` (clean locked carrier)
- `0x03 B` (**Both**): `snr_db > 10.0`, `0.35 <= phase_coherence <= 0.75` (co-channel superposition collision)
- `0x04 Q` (**Quasi-True**): `3.0 <= snr_db <= 10.0`, `spectral_ent < 0.88` (weak / sub-noise spread spectrum)
- `0x05 U` (**Uncertain**): Fallback for multipath fading and phase-smeared reflections

## 4. Epistemic Provenance (Lex E)
Never conflate tiers in code comments, logs, or docs:
- `VALIDATED`: Classical RF/DSP math (`FFT`, `SNR`, `Kurtosis`, `pyrtlsdr`).
- `IMPLEMENTED`: Runnable Python modules, SQLite WAL triggers, Merkle chain verifier.
- `SPECIFIED` / `MODELED`: `FDE9/LK9` threshold boundaries and `ML84_RING` alignment.
- `MEASURED`: Only unlocked after live RTL-SDR captures are written to `ash_archive_stratum.db`.
