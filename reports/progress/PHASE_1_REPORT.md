# Phase 1 report: dataset audit and methodology (2026-12-21)

**Status: complete.** (The code was written before the CSV arrived; the real run happened at the start of Phase 2.)

## Results (from `results/tables/phase1/`)
- SHA-256 `f7129d10…28beba2` matches the recorded original; 15,000 × 32; unchanged after the run.
- `row_id` verified against all 15,000 file lines (`source_file_line = row_id + 2`).
- No missing values, duplicates, unparsable or out-of-assumed-range values, or category variants. Timestamps: one format, 2024-01-01 00:00 to 2024-11-08 11:30, a complete 30-minute stream; no duplicate timestamps.
- 30 sensors, 453-553 readings each; median per-sensor interval median 10.5 h; largest gap 134 h.
- Classes: Optimal 42.55%, Dry_Stress 23.71%, Adverse 22.41%, High_Humidity 7.29%, Heat_Stress 4.03%.
- Irrigation: status On, amount > 0 and flow > 0 occur exactly for Dry_Stress.
- Inferred threshold rule, development rows: 8 exceptions in 11,952 (99.93%). Descriptive, not official.
- Proxies (development): soil temperature rebuilds air temperature (R² 0.92); ET is rebuilt from solar, temperature, humidity and wind (R² > 0.999). Without L3 and P4 (B_noP), numeric features still rebuild humidity (R² 0.47) and temperature (0.28).
- T1 14,970 usable; T2 3,932. See `phase1_methodology.md` section 2.

## Tests
9 Phase 1 tests pass; notebook 01 executed on the real data.
