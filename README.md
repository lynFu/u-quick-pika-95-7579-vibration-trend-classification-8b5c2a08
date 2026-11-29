# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lynFu/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lynFu/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun Vibration Trend Classification bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): given a series of vibration readings (`timestamps`, `values`), classify its trend as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimate the onset time of a change when there is one.

## Method

`main.py` (Python 3.13, standard library only, fully deterministic) works in log space:

1. **Inactive / glitch removal.** Low floor readings (sensor inactive) are separated from active readings by a gap in the sorted values, confirmed by interleaving or by the level before/after the block. Isolated sensor glitches are flagged against their neighbours and excluded from level estimates (they still count as active readings).
2. **Insufficient data (rules A/B/C).** Fewer than 15 active readings, an active span under 14 days, or a clear upward departure only in the last 2–5 elevated readings, each give `insufficient_data`.
3. **Baseline.** The baseline level and noise are estimated robustly from medians of consecutive 6-reading groups (median / MAD), so daily/weekly cycles and a restart transient do not inflate them.
4. **Departure + onset.** The first group whose median clears the baseline by a threshold starts a departure, confirmed by a dense run of elevated readings (which also rejects scattered cycle peaks from a slow drift). The onset is found by walking back from the first sustained elevated reading to the last baseline reading (one dip allowed, never across a >10-day gap — a step across an inactive period sits in the gap); for a gradual rise the walk-back is extended with a lower threshold.
5. **Confirmation and shape.** A change needs ≥6 readings spanning ≥10 days before onset and ≥7 spanning ≥14 days after it. The post-onset shape is then classified: a peak that recovers toward the baseline is a `spike_recovery`; a level that keeps climbing (tail rise, total rise, or tail regression slope) is a `sustained_rise`; a flat new plateau is a `step_stable`. Recurring operating levels and a slow uniform drift are `no_change`.

## Validation

- Public examples: **8/8** (labels and onsets all within tolerance; dev-1 and dev-4 onsets exact).
- Synthetic stress suite (26 cases: rules A/B/C, sparse sampling, gaps, restart transients, glitches, tail-only departures, steps across gaps/floor blocks, overshoots, 2-stage and slowing rises, recurring levels): **26/26**.
- A further 50-case multi-seed sweep: **48/50** — the two misses are onset-only (labels correct) on very gradual rises whose early slope is masked by a cycle trough.
- Deterministic: two runs on the same input produce byte-identical output. Each case runs in ~50 ms (limit 1.2 s).

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads `<id>.in` (one JSON line: `{"timestamps": [...], "values": [...]}`) and writes `<id>.out` (one JSON line: `{"label": ..., "onset_time": ...}`).

## License

MIT — see [LICENSE](LICENSE).
