# Vibration Trend Classification

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/avisii1680769-cell/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/avisii1680769-cell/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty **u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08**: classify an irregularly sampled vibration series into `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimate `onset_time`.

## Usage

`main.py` is a single Python 3.13 stdlib-only file. It reads every `*.json` case from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per case to `MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem:

```json
{"label": "sustained_rise", "onset_time": 42.0869}
```

Run:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

## Method

All analysis is done in log space (`y = ln value`):

1. **Inactive floor removal** — a large log-gap separating a low cluster that is interleaved in time (or a time-prefix/suffix with a tiny low/high ratio) marks inactive floor readings.
2. **Glitch removal** — a reading over 3x the median of its neighbours (with both adjacent neighbours under 1.6x) is an isolated sensor glitch. Glitches are excluded from level fits but kept in active counts and time spans, as the rules require.
3. **Rules A and B** — fewer than 15 active readings, or an active span under 14 days, is `insufficient_data` before any shape analysis.
4. **Median filter (window 5) + binary segmentation** on the filtered log values (SSE via prefix sums; a split needs a level difference of at least 0.15 log and a t-statistic of at least 4). Adjacent segments whose levels differ by under 0.10 log are merged.
5. **Shape classification** — upward transitions between adjacent segments are examined largest first. A transition is a spike when a later segment returns within 0.30 log of the pre level after an elevation of at least 2 days and 4 readings with a drop of at least 0.30 log. Otherwise the rise/step split uses the ratio of the largest transition to the total change (end level minus start level): ratio under 0.6 is a `sustained_rise`, otherwise a `step_stable`. A step is rejected when the post level already appeared well before the transition or the pre level recurs well after it (recurring operating levels mimic steps).
6. **Onsets** — for a step or spike, the first 3 consecutive raw readings above the mid-level between the pre and post segment levels, searched near the transition boundary; the onset is the midpoint with the previous reading. For a sustained rise, the first persistent crossing of (90th percentile of the pre-rise level) + 0.05 log. Both give the midpoint of the two adjacent active readings bracketing the change, which is exactly how the reference onsets are defined.
7. **Confirmation** — a detected change needs at least 6 readings strictly before the onset spanning at least 10 days and at least 7 readings at/after the onset spanning at least 14 days. If unconfirmed, rule C is checked (a clear upward departure only at the very end with 2-5 elevated readings and under 7 days from the departure midpoint to the last reading gives `insufficient_data`); otherwise the case is `no_change`.

## Verification

- All 8 public examples reproduce their reference outputs exactly (label) with onsets within 4 days: **8/8**, verified with the kit's reference checker.
- Deterministic: two runs produce identical output bytes.
- Fast: a 30000-element worst-case input runs in about 0.35 s (cap is 1.2 s per case).
