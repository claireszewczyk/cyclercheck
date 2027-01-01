---
name: cyclercheck
description: Offline single-file battery cycler QA. Use when asked to check, QA, or sanity-check one Arbin, Maccor, Neware, or BioLogic cycling export (CSV, TSV, or text) on the local machine.
---

# cyclercheck — local battery cycler file check

## When to use

- The user asks to check one battery cycler file for data-quality problems.
- The file is a single cycling export: Arbin, Maccor, Neware, BioLogic text/`.mpt`, or a generic CSV/TSV with time, voltage, and current.

Do not use this for simulation, lifetime prediction, or uploading lab data anywhere.

## How to run

From the `cyclercheck-v0.2` folder:

```bash
python3 cyclercheck_cli.py check <file> --json
```

Optional clean export (normalized units, one row per logged row, creates a new file only):

```bash
python3 cyclercheck_cli.py check <file> --json --clean <output.csv>
```

## Rules

1. Run locally only. Do not upload the file, and do not call any web service.
2. Never modify or overwrite the input file or any existing file. If `--clean` points at the input or an existing path, the tool refuses and exits 2.
3. Do not silently correct values. Report what was flagged, with cycles and row ids.
4. Read the JSON. Required keys: `version`, `file_sha256`, `anomalies`, `summary`.

## Exit codes

- `0` — checked, no anomalies
- `1` — checked, anomalies found
- `2` — could not check; read `errors[]`

## What to surface

For each item in `anomalies[]`, report:

- `code` — especially `coulombic_efficiency_over_100`, `current_offset_drift`, `clock_step_backwards`, `missing_cycles`, `capacity_jump`, `capacity_drop`, `voltage_spike`, `voltage_out_of_range`, `negative_time`
- `cycles` and `row_ids` (`row_id` is 1-based over data rows after the header row)
- `confidence.level` and `confidence.rationale`
- `message`

If `clean_csv` is set, give the user that path.

If `status` is `error`, say the file could not be checked and quote `errors[0].message`. Missing columns are listed in `errors[0].missing`.

Informational fade or resistance trends are in `summary.results`, not anomalies. Do not present them as faults or as lifetime predictions.

## Open-core boundary

This skill is the free single-file core. Future paid features (hosted web app, fleet or batch monitoring, datasheet-vs-lot audits, reviewed audits) are out of scope and would only read this JSON from outside. Do not offer or simulate those features.
