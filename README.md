# cyclercheck v0.2 — offline battery cycler file QA (open-core free core)

Experimental version 0.2 for checking a single battery cycler export locally.

Testing note: checks so far use synthetic files only. No real public dataset has been run yet.

`cyclercheck` checks **one** battery cycler export on the local machine and reports data-quality problems with affected cycles, row ids, raw values, and a confidence rationale. Lab data never leaves the machine: the tool makes no network calls, spends nothing, and never writes to the input file.

## Install / run

Python 3.10+ with `numpy` and `pandas` (tested on Python 3.13, pandas 3.0, numpy 2.5). No other runtime dependency for CSV/TSV/text exports.

```bash
python3 cyclercheck_cli.py check path/to/file.csv
python3 cyclercheck_cli.py check path/to/file.csv --json
python3 cyclercheck_cli.py check path/to/file.csv --json --clean path/to/clean.csv
python3 -m cyclercheck check path/to/file.csv --json
```

Optional: `--nominal-ah <Ah>` passes a rated capacity to the engine. It must be a finite number greater than zero.

`--clean` creates a new file and refuses to overwrite any existing file, including the input. An explicitly empty value is an error and exits with code 2; omit the option to skip the export.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Checked, no anomalies |
| 1 | Checked, one or more anomalies |
| 2 | Could not check (file missing, empty, unreadable/malformed, required columns missing, bad usage, or `--clean` destination already exists) |

## JSON contract (stable open-core boundary)

Top-level keys required by the v0.1 packaging spec: `version`, `file_sha256`, `anomalies`, `summary`.

```json
{
  "schema": "cyclercheck-json-0.1",
  "version": "0.2",
  "rule_version": "testdesk-engine-2026-12-09+cyclercheck-rules-0.1",
  "file": "cell.csv",
  "file_sha256": "<sha256 of the input bytes>",
  "status": "ok | flagged | error",
  "exit_code": 0,
  "format": "text",
  "instrument": "Arbin | Maccor | Neware | BioLogic | null",
  "anomalies": [
    {
      "code": "clock_step_backwards",
      "severity": "warn",
      "message": "plain-English explanation",
      "cycles": [10],
      "row_ids": [5198],
      "row_count": 1,
      "row_samples": [{"row_id": 5198, "record": 5198, "raw": {"...": "as logged"}, "normalized": {"time_s": 0, "voltage_V": 0, "current_A": 0, "cycle": 10}}],
      "units": {"time_s": "s", "voltage_V": "V", "current_A": "A"},
      "evidence": {},
      "confidence": {"level": "low", "detector_strength": 0.9, "rationale": "..."},
      "suggestion": "...",
      "source": "testdesk.engine:time_backwards"
    }
  ],
  "summary": {"checked": true, "rows": 0, "cycles": 0, "anomaly_count": 0, "anomalies_by_code": {}, "capacity_source": "...", "trend": {}, "results": [], "needs_review": false},
  "qc": [],
  "mapping": {"source": "rules", "sign": "...", "fields": {}, "uncertain": []},
  "warnings": [],
  "errors": [],
  "clean_csv": null,
  "offline": true
}
```

Every anomaly includes `confidence.detector_strength`. This value describes the strength of the rule or detector and is not a calibrated probability. It is `null` when a check does not provide a numeric value.

`row_id` is 1-based over data rows after the header row. `record` is the instrument's own record number when the file has one.

Anomaly codes covered by the synthetic fixtures: `coulombic_efficiency_over_100`, `current_offset_drift`, `clock_step_backwards`, `negative_time`, `missing_cycles`, `capacity_jump`, `capacity_drop`, `voltage_spike`, `voltage_out_of_range`. The engine can also emit other equipment findings (logging gaps, temperature sensor problems, resistance steps, and similar), passed through with stable codes.

Informational results such as fade rate and resistance growth are listed under `summary.results`, not as anomalies.

## What is reused

The engine under `cyclercheck/engine/` is copied byte-for-byte from `testdesk-build-2026-12-09.tgz` (SHA-256 `b4527e8354d81c1cbce7ea0dc1684a6443287222d46af41f9b0fbaacd45fbe82`):

- `parsers.py` — `sniff`, `read_any`, text/vendor readers
- `mapping.py` — `propose_rules`, `apply` (rules only)
- `units.py` — header/unit normalization
- `battery.py` — cycle table, screens, equipment findings
- `qc.py` — unit, physics, and consistency checks
- `pipeline.py` — `run`, always called with `llm=None`
- `findings.py`, `timeseries.py`, `calibration.json` — imported by the modules above

`synth.py` is included only to regenerate the synthetic fixtures.

The wrapper `cyclercheck/check.py` adds checks the engine does not have: negative time, gaps in cycle numbering, sustained capacity drops, and it attaches row ids. It does not modify engine code.

Binary vendor formats (BioLogic `.mpr`, Neware `.nda`, Arbin `.res`) need optional libraries that are not bundled. Text exports of those instruments are the v0.1 target. A vendor name detected from headers does not by itself prove compatibility with every export variant.

## Free core vs future paid tier

**Free open-core (this package):** single-file local QA, JSON result, optional clean CSV export of that one file, `SKILL.md` for a local AI agent.

**Future paid tier (not built, consumes this JSON only from outside):** hosted no-code web app, multi-channel fleet / batch monitoring, supplier-datasheet vs incoming-lot audits, calibration-partner channel health reports, human-reviewed audits. Nothing in this package imports, calls, or depends on paid features.

## Tests

```bash
python3 -m unittest discover -s tests -v
python3 fixtures/audit_fixtures.py
```

All fixtures in `fixtures/synthetic/` are synthetic (generated by `tools/make_fixtures.py`). `fixtures/public/` is the hook for public NASA/CALCE/Severson/Oxford samples; none are bundled yet.

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Optional binary readers in `parsers.py` mention third-party libraries with their own licenses (for example galvani, GPLv3); they are not bundled and are not imported for text files.
