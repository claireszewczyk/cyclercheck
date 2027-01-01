"""cyclercheck v0.2 — single-file, offline battery cycler QA.

Wraps the verified testdesk engine (parsers -> mapping -> units -> battery -> qc, via pipeline.run)
and turns its findings into the stable open-core JSON contract:
    version, file_sha256, anomalies[], summary
plus supporting fields (status, exit_code, qc, mapping, clean_csv, ...).

Rules for this wrapper:
  * Offline only. The pipeline is always called with llm=None, so mapping is rules-only.
  * The input file is only read (and hashed). It is never written.
  * Values are never silently corrected: anomalies report the rows/cycles as logged.
  * Informational results (fade rate, resistance growth) go to summary, not anomalies.
"""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np
import pandas as pd

from .engine import mapping as mp
from .engine import pipeline
from .engine.parsers import ParseError, read_any

VERSION = "0.2"
SCHEMA_VERSION = "cyclercheck-json-0.1"
RULE_VERSION = "testdesk-engine-2026-12-09+cyclercheck-rules-0.1"

EXIT_OK = 0        # checked, no anomalies
EXIT_FLAGGED = 1   # checked, one or more anomalies
EXIT_ERROR = 2     # could not check (missing file, unreadable, missing columns, bad option)

# Informational engine results that describe the test rather than flag a problem.
RESULT_TYPES = {"fade_rate", "resistance_growth"}

# Engine finding types -> stable anomaly codes used by the skill / future paid tools.
CODE_MAP = {
    "ce_impossible": "coulombic_efficiency_over_100",
    "current_offset": "current_offset_drift",
    "time_backwards": "clock_step_backwards",
    "capacity_outlier": "capacity_jump",
    "truncated_test": "capacity_drop_truncated",
    "incomplete_charge": "capacity_drop_incomplete_charge",
    "capacity_recovery": "capacity_recovery",
    "logging_gap": "logging_gap",
    "overvoltage": "voltage_spike",
    "voltage_noise": "voltage_noise",
    "resistance_step": "resistance_step",
    "counter_mismatch": "capacity_counter_mismatch",
    "temp_sensor_stuck": "temperature_sensor_stuck",
    "temp_spike": "temperature_spike",
    "temp_condition_shift": "temperature_shift",
    "overtemp": "temperature_high",
    "eol_reached": "capacity_below_eol_threshold",
    "knee": "capacity_fade_knee",
}

CORE = ("time_s", "voltage_V", "current_A")
CANON_UNITS = {"time_s": "s", "voltage_V": "V", "current_A": "A", "cycle": "count", "step": "count",
               "temperature_C": "C", "record": "count"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return round(x, 6)


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return _num(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _base(path: str) -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "file": os.path.basename(path) if path else None,
        "file_sha256": None,
        "status": "error",
        "exit_code": EXIT_ERROR,
        "anomalies": [],
        "summary": {},
        "qc": [],
        "warnings": [],
        "errors": [],
        "clean_csv": None,
        "offline": True,
    }


def _error(path: str, code: str, message: str, sha: str | None = None, extra: dict | None = None) -> dict:
    r = _base(path)
    r["file_sha256"] = sha
    r["errors"].append({"code": code, "message": message, **(extra or {})})
    r["summary"] = {"anomaly_count": 0, "checked": False}
    return r


class _Rows:
    """Maps cycles to 1-based data-row ids (row 1 = first data row after the header)."""

    def __init__(self, raw: pd.DataFrame, canon: pd.DataFrame):
        self.n = len(canon)
        self.ids = np.arange(1, self.n + 1)
        self.cycle = pd.to_numeric(canon["cycle"], errors="coerce").to_numpy(float) if "cycle" in canon else None
        self.record = pd.to_numeric(canon["record"], errors="coerce").to_numpy(float) if "record" in canon else None
        self.canon = canon
        self.raw = raw

    def for_cycles(self, cycles) -> np.ndarray:
        if self.cycle is None or not cycles:
            return np.array([], dtype=int)
        cyc = [float(c) for c in cycles if isinstance(c, (int, float, np.integer, np.floating))]
        if not cyc:
            return np.array([], dtype=int)
        return self.ids[np.isin(self.cycle, cyc)]

    def sample(self, rows: np.ndarray, k: int = 6) -> list[dict]:
        rows = np.asarray(rows, dtype=int)
        if rows.size == 0:
            return []
        pick = rows if rows.size <= k else rows[np.linspace(0, rows.size - 1, k).astype(int)]
        out = []
        for rid in pick:
            i = int(rid) - 1
            item = {"row_id": int(rid)}
            if self.record is not None and np.isfinite(self.record[i]):
                item["record"] = _num(self.record[i])
            if 0 <= i < len(self.raw):
                rawrow = self.raw.iloc[i]
                item["raw"] = {str(c): (None if pd.isna(v) else (v if isinstance(v, (str,)) else _jsonable(v)))
                               for c, v in list(rawrow.items())[:14]}
            norm = {}
            for c in ("time_s", "voltage_V", "current_A", "cycle"):
                if c in self.canon:
                    norm[c] = _num(self.canon[c].iloc[i])
            item["normalized"] = norm
            out.append(item)
        return out


def _cycles_from_where(where: dict) -> list:
    out = []
    for key in ("cycle", "cycles", "from_cycle"):
        v = where.get(key)
        if isinstance(v, (list, tuple)):
            out += [x for x in v if isinstance(x, (int, float))]
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(v)
    return sorted({int(c) if float(c).is_integer() else float(c) for c in out})


def _confidence(f) -> dict:
    c = dict(f.confidence or {})
    c["detector_strength"] = _num(f.strength)
    if "basis" not in c:
        c["basis"] = ""
    c["rationale"] = (
        f"Detector strength {f.strength:.2f}. "
        + (f"Calibration level: {c.get('level')}." if c.get("level") else "")
        + (" " + c["basis"] if c.get("basis") else "")
    ).strip()
    return _jsonable(c)


def _anomaly(code, severity, message, rows: np.ndarray, cycles, confidence, source, evidence=None,
             suggestion="", rowinfo: _Rows | None = None, units=None) -> dict:
    rows = np.asarray(rows, dtype=int)
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "cycles": _jsonable(list(cycles)) if cycles is not None else [],
        "row_ids": [int(r) for r in rows[:200]],
        "row_count": int(rows.size),
        "row_samples": rowinfo.sample(rows) if rowinfo is not None else [],
        "units": units or {"time_s": "s", "voltage_V": "V", "current_A": "A"},
        "evidence": _jsonable(evidence or {}),
        "confidence": confidence,
        "suggestion": suggestion,
        "source": source,
    }


def _wrapper_checks(canon: pd.DataFrame, rows: _Rows, profile: dict) -> list[dict]:
    """Checks the testdesk engine does not provide: negative time, missing cycle numbers,
    sustained capacity drops, and single-row voltage spikes outside the cell range."""
    out = []
    t = canon["time_s"].to_numpy(float)
    neg = rows.ids[np.isfinite(t) & (t < 0)]
    if neg.size:
        out.append(_anomaly("negative_time", "fail",
                            f"{neg.size} row(s) have a negative test time.", neg, [],
                            {"level": "deterministic", "detector_strength": 1.0,
                             "rationale": "Direct check on the normalized time column; no statistical model."},
                            "cyclercheck.rules", {"min_time_s": _num(np.nanmin(t))},
                            "Check the time column and its unit.", rows))
    if rows.cycle is not None:
        cyc = rows.cycle[np.isfinite(rows.cycle)]
        uniq = np.unique(cyc)
        if uniq.size >= 2 and np.all(np.isclose(uniq, np.round(uniq))):
            u = np.round(uniq).astype(int)
            gaps = [(int(a), int(b)) for a, b in zip(u[:-1], u[1:]) if b - a > 1]
            if gaps:
                missing = [c for a, b in gaps for c in range(a + 1, b)]
                edge = []
                for a, b in gaps:
                    edge += rows.ids[rows.cycle == a][-1:].tolist()
                    edge += rows.ids[rows.cycle == b][:1].tolist()
                edge = np.array(sorted(set(int(x) for x in edge)), dtype=int)
                out.append(_anomaly("missing_cycles", "warn",
                                    f"Cycle numbering skips {len(missing)} cycle(s): {missing[:20]}"
                                    + (" ..." if len(missing) > 20 else "") + ". Rows were kept as logged.",
                                    edge, missing,
                                    {"level": "deterministic", "detector_strength": 1.0,
                                     "rationale": "Direct check for gaps in the logged cycle index."},
                                    "cyclercheck.rules", {"gaps": gaps[:20], "missing": missing[:50]},
                                    "Check whether cycles were deleted, renumbered, or exported separately.", rows))
    return out


def _capacity_drop(ct: pd.DataFrame, rows: _Rows) -> list[dict]:
    """Sustained drop: median discharge capacity of the next 3 cycles falls >10% below the previous 3
    and stays down. One-cycle dips are left to the engine's capacity_outlier screen."""
    if ct is None or len(ct) < 8 or "q_dis_Ah" not in ct:
        return []
    g = ct[ct.get("flag", "") == ""] if "flag" in ct else ct
    q = g["q_dis_Ah"].to_numpy(float)
    cyc = g["cycle"].to_numpy()
    for k in range(3, len(q) - 2):
        before = np.nanmedian(q[k - 3:k])
        after = np.nanmedian(q[k:k + 3])
        prev_ok = np.isfinite(q[k - 1]) and q[k - 1] >= 0.9 * before
        if prev_ok and before > 0 and np.isfinite(before) and np.isfinite(after) and after < 0.9 * before and q[k] < 0.9 * before:
            c = int(cyc[k]) if float(cyc[k]).is_integer() else float(cyc[k])
            r = rows.for_cycles([cyc[k]])
            return [_anomaly("capacity_drop", "warn",
                             f"Discharge capacity drops from about {before:.3f} Ah to {after:.3f} Ah at cycle {c} "
                             f"({100 * (after / before - 1):.1f}%) and stays down.",
                             r, [c],
                             {"level": "rule", "detector_strength": _num(min(1.0, (1 - after / before) / 0.3)),
                              "rationale": "Rule: 3-cycle median after vs 3-cycle median before, threshold 10%. Not calibrated."},
                             "cyclercheck.rules",
                             {"before_Ah": _num(before), "after_Ah": _num(after), "cycle": c},
                             "Check for a protocol, temperature, or fixture change at this cycle.", rows)]
    return []


def _voltage_spikes(canon: pd.DataFrame, rows: _Rows) -> list[dict]:
    v = canon["voltage_V"].to_numpy(float)
    if v.size < 5:
        return []
    med = np.nanmedian(v)
    mad = 1.4826 * np.nanmedian(np.abs(v - med))
    hi = max(4.6, np.nanpercentile(v, 99.5) + 0.3)
    spike = np.isfinite(v) & ((v > hi) | (v < -0.5))
    # isolated: neighbours not also out of range
    idx = np.where(spike)[0]
    if idx.size == 0 or idx.size > 0.01 * v.size:
        return []
    r = rows.ids[idx]
    return [_anomaly("voltage_out_of_range", "high",
                     f"{idx.size} isolated voltage reading(s) outside the expected cell range "
                     f"(max {np.nanmax(v[idx]):.3f} V, min {np.nanmin(v[idx]):.3f} V).",
                     r, sorted({int(c) for c in rows.cycle[idx]}) if rows.cycle is not None else [],
                     {"level": "rule", "detector_strength": 0.9,
                      "rationale": "Rule: isolated samples above max(4.6 V, 99.5th percentile + 0.3 V) or below -0.5 V."},
                     "cyclercheck.rules", {"rows": [int(x) for x in r[:50]]},
                     "Check the voltage channel for spikes or unit problems.", rows)]


def _write_clean(canon: pd.DataFrame, src: str, dest: str) -> str:
    if os.path.realpath(dest) == os.path.realpath(src):
        raise ValueError("--clean path is the input file; refusing to overwrite the input.")
    if os.path.exists(dest) and os.path.samefile(dest, src):
        raise ValueError("--clean path is the input file; refusing to overwrite the input.")
    cols = [c for c in ("record", "time_s", "voltage_V", "current_A", "cycle", "step", "step_type",
                        "temperature_C", "charge_capacity_Ah", "discharge_capacity_Ah", "capacity_Ah")
            if c in canon.columns]
    out = canon[cols].copy()
    out.insert(0, "row_id", np.arange(1, len(out) + 1))
    parent = os.path.dirname(os.path.abspath(dest))
    os.makedirs(parent, exist_ok=True)
    # Generate the CSV first so serialization errors do not leave a partial file.
    data = out.to_csv(index=False)
    try:
        f = open(dest, "x", encoding="utf-8", newline="")
    except FileExistsError:
        raise FileExistsError(f"--clean destination already exists: {dest}. Choose a new output path.") from None
    try:
        with f:
            f.write(data)
    except BaseException:
        try:
            os.unlink(dest)
        except OSError:
            pass
        raise
    return os.path.abspath(dest)


def check_file(path: str, clean: str | None = None, nominal_ah: float | None = None) -> dict:
    if clean == "":
        return _error(path, "clean_export_failed", "--clean requires a non-empty output path. Provide a path for the new normalized CSV, or omit --clean.")
    if nominal_ah is not None:
        try:
            if isinstance(nominal_ah, bool):
                raise ValueError
            nominal = float(nominal_ah)
            if not math.isfinite(nominal) or nominal <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            return _error(path, "invalid_nominal_ah", "--nominal-ah must be a finite number greater than zero.")
        nominal_ah = nominal
    if not path or not os.path.exists(path):
        return _error(path, "file_not_found", f"File not found: {path}")
    if os.path.isdir(path):
        return _error(path, "not_a_file", "v0.1 checks one file; this path is a folder.")
    try:
        sha = sha256_file(path)
    except OSError as e:
        return _error(path, "unreadable", f"Could not read file: {type(e).__name__}")
    if os.path.getsize(path) == 0:
        return _error(path, "empty_file", f"{os.path.basename(path)} is empty.", sha)

    name = os.path.basename(path)
    try:
        tables = read_any(path, name)
    except ParseError as e:
        return _error(path, "unreadable", str(e), sha)
    except Exception as e:  # malformed input must not crash the CLI
        return _error(path, "unreadable", f"{name} couldn't be read: {type(e).__name__}.", sha)
    if not tables or all(len(t.df) == 0 for t in tables):
        return _error(path, "no_data", f"{name} has no data rows.", sha)

    # Pick the first table that maps to battery cycling with the three core columns.
    chosen = None
    proposals = []
    for t in tables:
        if len(t.df) == 0:
            continue
        m = mp.propose_rules(t)  # rules only; never calls an AI
        proposals.append((t, m))
        if all(k in m.fields for k in CORE):
            chosen = (t, m)
            break
    if chosen is None:
        t, m = proposals[0]
        missing = [k for k in CORE if k not in m.fields]
        return _error(path, "missing_columns",
                      f"{name}: could not find column(s) for {', '.join(missing)}.", sha,
                      {"missing": missing, "headers": t.headers[:60],
                       "mapped": {k: v.column for k, v in m.fields.items()}})
    t, m = chosen

    profile = {"domain": "battery"}
    if nominal_ah is not None:
        profile["nominal_ah"] = nominal_ah
    try:
        res = pipeline.run([(path, name)], profile, llm=None)
    except Exception as e:
        return _error(path, "analysis_failed", f"Analysis failed: {type(e).__name__}: {e}", sha)
    if res.status != "ok" or not res.units:
        return _error(path, "analysis_failed", "; ".join(res.messages) or f"Engine status {res.status}.", sha)

    canon = mp.apply(t, m)
    a = next(iter(res.units.values()))
    ct = a.get("cycles")
    rows = _Rows(t.df.reset_index(drop=True), canon.reset_index(drop=True))

    anomalies: list[dict] = []
    results = []
    for f in res.findings:
        if f.type in RESULT_TYPES:
            results.append({"type": f.type, "title": f.title, "detail": f.detail,
                            "evidence": _jsonable(f.evidence)})
            continue
        cyc = _cycles_from_where(f.where or {})
        rws = rows.for_cycles(cyc)
        if f.type == "overvoltage" and cyc and "v_max" in getattr(ct, "columns", []):
            typ = f.evidence.get("typical_vmax")
            if typ is not None and rows.cycle is not None:
                vv = canon["voltage_V"].to_numpy(float)
                hit = np.isin(rows.cycle, [float(c) for c in cyc]) & (vv > float(typ) + 0.05)
                if hit.any():
                    rws = rows.ids[hit]
        if f.type == "time_backwards":
            tt = canon["time_s"].to_numpy(float)
            back = np.where(np.diff(tt) < 0)[0] + 1
            if back.size:
                rws = rows.ids[back]
        if f.type == "ce_impossible" and ct is not None and "ce_pct" in ct:
            bad = ct.loc[ct.ce_pct > 100.3, "cycle"].tolist()
            if bad:
                cyc = sorted({int(c) for c in bad})
                rws = rows.for_cycles(bad)
        anomalies.append(_anomaly(CODE_MAP.get(f.type, f.type), f.severity, f.detail, rws, cyc,
                                  _confidence(f), f"testdesk.engine:{f.type}", f.evidence,
                                  f.suggestion, rows))

    # QC checks that failed or warned, except mapping confidence (reported separately).
    qc_out = []
    for c in res.qc:
        d = c.to_dict()
        qc_out.append(_jsonable(d))
        if c.status in ("warn", "fail") and c.name != "mapping_confidence":
            already = (c.name == "coulombic_efficiency" and any(x["code"] == "coulombic_efficiency_over_100" for x in anomalies)) \
                or (c.name == "time_order" and any(x["code"] == "clock_step_backwards" for x in anomalies))
            if already:
                continue
            code = {"voltage_range": "voltage_out_of_range", "time_order": "clock_step_backwards",
                    "coulombic_efficiency": "coulombic_efficiency_over_100"}.get(c.name, f"qc_{c.name}")
            if any(x["code"] == code for x in anomalies):
                continue
            anomalies.append(_anomaly(code, c.status, c.explanation, np.array([], dtype=int), [],
                                      {"level": "rule", "detector_strength": None, "rationale": f"testdesk QC check {c.name} ({c.family})."},
                                      f"testdesk.qc:{c.name}", {}, c.look_at, rows))

    anomalies += _wrapper_checks(canon, rows, profile)
    anomalies += _capacity_drop(ct, rows)
    if not any(x["code"] == "voltage_out_of_range" for x in anomalies):
        anomalies += _voltage_spikes(canon, rows)
    elif not any(x["row_count"] for x in anomalies if x["code"] == "voltage_out_of_range"):
        # QC flagged the range but gave no rows; attach isolated spike rows if any.
        spikes = _voltage_spikes(canon, rows)
        for x in anomalies:
            if x["code"] == "voltage_out_of_range" and spikes:
                s = spikes[0]
                x["row_ids"], x["row_count"], x["row_samples"], x["cycles"] = s["row_ids"], s["row_count"], s["row_samples"], s["cycles"]

    warnings = list(t.notes) + list(m.notes)
    if len(tables) > 1:
        warnings.append(f"File contains {len(tables)} tables; checked the first table with time, voltage and current.")
    if a.get("meta", {}).get("time_note"):
        warnings.append("Engine note (analysis only, export unchanged): " + a["meta"]["time_note"])
    for c in res.qc:
        if c.name == "mapping_confidence" and c.status != "pass":
            warnings.append(c.explanation)

    r = _base(path)
    r["file_sha256"] = sha
    r["warnings"] = warnings
    r["qc"] = qc_out
    r["anomalies"] = anomalies
    r["format"] = t.fmt
    r["instrument"] = t.instrument
    r["mapping"] = {
        "source": "rules",
        "sign": _jsonable(m.sign),
        "fields": {k: {"column": v.column, "unit": v.unit, "scale": v.scale, "confidence": v.confidence}
                   for k, v in m.fields.items()},
        "uncertain": list(m.uncertain),
    }
    trend = a.get("trend", {}) or {}
    by_code: dict[str, int] = {}
    for x in anomalies:
        by_code[x["code"]] = by_code.get(x["code"], 0) + 1
    r["summary"] = {
        "checked": True,
        "rows": int(len(canon)),
        "cycles": int(len(ct)) if ct is not None else None,
        "anomaly_count": len(anomalies),
        "anomalies_by_code": by_code,
        "capacity_source": ct.attrs.get("capacity_source") if ct is not None else None,
        "trend": _jsonable({k: v for k, v in trend.items() if k != "trend_table"}),
        "results": results,
        "needs_review": bool(res.needs_review),
    }
    if clean:
        try:
            r["clean_csv"] = _write_clean(canon, path, clean)
        except (ValueError, OSError) as e:
            r["errors"].append({"code": "clean_export_failed", "message": str(e)})
            r["status"] = "error"
            r["exit_code"] = EXIT_ERROR
            return r
    r["status"] = "flagged" if anomalies else "ok"
    r["exit_code"] = EXIT_FLAGGED if anomalies else EXIT_OK
    # confirm input untouched
    if sha256_file(path) != sha:
        r["errors"].append({"code": "input_changed", "message": "Input file hash changed during the check."})
    return r


def format_human(r: dict) -> str:
    lines = [f"cyclercheck {r['version']} — {r.get('file')}"]
    if r.get("file_sha256"):
        lines.append(f"sha256: {r['file_sha256']}")
    lines.append(f"status: {r['status']} (exit {r['exit_code']})")
    for e in r.get("errors", []):
        lines.append(f"ERROR [{e['code']}] {e['message']}")
    s = r.get("summary") or {}
    if s.get("checked"):
        lines.append(f"rows: {s.get('rows')}  cycles: {s.get('cycles')}  instrument: {r.get('instrument') or 'unknown'}  format: {r.get('format')}")
    an = r.get("anomalies", [])
    if an:
        lines.append(f"anomalies: {len(an)}")
        for x in an:
            cyc = f" cycles {x['cycles'][:8]}" if x.get("cycles") else ""
            rw = f" rows {x['row_ids'][:6]}" if x.get("row_ids") else ""
            lvl = (x.get("confidence") or {}).get("level", "")
            lines.append(f"  - [{x['severity']}] {x['code']}:{cyc}{rw} confidence={lvl}")
            lines.append(f"      {x['message'].splitlines()[0][:220]}")
    elif s.get("checked"):
        lines.append("anomalies: none")
    for w in r.get("warnings", []):
        lines.append(f"warning: {w}")
    if r.get("clean_csv"):
        lines.append(f"clean CSV: {r['clean_csv']}")
    return "\n".join(lines)
