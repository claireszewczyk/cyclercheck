"""One job: files in, findings and tables out. The web app, the harness and the CLI all call this.

A profile is the customer's settings for a test program, for example:
  {"domain": "battery", "eol_frac": 0.8, "nominal_ah": 2.5}
  {"domain": "telemetry", "baseline": {"type": "fraction", "value": 0.3}, "exog_prefix": "cmd_"}
  {"domain": "runs", "reference_runs": ["run01", "run02"]}
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import battery, mapping as mp, qc, timeseries
from .findings import Finding, attach_confidence
from .parsers import ParseError, RawTable, read_any


@dataclass
class JobResult:
    status: str = "ok"                 # ok | needs_mapping | failed
    findings: list = field(default_factory=list)
    units: dict = field(default_factory=dict)        # unit id -> analysis output (cell, channel set, run set)
    mappings_needed: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    qc: list = field(default_factory=list)            # qc.Check objects, each tagged with its unit
    needs_review: bool = False
    review_reasons: list = field(default_factory=list)


def _map_conf(m) -> float:
    req = [fm for k, fm in m.fields.items() if k in ("time_s", "voltage_V", "current_A")] or list(m.fields.values())
    return float(min((fm.confidence for fm in req), default=0.0)) if m.status != "confirmed" else 0.99


def _thin(df: pd.DataFrame, cols: list[str], n: int = 4000) -> pd.DataFrame:
    cols = [c for c in cols if c in df]
    step = max(1, len(df) // n)
    return df[cols].iloc[::step].reset_index(drop=True)


def load(files: list[tuple[str, str]], customer_id: str | None = None, store: mp.MappingStore | None = None,
         llm=None, force_mapping: dict | None = None) -> tuple[list[tuple[RawTable, mp.Mapping]], JobResult]:
    """Parse and map every file. Unconfirmed mappings stop the job until the customer confirms them."""
    res = JobResult()
    out = []
    for path, name in files:
        try:
            tables = read_any(path, name)
        except ParseError as e:
            res.messages.append(str(e))
            continue
        for t in tables:
            fp = mp.fingerprint(t)
            m = None
            if force_mapping and fp in force_mapping:
                m = force_mapping[fp]
            elif store and customer_id:
                m = store.lookup(customer_id, fp)
            if m is None:
                m = mp.propose(t, llm=llm)
                known_vendor = t.instrument is not None and not m.uncertain
                if store is not None and not known_vendor:
                    res.mappings_needed.append({"file": name, "part": t.part, "fingerprint": fp, "proposal": m.to_json(),
                                                "headers": t.headers[:200], "notes": t.notes + m.notes})
                    continue
            out.append((t, m))
    if res.mappings_needed:
        res.status = "needs_mapping"
    return out, res


def run(files: list[tuple[str, str]], profile: dict, customer_id: str | None = None, store=None, llm=None,
        force_mapping: dict | None = None, review_threshold: float = 0.8, history: list | None = None) -> JobResult:
    t0 = time.time()
    pairs, res = load(files, customer_id, store, llm, force_mapping)
    res.timings["parse_s"] = round(time.time() - t0, 2)
    if res.status == "needs_mapping" or not pairs:
        if not pairs and res.status == "ok":
            res.status = "failed"
        return res
    domain = profile.get("domain", "battery")
    t1 = time.time()
    if domain == "battery":
        for t, m in pairs:
            df = mp.apply(t, m)
            if not {"time_s", "voltage_V", "current_A"} <= set(df.columns):
                res.messages.append(f"{t.source}: no time, voltage and current columns after mapping; skipped.")
                continue
            uid = f"{t.source}" + (f" [{t.part}]" if t.part else "")
            a = battery.analyse(df, eol_frac=profile.get("eol_frac", 0.8), nominal_ah=profile.get("nominal_ah"))
            for f in a["findings"]:
                f.where.setdefault("unit", uid)
            checks = qc.battery_checks(df, a["cycles"], profile, _map_conf(m)) + qc.finding_consistency(a["findings"])
            a["history_summary"] = qc.summary_for_history(a["cycles"], a["trend"])
            if history is not None:
                checks += qc.history_checks(a["history_summary"], history)
            for c in checks:
                c.unit = uid
            res.qc += checks
            res.units[uid] = a
            res.findings += a["findings"]
    elif domain == "telemetry":
        for t, m in pairs:
            df = mp.apply(t, m)
            exog = [c for c in df.columns if profile.get("exog_prefix") and str(c).startswith(profile["exog_prefix"])]
            skip = set(exog) | {"time_s", "datetime", "record", "cycle", "step", "step_type"} | set(profile.get("ignore", []))
            chans = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
            n = len(df)
            b = profile.get("baseline", {"type": "fraction", "value": 0.3})
            if b["type"] == "rows":
                mask = np.arange(n) < int(b["value"])
            elif b["type"] == "time" and "time_s" in df:
                mask = df["time_s"].to_numpy() <= float(b["value"])
            else:
                mask = np.arange(n) < int(b.get("value", 0.3) * n)
            a = timeseries.analyse_channels(df, chans, mask, exog_cols=exog or None, forecast=profile.get("forecast", True), params=profile.get("detector", {}))
            uid = t.source + (f" [{t.part}]" if t.part else "")
            for f in a["findings"]:
                f.where.setdefault("unit", uid)
            a["baseline_rows"] = int(mask.sum())
            a["rows"] = n
            a["series"] = _thin(df, ["time_s"] + chans[:6])
            a["channels"] = chans
            for c in qc.channel_checks(df, chans, int(mask.sum())):
                c.unit = uid
                res.qc.append(c)
            res.units[uid] = a
            res.findings += a["findings"]
    elif domain == "runs":
        runs = {}
        for t, m in pairs:
            df = mp.apply(t, m)
            runs[os.path.splitext(t.source)[0] + (f"/{t.part}" if t.part else "")] = df
        chans = sorted(set.intersection(*[set(c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and c not in ("time_s", "record")) for d in runs.values()]))
        ref = profile.get("reference_runs") or list(runs)[: max(3, len(runs) // 3)]
        a = timeseries.compare_runs(runs, chans, ref)
        a["reference"] = ref
        a["channels"] = chans
        res.units["runs"] = a
        res.findings += a["findings"]
    res.timings["analyse_s"] = round(time.time() - t1, 2)
    if not profile.get("include_trend_extension", False):
        # Extending a capacity trend reads like a life prediction; customers have to ask for it, and it always
        # carries its measured error. Off by default.
        res.findings = [f for f in res.findings if f.type != "eol_projection"]
    for f in res.findings:
        attach_confidence(f, threshold=review_threshold)
    res.needs_review, res.review_reasons = qc.needs_review(res.qc, res.findings)
    return res
