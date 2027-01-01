"""From raw columns to canonical data, with a confirm-once flow.

1. A raw table has a fingerprint (format + normalised headers).
2. If the customer has confirmed a mapping for that fingerprint, use it silently.
3. Otherwise propose one: rules first (header names, units, value ranges, vendor hints), then the AI
   if it's switched on. The AI sees headers, units, per-column statistics and 12 sample rows,
   never the full file. Where the two disagree, the field is marked uncertain.
4. The proposal goes to the customer to confirm once. After that the fingerprint is remembered.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Could not infer format")

from .parsers import RawTable
from .units import CANONICAL, UNIT_OF_FIELD, name_score, split_header, unit_factor, unit_family

BATTERY_CORE = ("time_s", "voltage_V", "current_A")


def fingerprint(t: RawTable) -> str:
    cols = sorted(split_header(h)[0] + "|" + (split_header(h)[1] or "") for h in t.headers)
    return hashlib.sha256(json.dumps([t.fmt.split("_")[0], cols]).encode()).hexdigest()[:20]


@dataclass
class FieldMap:
    column: str
    unit: str | None = None          # unit of the raw column, e.g. "ma"
    scale: float = 1.0
    offset: float = 0.0
    confidence: float = 0.0          # 0..1
    reason: str = ""


@dataclass
class Mapping:
    fingerprint: str
    kind: str                         # battery_cycling | timeseries
    fields: dict[str, FieldMap] = field(default_factory=dict)
    sign: object = "positive_is_charge"   # or "positive_is_discharge" or {"from_column":..., "discharge_values": [...]}
    channels: list[str] = field(default_factory=list)  # extra numeric channels kept as-is (telemetry)
    status: str = "proposed"          # proposed | confirmed
    uncertain: list[str] = field(default_factory=list)
    source: str = "rules"             # rules | rules+ai | customer
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "fields"}
        d["fields"] = {k: v.__dict__ for k, v in self.fields.items()}
        return d

    @staticmethod
    def from_json(d: dict) -> "Mapping":
        m = Mapping(**{k: v for k, v in d.items() if k != "fields"})
        m.fields = {k: FieldMap(**v) for k, v in d.get("fields", {}).items()}
        return m


# ---------------------------------------------------------------- column statistics
def column_stats(df: pd.DataFrame, max_rows: int = 200_000) -> dict:
    s = df.head(max_rows)
    out = {}
    for c in s.columns:
        col = s[c]
        num = pd.to_numeric(col, errors="coerce")
        frac_num = float(num.notna().mean()) if len(col) else 0.0
        d = {"numeric_share": round(frac_num, 3)}
        if frac_num > 0.8:
            v = num.dropna().to_numpy(float)
            dv = np.diff(v) if v.size > 1 else np.array([0.0])
            d.update(min=float(np.min(v)), max=float(np.max(v)), mean=float(np.mean(v)), std=float(np.std(v)),
                     n_unique=int(min(len(np.unique(v[:20000])), 20000)), monotonic_share=float(np.mean(dv >= 0)),
                     integer_share=float(np.mean(np.isclose(v[:20000], np.round(v[:20000])))),
                     has_negative=bool((v < 0).any()), has_positive=bool((v > 0).any()))
        else:
            vals = col.dropna().astype(str)
            d.update(examples=list(dict.fromkeys(vals.head(2000)))[:8], n_unique=int(vals.nunique()))
            if pd.to_datetime(vals.head(50), errors="coerce").notna().mean() > 0.8:
                d["looks_like_datetime"] = True
        out[str(c)] = d
    return out


def _value_plausible(field_: str, st: dict, scale: float) -> float:
    """How plausible the column's values are for the field, after scaling (0..1)."""
    if field_ in ("step_type", "datetime"):
        if field_ == "datetime":
            return 1.0 if st.get("looks_like_datetime") else 0.0
        return 1.0 if st.get("numeric_share", 1) < 0.5 and 1 < st.get("n_unique", 0) < 40 else 0.0
    if "min" not in st:
        return 0.0
    lo, hi = st["min"] * scale, st["max"] * scale
    if field_ == "voltage_V":
        return 1.0 if -0.5 <= lo and hi <= 60 and hi - lo > 0.05 else 0.2 if hi < 1000 else 0.0
    if field_ == "current_A":
        return 1.0 if max(abs(lo), abs(hi)) < 5000 and st["has_negative"] or st["std"] > 0 else 0.3
    if field_ == "temperature_C":
        return 1.0 if -60 <= lo and hi <= 200 else 0.0
    if field_ == "time_s":
        return 1.0 if st["monotonic_share"] > 0.98 and hi > lo else 0.3 if st["monotonic_share"] > 0.9 else 0.0
    if field_ in ("cycle", "step", "record"):
        return 1.0 if st["integer_share"] > 0.99 and lo >= 0 else 0.0
    if field_.endswith("_Ah") or field_.endswith("_Wh"):
        return 1.0 if lo >= -1e4 and hi < 1e5 else 0.2
    return 0.5


# ---------------------------------------------------------------- rules-based proposal
def propose_rules(t: RawTable) -> Mapping:
    stats = column_stats(t.df)
    fp = fingerprint(t)
    cands: dict[str, list[tuple[float, FieldMap]]] = {}
    for col in t.headers:
        name, unit = split_header(col)
        st = stats[col]
        for f in CANONICAL:
            ns = name_score(name, f)
            fam = unit_family(unit)
            want = UNIT_OF_FIELD.get(f)
            if ns == 0 and unit and want in ("V", "A", "C", "Ah", "Wh") and fam == want and f not in ("capacity_Ah", "charge_capacity_Ah", "discharge_capacity_Ah", "charge_energy_Wh", "discharge_energy_Wh") or (ns == 0 and unit and want == "Ah" and fam == "Ah" and f == "capacity_Ah"):
                ns = 0.45  # the unit alone says what it is ("cell_v", "T_surface_degC")
            if ns == 0:
                continue
            if unit and want and fam != want:
                continue  # unit contradicts the field ("Current(V)" is not a current)
            sf = unit_factor(unit, f) if want else (1.0, 0.0)
            scale, off = sf if sf else (1.0, 0.0)
            vp = _value_plausible(f, st, scale)
            score = 0.55 * ns + 0.3 * vp + (0.15 if unit and fam == want else 0.0)
            reason = f"header '{col}'" + (f", unit {unit}" if unit else ", no unit in header") + f", values {'fit' if vp >= 0.9 else 'partly fit' if vp > 0.2 else 'do not fit'}"
            cands.setdefault(f, []).append((score, FieldMap(column=col, unit=unit, scale=scale, offset=off, confidence=round(min(score, 0.99), 2), reason=reason)))
    # Greedy assignment, best score first, one column per field.
    m = Mapping(fingerprint=fp, kind="timeseries")
    used: set[str] = set()
    flat = sorted(((s, f, fm) for f, lst in cands.items() for s, fm in lst), key=lambda x: -x[0])
    for s, f, fm in flat:
        if f in m.fields or fm.column in used or s < 0.45:
            continue
        m.fields[f] = fm
        used.add(fm.column)
    # Units missing from headers: infer from value ranges for the core fields.
    for f, fm in m.fields.items():
        st = stats[fm.column]
        if fm.unit is None and "max" in st:
            if f == "current_A" and max(abs(st["min"]), abs(st["max"])) > 50 and m.fields.get("voltage_V"):
                fm.unit, fm.scale = "ma?", 1e-3
                fm.reason += "; no unit given and values above 50, assumed mA (please confirm)"
                fm.confidence = min(fm.confidence, 0.5)
            if f == "voltage_V" and st["max"] > 100:
                fm.unit, fm.scale = "mv?", 1e-3
                fm.reason += "; no unit given and values above 100, assumed mV (please confirm)"
                fm.confidence = min(fm.confidence, 0.5)
    if all(k in m.fields for k in ("voltage_V", "current_A")):
        m.kind = "battery_cycling"
    if t.hint.get("sign"):
        m.sign = t.hint["sign"]
        m.notes.append(f"{t.instrument or 'Instrument'} layout recognised; sign convention taken from the vendor format.")
    elif m.kind == "battery_cycling":
        m.sign = detect_sign(t.df, m)
    # Everything numeric that isn't mapped stays as a named channel (telemetry, aux sensors).
    m.channels = [c for c in t.headers if c not in used and stats[c].get("numeric_share", 0) > 0.8]
    m.uncertain = [f for f, fm in m.fields.items() if fm.confidence < 0.7]
    if m.kind == "battery_cycling":
        for f in BATTERY_CORE:
            if f not in m.fields:
                m.uncertain.append(f)
    return m


def detect_sign(df: pd.DataFrame, m: Mapping) -> str:
    """Positive current while voltage rises means positive = charge. Uses the steepest stretches only."""
    try:
        v = pd.to_numeric(df[m.fields["voltage_V"].column], errors="coerce").to_numpy(float)
        i = pd.to_numeric(df[m.fields["current_A"].column], errors="coerce").to_numpy(float)
        n = min(len(v), 500_000)
        v, i = v[:n], i[:n]
        dv = np.gradient(v)
        ok = np.isfinite(dv) & np.isfinite(i) & (np.abs(i) > 0.05 * np.nanmax(np.abs(i)))
        if ok.sum() < 20:
            return "positive_is_charge"
        corr = np.nanmean(np.sign(i[ok]) * np.sign(dv[ok]))
        if corr < -0.2:
            m.notes.append("Current is negative while the cell charges in this file; flipped so positive means charge.")
            return "positive_is_discharge"
        return "positive_is_charge"
    except Exception:
        return "positive_is_charge"


# ---------------------------------------------------------------- AI proposal and merge
MAPPING_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["battery_cycling", "timeseries"]},
        "fields": {"type": "array", "items": {"type": "object", "properties": {
            "field": {"type": "string", "enum": list(CANONICAL)},
            "column": {"type": "string"},
            "unit": {"type": "string"},
            "reason": {"type": "string"}}, "required": ["field", "column", "unit", "reason"], "additionalProperties": False}},
        "sign": {"type": "string", "enum": ["positive_is_charge", "positive_is_discharge", "from_state_column", "unknown"]},
        "state_column": {"type": "string"},
        "discharge_values": {"type": "array", "items": {"type": "string"}},
        "questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["kind", "fields", "sign", "state_column", "discharge_values", "questions"],
    "additionalProperties": False,
}

MAPPING_SYSTEM = (
    "You map columns from hardware test files (battery cyclers, test stands, telemetry) to a canonical schema. "
    "Canonical fields: " + ", ".join(f"{k} ({v})" for k, v in CANONICAL.items()) + ". "
    "Give the raw unit as written or implied (e.g. 'mA', 's', 'h', 'V'). Only map a column when the header, unit and "
    "value ranges all support it; leave fields out rather than guess. For current, say whether positive means charge. "
    "If the file uses an unsigned current with a state column (e.g. Maccor 'State' C/D/R), say from_state_column and list "
    "the discharge values. Write short plain-English questions for anything the customer must confirm."
)


def ai_sample(t: RawTable, n: int = 12) -> str:
    """The only part of a customer file the AI ever sees: headers, column stats and a few rows."""
    stats = column_stats(t.df)
    rows = t.df.iloc[np.linspace(0, len(t.df) - 1, min(n, len(t.df))).astype(int)]
    return json.dumps({"file": t.source, "format": t.fmt, "instrument_guess": t.instrument, "n_rows": int(len(t.df)),
                       "columns": stats, "sample_rows": json.loads(rows.to_json(orient="records", date_format="iso"))}, default=str)[:60000]


def propose(t: RawTable, llm=None) -> Mapping:
    """Rules first; if an LLM client is given, ask it too and merge."""
    m = propose_rules(t)
    if llm is None:
        return m
    try:
        ai = llm.ask_json(task="column_mapping", system=MAPPING_SYSTEM, user=ai_sample(t), schema=MAPPING_SCHEMA)
    except Exception as e:  # AI is optional; rules stand
        m.notes.append(f"AI mapping unavailable ({type(e).__name__}); rules-only proposal.")
        return m
    if not ai:  # mock mode, budget stop or refusal: rules stand
        return m
    m.source = "rules+ai"
    for item in ai.get("fields", []):
        f, col = item["field"], item["column"]
        if col not in t.headers:
            continue
        unit = (item.get("unit") or "").lower() or None
        sf = unit_factor(unit, f) if UNIT_OF_FIELD.get(f) else (1.0, 0.0)
        if f in m.fields:
            if m.fields[f].column == col:
                m.fields[f].confidence = max(m.fields[f].confidence, 0.95)
                m.fields[f].reason += "; AI agrees"
            else:
                m.fields[f].reason += f"; AI suggests '{col}' instead ({item['reason']})"
                m.fields[f].confidence = min(m.fields[f].confidence, 0.5)
        elif sf:
            m.fields[f] = FieldMap(column=col, unit=unit, scale=sf[0], offset=sf[1], confidence=0.6, reason=f"AI: {item['reason']}")
    if ai.get("sign") == "from_state_column" and ai.get("state_column") in t.headers and not t.hint.get("sign"):
        m.sign = {"from_column": ai["state_column"], "discharge_values": ai.get("discharge_values") or ["D"], "unsigned": True}
    m.notes += [f"Question: {q}" for q in ai.get("questions", [])]
    if ai.get("kind") == "battery_cycling" and all(k in m.fields for k in ("voltage_V", "current_A")):
        m.kind = "battery_cycling"
    m.uncertain = sorted({f for f, fm in m.fields.items() if fm.confidence < 0.7} | ({f for f in BATTERY_CORE if f not in m.fields} if m.kind == "battery_cycling" else set()))
    return m


# ---------------------------------------------------------------- apply
def _to_seconds(col: pd.Series, fm: FieldMap) -> np.ndarray:
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().mean() > 0.9:
        return num.to_numpy(float) * fm.scale + fm.offset
    # hh:mm:ss or d-hh:mm:ss strings (Neware, some Arbin exports)
    td = pd.to_timedelta(col.astype(str).str.replace(r"^(\d+)-", r"\1 days ", regex=True), errors="coerce")
    if td.notna().mean() > 0.9:
        return td.dt.total_seconds().to_numpy(float)
    dt = pd.to_datetime(col, errors="coerce")
    return (dt - dt.dropna().iloc[0]).dt.total_seconds().to_numpy(float)


def apply(t: RawTable, m: Mapping) -> pd.DataFrame:
    """Canonical DataFrame: canonical columns in canonical units plus extra channels, current positive = charge."""
    out = {}
    for f, fm in m.fields.items():
        if fm.column not in t.df:
            raise KeyError(f"Mapped column '{fm.column}' is missing from {t.source}. The file layout may have changed.")
        col = t.df[fm.column]
        if f == "time_s":
            out[f] = _to_seconds(col, fm)
        elif f == "datetime":
            out[f] = pd.to_datetime(col, errors="coerce")
        elif f == "step_type":
            out[f] = col.astype(str).str.strip()
        else:
            out[f] = pd.to_numeric(col, errors="coerce").to_numpy(float) * fm.scale + fm.offset
    df = pd.DataFrame(out)
    if "current_A" in df:
        s = m.sign
        if s == "positive_is_discharge":
            df["current_A"] = -df["current_A"]
        elif isinstance(s, dict) and s.get("from_column") in t.df:
            st = t.df[s["from_column"]].astype(str).str.strip().str.upper()
            dis = st.isin([v.upper() for v in s.get("discharge_values", ["D"])])
            df["current_A"] = np.where(dis, -np.abs(df["current_A"]), np.abs(df["current_A"]) if s.get("unsigned") else df["current_A"])
            if "step_type" not in df:
                df["step_type"] = st.values
    if "time_s" not in df and "datetime" in df:
        df["time_s"] = (df["datetime"] - df["datetime"].dropna().iloc[0]).dt.total_seconds()
    for c in m.channels:
        if c in t.df and c not in df:
            df[c] = pd.to_numeric(t.df[c], errors="coerce").to_numpy(float)
    return df


class MappingStore:
    """Per-customer confirmed mappings, keyed by fingerprint. Storage is injected (dict-like with get/put)."""

    def __init__(self, load, save):
        self._load, self._save = load, save

    def lookup(self, customer_id: str, fp: str) -> Mapping | None:
        d = self._load(customer_id) or {}
        return Mapping.from_json(d[fp]) if fp in d else None

    def confirm(self, customer_id: str, m: Mapping, edits: dict | None = None) -> Mapping:
        for f, change in (edits or {}).items():
            if change is None:
                m.fields.pop(f, None)
            else:
                m.fields[f] = FieldMap(**{**{"confidence": 1.0, "reason": "set by customer"}, **change})
        for fm in m.fields.values():
            fm.confidence = max(fm.confidence, 0.99)
        m.status, m.source, m.uncertain = "confirmed", "customer", []
        d = self._load(customer_id) or {}
        d[m.fingerprint] = m.to_json()
        self._save(customer_id, d)
        return m
