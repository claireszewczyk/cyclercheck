"""Column headers and units.

Every instrument names the same quantity differently ("Voltage(V)", "Ewe/V", "Volts", "U [mV]").
This module splits a header into a name and a unit, converts units to the canonical set, and scores
how likely a column is each canonical field. The scores feed the mapping proposal in mapping.py.
"""
from __future__ import annotations

import re
import unicodedata

# Canonical fields and their canonical unit.
CANONICAL = {
    "time_s": "s",            # elapsed test time
    "datetime": "datetime",   # wall clock, optional
    "voltage_V": "V",
    "current_A": "A",         # sign convention: positive = charge (normalised in mapping.apply)
    "temperature_C": "C",
    "cycle": "index",
    "step": "index",
    "step_type": "label",     # e.g. CC_Chg, Rest, D (Maccor state)
    "charge_capacity_Ah": "Ah",
    "discharge_capacity_Ah": "Ah",
    "capacity_Ah": "Ah",      # single signed or unsigned counter
    "charge_energy_Wh": "Wh",
    "discharge_energy_Wh": "Wh",
    "power_W": "W",
    "resistance_ohm": "ohm",
    "record": "index",
}

# Unit conversion factors to the canonical unit (multiply).
UNIT_FACTORS = {
    "s": ("s", 1.0), "sec": ("s", 1.0), "secs": ("s", 1.0), "second": ("s", 1.0), "seconds": ("s", 1.0),
    "ms": ("s", 1e-3), "min": ("s", 60.0), "mins": ("s", 60.0), "minute": ("s", 60.0), "minutes": ("s", 60.0),
    "h": ("s", 3600.0), "hr": ("s", 3600.0), "hrs": ("s", 3600.0), "hour": ("s", 3600.0), "hours": ("s", 3600.0),
    "v": ("V", 1.0), "volt": ("V", 1.0), "volts": ("V", 1.0), "mv": ("V", 1e-3), "kv": ("V", 1e3),
    "a": ("A", 1.0), "amp": ("A", 1.0), "amps": ("A", 1.0), "ampere": ("A", 1.0), "ma": ("A", 1e-3), "ua": ("A", 1e-6), "µa": ("A", 1e-6), "μa": ("A", 1e-6), "ka": ("A", 1e3),
    "ah": ("Ah", 1.0), "a.h": ("Ah", 1.0), "amp-hr": ("Ah", 1.0), "a·h": ("Ah", 1.0), "mah": ("Ah", 1e-3), "ma.h": ("Ah", 1e-3), "ma·h": ("Ah", 1e-3), "uah": ("Ah", 1e-6),
    "as": ("Ah", 1 / 3600.0), "c": ("C", 1.0), "°c": ("C", 1.0), "degc": ("C", 1.0), "deg c": ("C", 1.0), "℃": ("C", 1.0), "celsius": ("C", 1.0), "¡æ": ("C", 1.0), "â°c": ("C", 1.0), "ºc": ("C", 1.0), "�c": ("C", 1.0),
    "wh": ("Wh", 1.0), "watt-hr": ("Wh", 1.0), "mwh": ("Wh", 1e-3), "kwh": ("Wh", 1e3), "w.h": ("Wh", 1.0),
    "w": ("W", 1.0), "watt": ("W", 1.0), "watts": ("W", 1.0), "mw": ("W", 1e-3), "kw": ("W", 1e3),
    "ohm": ("ohm", 1.0), "ohms": ("ohm", 1.0), "ω": ("ohm", 1.0), "mohm": ("ohm", 1e-3), "mω": ("ohm", 1e-3), "milliohm": ("ohm", 1e-3),
}
# Kelvin and Fahrenheit need an offset, not a factor.
TEMP_OFFSETS = {"k": ("C", 1.0, -273.15), "kelvin": ("C", 1.0, -273.15), "°f": ("C", 5 / 9, -32 * 5 / 9), "f": ("C", 5 / 9, -32 * 5 / 9), "degf": ("C", 5 / 9, -32 * 5 / 9)}

# Name synonyms per canonical field (normalised: lowercase, no units, separators collapsed to one space).
SYNONYMS = {
    "time_s": ["test time", "testtime", "total time", "time", "elapsed time", "time s", "test sec", "test", "t", "run time", "relative time", "time elapsed", "totaltime", "test_time", "elapsed"],
    "datetime": ["date time", "datetime", "date", "realtime", "real time", "timestamp", "absolute time", "system time", "dpt time", "date_time", "abs time"],
    "voltage_V": ["voltage", "volts", "ecell", "ewe", "cell voltage", "u", "v", "battery voltage", "terminal voltage", "vcell", "v batt", "vbatt", "potential", "ewe v", "voltage v", "e"],
    "current_A": ["current", "amps", "i", "cell current", "battery current", "ibatt", "i batt", "current a", "load current", "<i>", "control i"],
    "temperature_C": ["temperature", "temp", "aux temperature", "t1", "cell temperature", "surface temperature", "t batt", "tbatt", "thermocouple", "tc1", "temperature 1", "aux temperature 1"],
    "cycle": ["cycle", "cycle index", "cycle number", "cyc", "cycle id", "cycle no", "cyc#", "cycle_index", "cycleid", "loop"],
    "step": ["step", "step index", "step number", "step id", "step no", "ns", "step_index", "stepid"],
    "step_type": ["state", "step type", "mode", "step name", "status", "md", "steptype", "step_type", "ox red"],
    "charge_capacity_Ah": ["charge capacity", "chg capacity", "q charge", "chg cap", "charge_capacity", "capacity charge", "chg. cap."],
    "discharge_capacity_Ah": ["discharge capacity", "dchg capacity", "q discharge", "dis cap", "discharge_capacity", "capacity discharge", "dchg. cap."],
    "capacity_Ah": ["capacity", "amp hr", "amp-hr", "ah", "q", "q qo", "dq", "cap", "spec cap"],
    "charge_energy_Wh": ["charge energy", "chg energy", "charge_energy"],
    "discharge_energy_Wh": ["discharge energy", "dchg energy", "discharge_energy"],
    "power_W": ["power", "p", "watts"],
    "resistance_ohm": ["internal resistance", "resistance", "dcir", "ir", "r"],
    "record": ["record", "rec", "data point", "record id", "data_point", "datapoint", "index", "point", "row", "rec#"],
}

UNIT_OF_FIELD = {"time_s": "s", "voltage_V": "V", "current_A": "A", "temperature_C": "C", "charge_capacity_Ah": "Ah",
                 "discharge_capacity_Ah": "Ah", "capacity_Ah": "Ah", "charge_energy_Wh": "Wh", "discharge_energy_Wh": "Wh",
                 "power_W": "W", "resistance_ohm": "ohm"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    s = s.replace("_", " ").replace("-", " ").replace(".", " ").replace("#", "# ")
    return re.sub(r"\s+", " ", s).strip()


_UNIT_PATTERNS = [
    re.compile(r"^(?P<name>.*?)\s*\((?P<unit>[^()]*)\)\s*(?P<tail>[_ ]?\d*)$"),   # Voltage(V), Aux_Temperature(C)_1
    re.compile(r"^(?P<name>.*?)\s*\[(?P<unit>[^\[\]]*)\]\s*(?P<tail>\d*)$"),     # Voltage [V]
    re.compile(r"^(?P<name>.*?)\s*/\s*(?P<unit>[^/]+)$"),                          # Ewe/V, I/mA, time/s
    re.compile(r"^(?P<name>.*?)[_ ](?P<unit>mv|ma|mah|mwh|ms|degc|ohm|mohm|v|a|ah|wh|s|c|k|w|h|min)$", re.I),  # voltage_mv
]


def split_header(header: str) -> tuple[str, str | None]:
    """'Voltage(V)' -> ('voltage', 'v'); 'Ewe/V' -> ('ewe', 'v'); 'Volts' -> ('volts', None)."""
    h = unicodedata.normalize("NFKC", str(header)).strip()
    for p in _UNIT_PATTERNS:
        m = p.match(h)
        if m and m.group("unit").strip():
            unit = m.group("unit").strip().lower().replace(" ", "")
            if unit in UNIT_FACTORS or unit in TEMP_OFFSETS or unit in ("°c", "℃"):
                tail = (m.groupdict().get("tail") or "").strip("_ ")
                name = _norm(m.group("name")) + (f" {tail}" if tail else "")
                return name, unit
    return _norm(h), None


def unit_factor(unit: str | None, field: str) -> tuple[float, float] | None:
    """(scale, offset) to convert a column in `unit` to the canonical unit of `field`. None if incompatible."""
    target = UNIT_OF_FIELD.get(field)
    if target is None or unit is None:
        return (1.0, 0.0) if unit is None else None
    u = unit.lower()
    if u in TEMP_OFFSETS and target == "C":
        _, k, off = TEMP_OFFSETS[u]
        return (k, off)
    if u in UNIT_FACTORS and UNIT_FACTORS[u][0] == target:
        return (UNIT_FACTORS[u][1], 0.0)
    return None


def unit_family(unit: str | None) -> str | None:
    if unit is None:
        return None
    u = unit.lower()
    if u in TEMP_OFFSETS:
        return "C"
    return UNIT_FACTORS.get(u, (None,))[0]


def name_score(name: str, field: str) -> float:
    """0..1 similarity between a normalised column name and a canonical field's synonyms."""
    best = 0.0
    toks = set(name.replace("#", " ").split())
    for syn in SYNONYMS.get(field, []):
        s = _norm(syn)
        if name == s:
            return 1.0
        st = set(s.split())
        if st and st <= toks:
            best = max(best, 0.6 + 0.3 * len(st) / max(len(toks), 1))
        elif len(s) > 3 and s in name:
            best = max(best, 0.5)
    return best
