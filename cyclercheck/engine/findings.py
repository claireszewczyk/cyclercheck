"""A finding is one thing the report tells an engineer, with its evidence and how far to trust it.

Confidence never comes from the detector's own score alone. It comes from calibration.json, written by
the validation harness: for each finding type, how often that detector was right on public data with
known answers. Types without validation data are marked "not yet validated" and always go to review.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field

CATEGORIES = {
    "result": "Results",
    "wear_out": "Wear-out and end of life",
    "bad_test": "Bad or invalid tests",
    "equipment": "Equipment and data-logging problems",
    "attention": "Items flagged for your engineers",
}

# Every finding type the engine can emit, its category, and a one-line description.
TYPES = {
    "eol_reached": ("wear_out", "Capacity crossed the threshold you set"),
    "eol_projection": ("wear_out", "Trend extended to the capacity threshold (arithmetic, not a life prediction)"),
    "knee": ("wear_out", "Fade accelerated (knee)"),
    "fade_rate": ("result", "Capacity fade rate"),
    "resistance_growth": ("result", "Resistance growth"),
    "truncated_test": ("bad_test", "Test ended early"),
    "capacity_outlier": ("bad_test", "Capacity out of line with neighbouring tests"),
    "incomplete_charge": ("bad_test", "Charge before this test looks incomplete"),
    "ce_impossible": ("equipment", "Coulombic efficiency above 100%"),
    "current_offset": ("equipment", "Current reads non-zero at rest"),
    "logging_gap": ("equipment", "Gaps in the data log"),
    "time_backwards": ("equipment", "Clock jumps backwards or repeats"),
    "temp_sensor_stuck": ("equipment", "Temperature sensor stuck"),
    "temp_spike": ("equipment", "Temperature spikes"),
    "temp_condition_shift": ("attention", "Test temperature changed"),
    "voltage_noise": ("equipment", "Voltage noise increased"),
    "resistance_step": ("equipment", "Sudden resistance step (contact or fixture)"),
    "overvoltage": ("attention", "Voltage above the file's usual maximum"),
    "overtemp": ("attention", "Temperature above the usual test range"),
    "capacity_recovery": ("attention", "Capacity recovered after a pause"),
    "counter_mismatch": ("equipment", "Instrument capacity counter disagrees with current"),
    "telemetry_anomaly": ("attention", "Channel behaved unlike its own history"),
    "run_anomaly": ("attention", "Run differs from reference runs"),
    "channel_stuck": ("equipment", "Channel stuck at one value"),
    "channel_dropout": ("equipment", "Channel missing data"),
    "channel_range": ("attention", "Channel outside its normal range"),
}

_CAL_PATH = os.path.join(os.path.dirname(__file__), "calibration.json")
_CAL: dict | None = None


def calibration() -> dict:
    global _CAL
    if _CAL is None:
        try:
            with open(_CAL_PATH) as f:
                _CAL = json.load(f)
        except FileNotFoundError:
            _CAL = {}
    return _CAL


def reload_calibration():
    global _CAL
    _CAL = None


def wilson_low(k: int, n: int, z: float = 1.645) -> float:
    """One-sided 95% lower bound on a proportion (Wilson score)."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d)


@dataclass
class Finding:
    type: str
    title: str
    detail: str                       # plain English, what we saw and why it matters
    evidence: dict = field(default_factory=dict)   # numbers behind it
    where: dict = field(default_factory=dict)      # cycles, time range, channel, file
    strength: float = 0.5             # detector's own 0..1 score, used to pick a calibration bucket
    suggestion: str = ""              # what the customer's engineer could check
    severity: str = "info"            # info | warn | high
    confidence: dict = field(default_factory=dict)
    needs_review: bool = False
    review_reasons: list = field(default_factory=list)

    @property
    def category(self) -> str:
        return TYPES.get(self.type, ("attention", ""))[0]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["category"] = self.category
        return d


def bucket(strength: float) -> str:
    return "strong" if strength >= 0.75 else "medium" if strength >= 0.45 else "weak"


def attach_confidence(f: Finding, threshold: float = 0.8) -> Finding:
    """Look the finding's type and strength up in the validation results."""
    cal = calibration().get(f.type)
    b = bucket(f.strength)
    if not cal:
        f.confidence = {"level": "not yet validated", "basis": "No public dataset with known answers covers this finding type yet."}
        f.needs_review = True
        f.review_reasons.append("Finding type not yet validated")
        return f
    stats = cal.get("buckets", {}).get(b) or cal.get("overall")
    k, n = stats.get("correct", 0), stats.get("total", 0)
    lo = wilson_low(k, n)
    level = "high" if lo >= 0.85 else "medium" if lo >= 0.6 else "low"
    f.confidence = {"level": level, "precision": round(k / n, 3) if n else None, "precision_lower_95": round(lo, 3), "n": n,
                    "bucket": b, "basis": cal.get("basis", "") + f" In validation, {k} of {n} findings like this were correct."}
    if lo < threshold:
        f.needs_review = True
        f.review_reasons.append(f"Measured precision lower bound {lo:.0%} is under the {threshold:.0%} threshold")
    return f
