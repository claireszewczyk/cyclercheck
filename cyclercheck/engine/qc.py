"""Automated QC on every job before a report can be released.

Four families of checks:
  units        values sit in ranges that make sense for the mapped unit (catches mV read as V, mA as A, K as C)
  physics      nothing physically impossible (efficiency > 100%, capacity far above rating, energy not matching charge x voltage)
  consistency  the file agrees with itself and the findings agree with each other
  history      the job agrees with this customer's earlier jobs on the same program

Each check returns pass / warn / fail with a plain-English explanation written for the reviewer, who has to
approve or hold in a minute or two. Any fail, and any finding that needs review, sends the job to the queue.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Check:
    family: str
    name: str
    status: str          # pass | warn | fail
    explanation: str
    look_at: str = ""
    unit: str = ""

    def to_dict(self):
        return asdict(self)


def _p(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else float("nan")


# ------------------------------------------------------------------ battery
def battery_checks(df: pd.DataFrame, ct: pd.DataFrame, profile: dict, mapping_conf: float | None = None) -> list[Check]:
    C = []
    v = df["voltage_V"].to_numpy(float)
    i = df["current_A"].to_numpy(float)
    series = int(profile.get("cells_in_series", 1) or 1)
    vlo, vhi = _p(v, 0.5), _p(v, 99.5)
    vmax_cell = vhi / series
    if vmax_cell > 5.0 or vlo < -0.5:
        C.append(Check("units", "voltage_range", "fail",
                       f"Voltage runs from {vlo:.3g} to {vhi:.3g} V. A single lithium-type cell sits between about 1.5 and 4.6 V. "
                       "Either the column is in millivolts, the cells-in-series setting is wrong, or this is a different quantity.",
                       "Check the voltage column's unit on the mapping page, and the cells-in-series setting."))
    elif vmax_cell < 1.0:
        C.append(Check("units", "voltage_range", "warn",
                       f"Voltage peaks at {vhi:.3g} V, low for a lithium-type cell. Possible units problem (kV?) or a non-lithium chemistry.",
                       "Confirm chemistry and voltage unit."))
    else:
        C.append(Check("units", "voltage_range", "pass", f"Voltage {vlo:.2f} to {vhi:.2f} V is in a normal cell range."))
    nom = profile.get("nominal_ah")
    imax = _p(np.abs(i), 99.5)
    if nom:
        crate = imax / nom
        st = "fail" if crate > 30 or crate < 0.005 else "warn" if crate > 10 else "pass"
        C.append(Check("units", "current_vs_rating", st,
                       f"Peak current is {imax:.3g} A, which is {crate:.2g}C for a {nom} Ah cell." +
                       (" That's outside anything a normal cycling test does, so the current unit (A vs mA) or the rated capacity is probably wrong." if st == "fail" else
                        " That's a high rate, worth a glance." if st == "warn" else ""),
                       "Check the current unit and the rated capacity in the job settings." if st != "pass" else ""))
    if "temperature_C" in df and df["temperature_C"].notna().mean() > 0.5:
        T = df["temperature_C"].to_numpy(float)
        tlo, thi = _p(T, 0.5), _p(T, 99.5)
        st = "fail" if thi > 200 or tlo < -80 else "pass"
        C.append(Check("units", "temperature_range", st,
                       f"Temperature {tlo:.1f} to {thi:.1f} °C." + (" Values like these usually mean kelvin or Fahrenheit was read as Celsius." if st == "fail" else ""),
                       "Check the temperature unit." if st == "fail" else ""))
    # physics
    if len(ct) >= 3:
        ce = ct["ce_pct"].replace([np.inf, -np.inf], np.nan).dropna()
        if len(ce):
            med = float(ce.median())
            st = "fail" if med > 102 or med < 50 else "warn" if med > 100.5 else "pass"
            C.append(Check("physics", "coulombic_efficiency", st,
                           f"Median coulombic efficiency is {med:.2f}%." +
                           (" Above 100% for a whole test can't come from the cell; it points to current sign or offset problems, or cycles split in the wrong place." if st != "pass" else ""),
                           "Look at the current sign convention and the cycle boundaries." if st != "pass" else ""))
        q0 = float(np.nanmedian(ct["q_dis_Ah"].iloc[:5]))
        if nom:
            r = q0 / nom
            st = "fail" if r > 1.5 or r < 0.2 else "warn" if r > 1.2 or r < 0.5 else "pass"
            C.append(Check("physics", "capacity_vs_rating", st,
                           f"Early discharge capacity is {q0:.3g} Ah, {r:.0%} of the {nom} Ah rating." +
                           (" That's too far from the rating to be the same cell at a normal rate. Check the rating in the job settings, the current unit, or whether this is a pack." if st != "pass" else ""),
                           "Confirm rated capacity and current unit." if st != "pass" else ""))
        if {"e_dis_Wh", "q_dis_Ah"} <= set(ct):
            vm = (ct["e_dis_Wh"] / ct["q_dis_Ah"].replace(0, np.nan)).dropna()
            if len(vm):
                vmed = float(vm.median())
                st = "fail" if not (vlo - 0.05 <= vmed <= vhi + 0.05) else "pass"
                C.append(Check("consistency", "energy_vs_charge", st,
                               f"Discharge energy divided by discharge charge gives an average voltage of {vmed:.3g} V" +
                               (", outside the file's own voltage range. Energy and charge can't both be right." if st == "fail" else ", inside the voltage range as it should be."),
                               "Check the energy and capacity columns' units." if st == "fail" else ""))
    # consistency
    t = df["time_s"].to_numpy(float)
    back = float(np.mean(np.diff(t) < 0)) if len(t) > 1 else 0.0
    C.append(Check("consistency", "time_order", "fail" if back > 0.01 else "pass",
                   f"{back:.1%} of time steps go backwards." + (" That's too many to be glitches; the time column may be time-of-step rather than test time." if back > 0.01 else ""),
                   "Map a cumulative test-time column if the file has one." if back > 0.01 else ""))
    if mapping_conf is not None:
        st = "pass" if mapping_conf >= 0.8 else "warn" if mapping_conf >= 0.6 else "fail"
        C.append(Check("consistency", "mapping_confidence", st,
                       f"The column mapping was {'confirmed' if mapping_conf >= 0.99 else 'proposed'} with confidence {mapping_conf:.2f}.",
                       "Open the mapping and confirm it." if st != "pass" else ""))
    return C


def finding_consistency(findings: list) -> list[Check]:
    C = []
    by = {}
    for f in findings:
        by.setdefault(f.type, []).append(f)
    eol = by.get("eol_reached", [])
    proj = by.get("eol_projection", [])
    if eol and proj:
        C.append(Check("consistency", "eol_vs_projection", "fail",
                       "The report both says end of life was reached and projects when it will be reached.", "Hold and check the end-of-life threshold."))
    knee = by.get("knee", [])
    if knee and eol:
        kc, ec = knee[0].where.get("cycle"), eol[0].where.get("cycle")
        if kc and ec and kc > ec:
            C.append(Check("consistency", "knee_after_eol", "warn", f"The knee (cycle {kc}) comes after end of life (cycle {ec}).", "Check both on the capacity plot."))
    eq = sum(1 for f in findings if f.category == "equipment")
    if eq >= 6:
        C.append(Check("consistency", "many_equipment_flags", "warn",
                       f"{eq} equipment findings on one job. When this many fire at once the cause is often a mapping or unit mistake rather than the rig.",
                       "Recheck the mapping before trusting the individual flags."))
    if not C:
        C.append(Check("consistency", "findings_agree", "pass", "Findings don't contradict each other."))
    return C


# ------------------------------------------------------------------ history
HISTORY_KEYS = ("q0_Ah", "fade_pct_per_100", "r0_mohm", "v_max", "duration_h_median")


def summary_for_history(ct: pd.DataFrame, trend: dict) -> dict:
    return {"q0_Ah": float(np.nanmedian(ct["q_dis_Ah"].iloc[:5])) if len(ct) else None,
            "fade_pct_per_100": trend.get("fade_pct_per_100"),
            "r0_mohm": trend.get("r_first_mohm"),
            "v_max": float(np.nanmedian(ct["v_max"])) if len(ct) else None,
            "duration_h_median": float(np.nanmedian(ct["duration_h"])) if len(ct) else None}


def history_checks(current: dict, history: list[dict]) -> list[Check]:
    """Compare this job's summary numbers with the customer's earlier jobs on the same program."""
    names = {"q0_Ah": "starting capacity", "fade_pct_per_100": "fade rate", "r0_mohm": "starting resistance",
             "v_max": "maximum voltage", "duration_h_median": "cycle length"}
    if len(history) < 3:
        return [Check("history", "history", "pass", f"Only {len(history)} earlier job(s) on this program, too few to compare against yet.")]
    C = []
    for k in HISTORY_KEYS:
        xs = np.array([h.get(k) for h in history if h.get(k) is not None], float)
        x = current.get(k)
        if x is None or len(xs) < 3:
            continue
        med = np.median(xs); mad = 1.4826 * np.median(np.abs(xs - med))
        spread = max(mad, 0.02 * abs(med), 1e-9)
        z = (x - med) / spread
        if abs(z) > 4:
            C.append(Check("history", f"history_{k}", "warn",
                           f"This job's {names[k]} is {x:.4g}, against {med:.4g} typical for this program ({z:+.0f} spreads). "
                           "It may be a different cell type, a changed protocol, or a mapping slip.",
                           "Confirm the job is on the right program and the mapping matches earlier jobs."))
    if not C:
        C.append(Check("history", "history", "pass", f"Summary numbers sit within the range of {len(history)} earlier jobs on this program."))
    return C


# ------------------------------------------------------------------ telemetry / runs
def channel_checks(df: pd.DataFrame, channels: list[str], baseline_rows: int) -> list[Check]:
    C = []
    for c in channels[:200]:
        x = df[c].to_numpy(float)
        miss = float(np.mean(~np.isfinite(x)))
        if miss > 0.5:
            C.append(Check("consistency", f"missing_{c}", "warn", f"Channel {c} is {miss:.0%} empty.", "Check it was mapped to the right column."))
    if baseline_rows < 200:
        C.append(Check("consistency", "baseline_length", "fail", f"The baseline period has only {baseline_rows} rows, too short to learn normal behaviour from.",
                       "Pick a longer known-good period."))
    if not C:
        C.append(Check("consistency", "channels", "pass", "Channels are populated and the baseline is long enough."))
    return C


def needs_review(checks: list[Check], findings: list) -> tuple[bool, list[str]]:
    reasons = [f"QC {c.name}: {c.status}" for c in checks if c.status == "fail"]
    reasons += [f"{f.type}: " + "; ".join(f.review_reasons) for f in findings if f.needs_review]
    return bool(reasons), reasons
