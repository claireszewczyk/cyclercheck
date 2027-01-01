"""Synthetic cell cycling for unit tests ONLY. Accuracy claims never use this; they come from real public data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ocv(soc):
    soc = np.clip(soc, 0, 1)
    return 3.0 + 1.2 * soc - 0.25 * np.exp(-12 * soc) + 0.08 * np.tanh(8 * (soc - 0.5)) + 0.1 * soc ** 8


def cycle_cell(n_cycles=60, cap_ah=2.5, knee_at=45, seed=0, dt=20.0, r0=0.03):
    rng = np.random.default_rng(seed)
    rows = []
    t = 0.0
    for c in range(1, n_cycles + 1):
        cap = cap_ah * (1 - 0.0008 * c - (0.004 * (c - knee_at) ** 1.5 / 10 if c > knee_at else 0))
        r = r0 * (1 + 0.004 * c)
        soc = 0.0
        # CC charge at C/2 to 4.2 V, then CV until I < C/20
        i = cap_ah / 2
        step = 1
        while True:
            v = ocv(soc) + i * r
            if v >= 4.2:
                break
            rows.append((t, v, i, c, step, "CC_Chg", 25 + 2 * i / cap_ah))
            soc += i * dt / 3600 / cap
            t += dt
        step = 2
        while i > cap_ah / 20:
            i = max((4.2 - ocv(soc)) / r, 0)
            rows.append((t, 4.2, i, c, step, "CV_Chg", 25.5))
            soc += i * dt / 3600 / cap
            t += dt
        for _ in range(30):
            rows.append((t, ocv(soc), 0.0, c, 3, "Rest", 25.0)); t += dt
        i = -cap_ah  # 1C discharge
        step = 4
        while True:
            v = ocv(soc) + i * r
            if v <= 2.75 or soc <= 0:
                break
            rows.append((t, v, i, c, step, "CC_DChg", 25 + 4 * (1 - soc)))
            soc += i * dt / 3600 / cap
            t += dt
        for _ in range(30):
            rows.append((t, ocv(soc), 0.0, c, 5, "Rest", 25.0)); t += dt
    df = pd.DataFrame(rows, columns=["time_s", "voltage_V", "current_A", "cycle", "step", "step_type", "temperature_C"])
    df["voltage_V"] += rng.normal(0, 0.0007, len(df))
    df["current_A"] += rng.normal(0, 0.0005, len(df)) * (df["current_A"] != 0)
    df["temperature_C"] += rng.normal(0, 0.05, len(df))
    return df


# ---- writers that mimic vendor export layouts (column names taken from the vendors' documented exports)
def as_arbin_csv(df, path):
    q = _cum_caps(df)
    out = pd.DataFrame({"Data_Point": np.arange(1, len(df) + 1), "Test_Time(s)": df.time_s, "Date_Time": pd.Timestamp("2026-01-05") + pd.to_timedelta(df.time_s, unit="s"),
                        "Step_Time(s)": df.groupby((df.step.diff() != 0).cumsum()).time_s.transform(lambda x: x - x.iloc[0]),
                        "Step_Index": df.step, "Cycle_Index": df.cycle, "Current(A)": df.current_A, "Voltage(V)": df.voltage_V,
                        "Charge_Capacity(Ah)": q[0], "Discharge_Capacity(Ah)": q[1], "Aux_Temperature(C)_1": df.temperature_C})
    out.to_csv(path, index=False)


def as_maccor_txt(df, path):
    q = _cum_caps(df)
    state = np.where(df.current_A > 1e-3, "C", np.where(df.current_A < -1e-3, "D", "R"))
    out = pd.DataFrame({"Rec#": np.arange(1, len(df) + 1), "Cyc#": df.cycle, "Step": df.step, "Test (Sec)": df.time_s, "Step (Sec)": 0.0,
                        "Amp-hr": q[0] + q[1], "Watt-hr": 0.0, "Amps": df.current_A.abs(), "Volts": df.voltage_V, "State": state, "ES": 0,
                        "DPt Time": "01/05/2026 00:00:00", "Temp 1": df.temperature_C})
    with open(path, "w") as f:
        f.write("Today''s Date\t01/05/2026\nDate of Test:\t01/05/2026\nFilename:\tC:\\Data\\cell01.001\nProcedure:\tcycle.000\n")
        out.to_csv(f, sep="\t", index=False)


def as_neware_xlsx(df, path):
    out = pd.DataFrame({"DataPoint": np.arange(1, len(df) + 1), "Cycle Index": df.cycle, "Step Index": df.step, "Step Type": df.step_type,
                        "Time": pd.to_timedelta(df.time_s, unit="s").astype(str).str.replace("0 days ", ""), "Total Time": df.time_s,
                        "Current(mA)": df.current_A * 1000, "Voltage(V)": df.voltage_V, "Capacity(mAh)": 0.0, "T1(℃)": df.temperature_C})
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"Info": ["Neware BTS export", "Channel 1-3"]}).to_excel(w, sheet_name="Info", index=False)
        out.to_excel(w, sheet_name="record", index=False)


def as_biologic_mpt(df, path):
    cols = ["mode", "ox/red", "time/s", "Ewe/V", "I/mA", "cycle number", "Temperature/°C"]
    data = pd.DataFrame({"mode": 1, "ox/red": (df.current_A > 0).astype(int), "time/s": df.time_s, "Ewe/V": df.voltage_V,
                         "I/mA": df.current_A * 1000, "cycle number": df.cycle - 1, "Temperature/°C": df.temperature_C})
    head = ["EC-Lab ASCII FILE", "Nb header lines : 6", "", "Galvanostatic Cycling with Potential Limitation", "Run on channel : 1", ""]
    with open(path, "w", encoding="latin-1") as f:
        f.write("\n".join(head[:5]) + "\n")
        f.write("\t".join(cols) + "\n")
        data.to_csv(f, sep="\t", index=False, header=False, float_format="%.6f")


def as_generic_csv(df, path, current_unit="mA", sign_flip=False):
    i = df.current_A * (1000 if current_unit == "mA" else 1) * (-1 if sign_flip else 1)
    pd.DataFrame({"elapsed_min": df.time_s / 60, "cell_v": df.voltage_V, f"I_{current_unit}": i, "cyc": df.cycle, "T_surface_degC": df.temperature_C}).to_csv(path, index=False)


def _cum_caps(df):
    dt = df.time_s.diff().fillna(0)
    qc = (df.current_A.clip(lower=0) * dt / 3600).groupby(df.cycle).cumsum()
    qd = (-df.current_A.clip(upper=0) * dt / 3600).groupby(df.cycle).cumsum()
    return qc.values, qd.values
