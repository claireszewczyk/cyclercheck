"""Generate SYNTHETIC battery cycler fixtures for cyclercheck v0.1 tests.
Uses the testdesk engine's own synthetic cell generator (engine/synth.py). No real lab data.
Each fault fixture isolates one change from the clean Arbin-layout file."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from cyclercheck.engine import synth  # noqa: E402

OUT = os.path.join(ROOT, "fixtures", "synthetic")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    df = synth.cycle_cell(n_cycles=30, seed=1)
    files = {}

    def save(name, frame, writer=synth.as_arbin_csv):
        p = os.path.join(OUT, name)
        writer(frame, p)
        files[name] = p

    save("clean_arbin.csv", df)
    save("clean_maccor.txt", df, synth.as_maccor_txt)
    save("clean_biologic.mpt", df, synth.as_biologic_mpt)
    save("clean_generic_A.csv", df, lambda d, p: synth.as_generic_csv(d, p, "A"))
    save("clean_generic_mA.csv", df, lambda d, p: synth.as_generic_csv(d, p, "mA"))
    # clean TSV in Arbin layout
    import pandas as pd
    arb = pd.read_csv(files["clean_arbin.csv"])
    arb.to_csv(os.path.join(OUT, "clean_arbin.tsv"), sep="\t", index=False)
    files["clean_arbin.tsv"] = os.path.join(OUT, "clean_arbin.tsv")

    # reversed timestamp inside cycle 10
    r = df.copy()
    idx = r.index[r.cycle == 10]
    k = idx[len(idx) // 2]
    r.loc[k, "time_s"] = r.loc[k - 5, "time_s"] - 1
    save("fault_reversed_time.csv", r)

    # negative time at the start
    r = df.copy()
    r.loc[r.index[:3], "time_s"] = [-40.0, -20.0, -5.0]
    save("fault_negative_time.csv", r)

    # skipped cycle: drop cycle 15 rows, renumber later cycles +1 so numbering jumps 14 -> 16
    r = df[df.cycle != 15].copy()  # rows of cycle 15 removed; numbering keeps the gap 14 -> 16
    save("fault_skipped_cycle.csv", r)

    # coulombic efficiency above 100%: discharge current 8% too large
    r = df.copy()
    r.loc[r.current_A < -0.01, "current_A"] *= 1.08
    save("fault_ce_over_100.csv", r)

    # drifting rest current from cycle 12
    r = df.copy()
    rest = r.current_A.abs() < 0.01
    r.loc[rest & (r.cycle >= 12), "current_A"] = 0.02
    save("fault_rest_current_drift.csv", r)

    # abrupt one-cycle capacity jump down at cycle 18, ending at the usual cutoff
    def shorten(frame, cycles, frac):
        frame = frame.copy()
        drop = []
        for c in cycles:
            d = frame.index[(frame.cycle == c) & (frame.step == 4)]
            cut = d[int(len(d) * frac)]
            drop += list(d[d > cut])
            frame.loc[cut, "voltage_V"] = 2.75
        frame = frame.drop(drop)
        # close the time gaps left by removed rows so the only change is capacity
        t = frame.time_s.to_numpy(float)
        dt = np.diff(t, prepend=t[0])
        pos = dt[dt > 0]
        med = np.median(pos)
        dt = np.where(dt > 5 * med, med, dt)
        dt[0] = 0
        frame["time_s"] = t[0] + np.cumsum(dt)
        return frame

    save("fault_capacity_jump.csv", shorten(df, [18], 0.55))
    save("fault_capacity_drop.csv", shorten(df, range(18, 31), 0.6))

    # isolated voltage spike
    r = df.copy()
    r.loc[r.index[5000], "voltage_V"] = 4.6
    save("fault_voltage_spike.csv", r)

    # voltage out of range: millivolts logged as volts
    r = df.copy()
    r["voltage_V"] = r["voltage_V"] * 1000
    save("fault_voltage_millivolts.csv", r)

    # missing current column
    arb.drop(columns=["Current(A)"]).to_csv(os.path.join(OUT, "fault_missing_current.csv"), index=False)
    files["fault_missing_current.csv"] = os.path.join(OUT, "fault_missing_current.csv")

    # malformed: binary junk
    p = os.path.join(OUT, "fault_malformed.bin")
    with open(p, "wb") as f:
        f.write(bytes(range(256)) * 8)
    files["fault_malformed.bin"] = p
    # malformed: truncated garbage text
    p = os.path.join(OUT, "fault_malformed.csv")
    with open(p, "w") as f:
        f.write("\x00\x01 not,a,cycler\n\"unclosed,1\n")
    files["fault_malformed.csv"] = p
    # empty
    p = os.path.join(OUT, "fault_empty.csv")
    open(p, "w").close()
    files["fault_empty.csv"] = p

    manifest = {n: sha(p) for n, p in sorted(files.items())}
    with open(os.path.join(OUT, "MANIFEST.sha256.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
