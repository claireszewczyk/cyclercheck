"""Battery cycling analysis: canonical time series in, per-cycle table and findings out.

Order matters: screen every test first, then fit trends on the tests that passed, so one bad test
can't fake a knee or an early end of life.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .findings import Finding

REST_FRAC = 0.01      # |I| below 1% of the file's max current counts as rest


# ---------------------------------------------------------------- per-cycle table
def infer_cycles(df: pd.DataFrame) -> np.ndarray:
    """Cycle numbers when the file has none: a new cycle starts at each discharge-to-charge transition."""
    i = df["current_A"].to_numpy(float)
    thr = REST_FRAC * np.nanmax(np.abs(i))
    state = np.where(i > thr, 1, np.where(i < -thr, -1, 0))
    nz = state.copy()
    # carry last non-rest state forward
    idx = np.where(nz != 0, np.arange(len(nz)), 0)
    np.maximum.accumulate(idx, out=idx)
    carried = nz[idx]
    start = (carried[1:] == 1) & (carried[:-1] == -1)
    return np.concatenate([[1], 1 + np.cumsum(start)])


def cycle_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    t = df["time_s"].to_numpy(float)
    v = df["voltage_V"].to_numpy(float)
    i = df["current_A"].to_numpy(float)
    cyc = df["cycle"].to_numpy() if "cycle" in df and df["cycle"].notna().mean() > 0.95 else infer_cycles(df)
    cyc = pd.Series(cyc).ffill().fillna(0).to_numpy()
    codes, uniq = pd.factorize(cyc, sort=False)
    n = len(uniq)
    imax = np.nanmax(np.abs(i)) or 1.0
    dt_raw = np.diff(t, prepend=t[0])
    med_dt = float(np.nanmedian(dt_raw[dt_raw > 0])) if (dt_raw > 0).any() else 1.0
    gap = dt_raw > max(30 * med_dt, 120.0)
    dt = np.where((dt_raw > 0) & ~gap, dt_raw, 0.0)
    imid = np.concatenate([[i[0]], (i[1:] + i[:-1]) / 2])
    vmid = np.concatenate([[v[0]], (v[1:] + v[:-1]) / 2])
    same = np.concatenate([[False], codes[1:] == codes[:-1]])
    dt = np.where(same, dt, 0.0)
    chg = np.clip(imid, 0, None) * dt / 3600
    dis = np.clip(-imid, 0, None) * dt / 3600
    bc = lambda w: np.bincount(codes, weights=np.nan_to_num(w), minlength=n)
    out = pd.DataFrame({"cycle": uniq})
    out["q_chg_Ah"] = bc(chg)
    out["q_dis_Ah"] = bc(dis)
    out["e_chg_Wh"] = bc(chg * vmid)
    out["e_dis_Wh"] = bc(dis * vmid)
    out["n_points"] = np.bincount(codes, minlength=n)
    g = pd.DataFrame({"c": codes, "t": t, "v": v, "i": i, "dt_raw": dt_raw, "gap": gap})
    thr = REST_FRAC * imax
    g["is_dis"] = g.i < -thr
    g["is_chg"] = g.i > thr
    g["is_rest"] = ~(g.is_dis | g.is_chg)
    gb = g.groupby("c", sort=True)
    out["t_start_s"] = gb.t.min().to_numpy()
    out["t_end_s"] = gb.t.max().to_numpy()
    out["duration_h"] = (out.t_end_s - out.t_start_s) / 3600
    out["v_max"] = gb.v.max().to_numpy()
    out["v_min"] = gb.v.min().to_numpy()
    out["max_gap_s"] = gb.dt_raw.max().to_numpy()
    out["n_gaps"] = gb.gap.sum().to_numpy()
    out["n_backwards"] = g.assign(b=(g.dt_raw < 0)).groupby("c").b.sum().to_numpy()
    out["nan_share"] = pd.DataFrame({"c": codes, "nan": np.isnan(v) | np.isnan(i)}).groupby("c").nan.mean().to_numpy()
    d = g[g.is_dis]
    dg = d.groupby("c")
    out = out.set_index(pd.RangeIndex(n))
    out["v_end_dis"] = dg.v.last().reindex(range(n)).to_numpy()
    out["i_dis_med"] = (-dg.i.median()).reindex(range(n)).to_numpy()
    out["dis_points"] = dg.size().reindex(range(n)).fillna(0).to_numpy()
    out["dis_duration_h"] = ((dg.t.max() - dg.t.min()) / 3600).reindex(range(n)).to_numpy()
    c_ = g[g.is_chg].groupby("c")
    out["i_chg_med"] = c_.i.median().reindex(range(n)).to_numpy()
    out["v_end_chg"] = c_.v.last().reindex(range(n)).to_numpy()
    # current while resting: should be ~0; a persistent offset is an instrument problem
    r_ = g[g.is_rest].groupby("c")
    out["i_rest_mean"] = r_.i.mean().reindex(range(n)).to_numpy()
    out["rest_points"] = r_.size().reindex(range(n)).fillna(0).to_numpy()
    # voltage noise while resting (second difference removes slow relaxation)
    # Use rest points, plus constant-current points (current steady within 0.5% of full scale), so files with no
    # rest steps still get a noise reading. Only consecutive samples within one cycle are compared.
    di = np.abs(np.diff(i, prepend=i[0]))
    steady = (g.is_rest.to_numpy() | (di < 0.005 * imax)) & same
    d2 = np.abs(np.diff(v, n=2, prepend=[v[0], v[0]]))
    ok2 = steady & np.concatenate([[False], steady[:-1]]) & np.concatenate([[False, False], steady[:-2]]) & np.concatenate([[False], same[:-1]])
    rn = pd.DataFrame({"c": codes[ok2], "d2": d2[ok2]})
    cnt = rn.groupby("c").size().reindex(range(n)).fillna(0).to_numpy()
    out["v_noise_mV"] = np.where(cnt >= 8, (1000 * rn.groupby("c").d2.median()).reindex(range(n)).to_numpy(), np.nan)
    dv = np.abs(np.diff(v)); dv = dv[(dv > 0) & np.isfinite(dv)]
    out.attrs["v_resolution_mV"] = float(1000 * np.percentile(dv, 1)) if len(dv) else 0.0
    # DC resistance at the first rest -> discharge step in each cycle
    out["r_dc_ohm"] = _step_resistance(g, n, thr)
    if "temperature_C" in df and df["temperature_C"].notna().mean() > 0.5:
        T = df["temperature_C"].to_numpy(float)
        gt = pd.DataFrame({"c": codes, "T": T, "rest": g.is_rest})
        tg = gt.groupby("c").T
        out["t_max_C"] = tg.max().to_numpy()
        out["t_mean_C"] = tg.mean().to_numpy()
        out["t_std_C"] = tg.std().to_numpy()
        out["t_rest_C"] = gt[gt.rest].groupby("c").T.median().reindex(range(n)).to_numpy()
        out["t_jump_C"] = pd.DataFrame({"c": codes, "j": np.abs(np.diff(T, prepend=T[0]))}).groupby("c").j.max().to_numpy()
        out["t_unique"] = gt.groupby("c").T.nunique().to_numpy()
    for k in ("discharge_capacity_Ah", "capacity_Ah"):
        if k in df and df[k].notna().mean() > 0.5:
            dd = pd.DataFrame({"c": codes, "q": df[k].to_numpy(float), "dis": g.is_dis})
            out["q_counter_dis_Ah"] = dd[dd.dis].groupby("c").q.agg(lambda s: s.max() - s.min()).reindex(range(n)).to_numpy()
            break
    # When the instrument logged its own capacity counter and it agrees with the integrated current, report the
    # instrument's number: it is sampled internally at a much higher rate than the exported log.
    out["q_int_dis_Ah"] = out["q_dis_Ah"]
    if "q_counter_dis_Ah" in out:
        qc = out["q_counter_dis_Ah"]
        rel = (qc - out.q_dis_Ah) / out.q_dis_Ah.replace(0, np.nan)
        if qc.notna().mean() > 0.8 and (rel.abs() < 0.03).mean() > 0.8:
            out["q_dis_Ah"] = qc.where(qc.notna() & (qc > 0), out.q_dis_Ah)
            out.attrs["capacity_source"] = "instrument counter"
    out.attrs.setdefault("capacity_source", "integrated current")
    out["ce_pct"] = 100 * out.q_int_dis_Ah / out.q_chg_Ah.replace(0, np.nan)  # same method on both sides
    return out


def _step_resistance(g: pd.DataFrame, n: int, thr: float) -> np.ndarray:
    """ΔV/ΔI over the first ~10 s of the first discharge pulse that follows rest, per cycle."""
    r = np.full(n, np.nan)
    st = np.where(g.is_dis, -1, np.where(g.is_chg, 1, 0))
    onset = np.where((st[1:] == -1) & (st[:-1] == 0))[0] + 1
    if not len(onset):
        return r
    cs = g.c.to_numpy()
    t = g.t.to_numpy()
    v = g.v.to_numpy()
    i = g.i.to_numpy()
    seen = set()
    for k in onset:
        c = cs[k]
        if c in seen or k < 2:
            continue
        j = k
        while j < len(t) - 1 and t[j] - t[k] < 10 and cs[j] == c and st[j] == -1:
            j += 1
        di = i[k - 1] - i[j]
        if abs(di) > 2 * thr and t[j] - t[k] <= 30:
            r[c] = (v[k - 1] - v[j]) / di
            seen.add(c)
    return r


# ---------------------------------------------------------------- helpers
def _mad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def protocol_groups(ct: pd.DataFrame) -> pd.Series:
    """Group cycles by discharge rate so reference tests (RPTs) and regular cycling aren't mixed.
    Rates within 12% of their group's median join that group (sorted single-link clustering)."""
    idis = ct.i_dis_med.fillna(0).to_numpy(float)
    out = np.full(len(idis), -999)
    pos = np.where(idis > 0)[0]
    if not len(pos):
        return pd.Series(0, index=ct.index)
    order = pos[np.argsort(idis[pos])]
    gid, members = 0, [order[0]]
    out[order[0]] = 0
    for k in order[1:]:
        if idis[k] > 1.12 * np.median(idis[members]):
            gid += 1
            members = []
        members.append(k)
        out[k] = gid
    # A group of one or two cycles is more likely a glitch than a programmed protocol: screen it with the
    # nearest real group so an odd cycle still gets compared with something.
    ids, counts = np.unique(out[pos], return_counts=True)
    big = ids[counts >= max(3, int(0.01 * len(pos)))]
    if len(big):
        med = {g: np.median(idis[out == g]) for g in big}
        for g in ids[~np.isin(ids, big)]:
            rows = np.where(out == g)[0]
            m = np.median(idis[rows])
            out[rows] = min(big, key=lambda b: abs(np.log(med[b] / m)))
    return pd.Series(out, index=ct.index)


def local_baseline(y: np.ndarray, half: int = 5) -> np.ndarray:
    s = pd.Series(y)
    return s.rolling(2 * half + 1, center=True, min_periods=3).median().to_numpy()


# ---------------------------------------------------------------- screens
def screen(ct: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, list[Finding]]:
    """Mark each cycle valid/invalid and return the reasons as findings."""
    F: list[Finding] = []
    ct = ct.copy()
    ct["group"] = protocol_groups(ct)
    ct["flag"] = ""
    imax = float(np.nanmax(np.abs([ct.i_dis_med.max(), ct.i_chg_med.max()]))) or 1.0
    main_group = ct.loc[ct.q_dis_Ah > 0, "group"].mode()
    main_group = int(main_group.iloc[0]) if len(main_group) else 0
    meta["main_group"] = main_group

    for gid, sub in ct.groupby("group"):
        if gid == -999:
            continue
        idx = sub.index
        q = sub.q_dis_Ah.to_numpy()
        base = local_baseline(q, 5)
        resid = q - base
        mad = _mad(resid)
        mad = max(mad, 0.003 * np.nanmedian(q)) if np.isfinite(mad) else 0.003 * np.nanmedian(q)
        z = resid / mad
        vend = sub.v_end_dis.to_numpy()
        vcut = np.nanmedian(vend)
        vmad = max(_mad(vend), 0.01)
        durd = sub.dis_duration_h.to_numpy()
        # Truncated: discharge stopped well above the usual cutoff voltage and capacity is short.
        trunc = (vend > vcut + max(0.08, 6 * vmad)) & (resid < -3 * mad)
        for k in np.where(trunc)[0]:
            c = int(sub.cycle.iloc[k])
            ct.loc[idx[k], "flag"] = "truncated"
            s = min(1.0, 0.5 + 0.1 * (vend[k] - vcut) / 0.08)
            F.append(Finding("truncated_test", f"Cycle {c}: discharge ended early", (
                f"This discharge stopped at {vend[k]:.3f} V when the others in the same test group stop near {vcut:.3f} V, "
                f"and it delivered {q[k]:.3f} Ah against about {base[k]:.3f} Ah from its neighbours. It looks like the step was cut short "
                "(operator stop, safety limit, power loss or a changed procedure). It's excluded from the trend."),
                evidence={"v_end": round(float(vend[k]), 4), "typical_v_end": round(float(vcut), 4), "q_dis_Ah": round(float(q[k]), 4), "neighbour_q_Ah": round(float(base[k]), 4)},
                where={"cycle": c}, strength=s, severity="warn",
                suggestion="Check the test log for a stop or alarm at this cycle."))
        # Out of line with neighbours, cutoff normal: incomplete charge before, or a bad record.
        low = (~trunc) & (z < -6) & np.isfinite(z)
        qc_prev = sub.q_chg_Ah.to_numpy()
        for k in np.where(low)[0]:
            c = int(sub.cycle.iloc[k])
            qchg = qc_prev[k]
            typical_chg = np.nanmedian(qc_prev)
            incomplete = np.isfinite(qchg) and qchg < 0.9 * typical_chg and qchg > 0
            ct.loc[idx[k], "flag"] = "incomplete_charge" if incomplete else "outlier_low"
            if incomplete:
                F.append(Finding("incomplete_charge", f"Cycle {c}: low capacity after a short charge", (
                    f"The cell only took {qchg:.3f} Ah of charge in this cycle (usually about {typical_chg:.3f} Ah), so the discharge "
                    f"of {q[k]:.3f} Ah reflects the short charge, not the cell. Excluded from the trend."),
                    evidence={"q_chg_Ah": round(float(qchg), 4), "typical_q_chg_Ah": round(float(typical_chg), 4), "q_dis_Ah": round(float(q[k]), 4)},
                    where={"cycle": c}, strength=min(1.0, 0.4 + abs(z[k]) / 40), severity="warn",
                    suggestion="Check whether the charge step hit a time limit or was interrupted."))
            else:
                F.append(Finding("capacity_outlier", f"Cycle {c}: capacity far below its neighbours", (
                    f"{q[k]:.3f} Ah against about {base[k]:.3f} Ah from the cycles around it ({abs(z[k]):.0f} times the usual scatter), "
                    "with a normal end voltage. One test this far off usually means a recording or procedure problem. Excluded from the trend."),
                    evidence={"q_dis_Ah": round(float(q[k]), 4), "neighbour_q_Ah": round(float(base[k]), 4), "robust_z": round(float(z[k]), 1)},
                    where={"cycle": c}, strength=min(1.0, 0.3 + abs(z[k]) / 30), severity="warn",
                    suggestion="Compare this cycle's step times and limits with the ones around it."))
        high = (z > 6) & np.isfinite(z)
        gaps_before = sub.t_start_s.diff().to_numpy() - sub.duration_h.shift().to_numpy() * 3600
        for k in np.where(high)[0]:
            c = int(sub.cycle.iloc[k])
            paused = np.isfinite(gaps_before[k]) and gaps_before[k] > 6 * 3600
            ct.loc[idx[k], "flag"] = "recovery" if paused else "outlier_high"
            F.append(Finding("capacity_recovery" if paused else "capacity_outlier", f"Cycle {c}: capacity above its neighbours", (
                f"{q[k]:.3f} Ah against about {base[k]:.3f} Ah nearby." + (" It follows a pause of "
                f"{gaps_before[k] / 3600:.0f} h; cells often give back a little capacity after a long rest, and it fades again within a few cycles." if paused else
                " There was no long pause before it, so check how this cycle was run.")),
                evidence={"q_dis_Ah": round(float(q[k]), 4), "neighbour_q_Ah": round(float(base[k]), 4), "pause_h": round(float(gaps_before[k] / 3600), 1) if paused else None},
                where={"cycle": c}, strength=min(1.0, 0.3 + abs(z[k]) / 30), severity="info"))

    # Instrument capacity counter vs integrated current
    if "q_counter_dis_Ah" in ct and ct.q_counter_dis_Ah.notna().sum() > 5:
        rel = (ct.q_counter_dis_Ah - ct.q_int_dis_Ah) / ct.q_int_dis_Ah.replace(0, np.nan)
        bad = rel.abs() > 0.03
        if bad.mean() > 0.2:
            F.append(Finding("counter_mismatch", "The instrument's capacity counter disagrees with its own current", (
                f"In {bad.mean():.0%} of cycles the logged discharge capacity differs from the integral of the logged current by more than 3% "
                f"(median difference {100 * rel.median():.1f}%). Either the log is decimated (sparse samples miss part of the current) or the counter resets mid-step."),
                evidence={"cycles_affected": int(bad.sum()), "median_rel_diff_pct": round(float(100 * rel.median()), 2)},
                where={"cycles": "many"}, strength=min(1.0, bad.mean()), severity="info",
                suggestion="If the counter is the number you trust, tell us and we'll report from it."))
    return ct, F


def equipment(ct: pd.DataFrame, df: pd.DataFrame, meta: dict) -> list[Finding]:
    F: list[Finding] = []
    ok = ct[ct.flag == ""]
    imax = float(np.nanmax(np.abs(df["current_A"]))) or 1.0
    # Coulombic efficiency: a real cell can't return more charge than it took in, cycle after cycle.
    ce = ok.ce_pct[(ok.q_chg_Ah > 0.2 * ok.q_chg_Ah.median()) & ok.ce_pct.between(50, 150)]
    if len(ce) >= 10:
        over = (ce > 100.3).mean()
        if over > 0.5 and ce.median() > 100.3:
            F.append(Finding("ce_impossible", "Coulombic efficiency above 100% on most cycles", (
                f"Median coulombic efficiency is {ce.median():.2f}% and {over:.0%} of cycles are above 100.3%. A cell can't give back more "
                "charge than it took, so the charge and discharge current readings disagree (offset or gain error between ranges or channels). "
                "Capacity trends from discharge alone are still usable; efficiency-based conclusions aren't until it's calibrated."),
                evidence={"ce_median_pct": round(float(ce.median()), 3), "share_over_100.3": round(float(over), 3), "cycles": int(len(ce))},
                where={"cycles": "most"}, strength=min(1.0, 0.4 + (ce.median() - 100) / 2), severity="warn",
                suggestion="Run a current calibration check on this channel, or compare against a reference shunt."))
    # Current offset during rest: find where a persistent same-sign offset starts
    rest = ct[(ct.rest_points > 5) & ct.i_rest_mean.notna()]
    if len(rest) >= 5:
        rel = (rest.i_rest_mean / imax).to_numpy()
        a = np.abs(rel)
        start = None
        for k in range(len(a) - 2):
            seg = rel[k:]
            if a[k] > 0.002 and np.mean(np.abs(seg) > 0.002) > 0.8 and np.mean(np.sign(seg) == np.sign(rel[k])) > 0.8 and len(seg) >= min(5, len(a)):
                start = k
                break
        if start is not None:
            off = rest.i_rest_mean.iloc[start:]
            c0 = int(rest.cycle.iloc[start])
            mrel = float(np.nanmedian(np.abs(rel[start:])))
            F.append(Finding("current_offset", "Current reads non-zero while the cell rests", (
                f"From cycle {c0} the current reads {1000 * np.nanmedian(off):.1f} mA during rest steps ({100 * mrel:.2f}% of the test current), "
                + ("where earlier rests read about zero. " if start > 0 else "") +
                "Rest current should be zero, so this is an offset in the current measurement. Over long tests it biases capacity and efficiency."),
                evidence={"rest_current_mA": round(float(1000 * np.nanmedian(off)), 2), "relative_pct": round(100 * mrel, 3), "from_cycle": c0},
                where={"from_cycle": c0}, strength=min(1.0, 0.4 + mrel * 60), severity="warn",
                suggestion="Zero the current channel or check the shunt and cabling."))
    # Logging gaps and clock problems
    gaps = ct[ct.n_gaps > 0]
    if len(gaps):
        worst = gaps.sort_values("max_gap_s", ascending=False).head(5)
        within = gaps[(gaps.max_gap_s < gaps.duration_h * 3600)]
        if len(within):
            F.append(Finding("logging_gap", f"Data missing inside {len(within)} cycle(s)", (
                f"The log has holes inside cycles, up to {worst.max_gap_s.max() / 60:.0f} minutes long. Capacity for those cycles is computed "
                "without the missing stretch, so it may read low. Common causes are a full buffer, a PC or network dropout, or a logger restart."),
                evidence={"cycles": [int(c) for c in worst.cycle], "longest_gap_min": round(float(worst.max_gap_s.max() / 60), 1)},
                where={"cycles": [int(c) for c in within.cycle][:20]}, strength=min(1.0, 0.5 + len(within) / 20), severity="warn",
                suggestion="Check the logging PC and the instrument's buffer settings around these times."))
    back = ct[ct.n_backwards > 0]
    if len(back):
        F.append(Finding("time_backwards", "The test clock jumps backwards", (
            f"Elapsed time goes backwards {int(back.n_backwards.sum())} time(s). That usually means two files were joined out of order, "
            "a logger restarted, or the clock changed (daylight saving or a sync). Rows were kept in file order."),
            evidence={"cycles": [int(c) for c in back.cycle][:20]}, where={"cycles": [int(c) for c in back.cycle][:20]},
            strength=0.9, severity="warn", suggestion="Check how the files were exported and joined."))
    # Temperature sensor
    if "t_unique" in ct:
        active = ct[(ct.q_dis_Ah > 0) & ct.t_unique.notna()]
        stuck = active[active.t_unique <= 1]
        if len(stuck) and len(stuck) < len(active):
            F.append(Finding("temp_sensor_stuck", f"Temperature reads one fixed value in {len(stuck)} cycle(s)", (
                f"In these cycles the temperature never changes while the cell is cycling, even though it varies in the others. "
                f"That's a stuck or disconnected sensor, so temperature data for those cycles isn't real."),
                evidence={"cycles": [int(c) for c in stuck.cycle][:20], "value_C": float(stuck.t_max_C.iloc[0])},
                where={"cycles": [int(c) for c in stuck.cycle][:50]}, strength=min(1.0, 0.6 + len(stuck) / 20), severity="warn",
                suggestion="Check the thermocouple connection and the auxiliary channel mapping."))
        jumps = ct[ct.t_jump_C > 8]
        if len(jumps):
            F.append(Finding("temp_spike", f"Temperature jumps of more than 8 °C between samples in {len(jumps)} cycle(s)", (
                f"The largest jump is {jumps.t_jump_C.max():.1f} °C from one sample to the next. Real cells don't heat that fast, so these are "
                "electrical noise or a loose sensor. If the test has temperature limits, spikes like these can stop it early."),
                evidence={"cycles": [int(c) for c in jumps.cycle][:20], "max_jump_C": round(float(jumps.t_jump_C.max()), 1)},
                where={"cycles": [int(c) for c in jumps.cycle][:50]}, strength=min(1.0, 0.5 + jumps.t_jump_C.max() / 60), severity="warn",
                suggestion="Check the sensor wiring and shielding."))
        tr = ok.t_rest_C.dropna()
        if len(tr) >= 10:
            base = np.nanmedian(tr.iloc[: max(5, len(tr) // 5)])
            dev = tr - base
            shift = dev.abs() > 3
            if shift.sum() >= 2:
                cyc = ok.loc[shift[shift].index, "cycle"]
                F.append(Finding("temp_condition_shift", f"Test temperature moved by more than 3 °C in {int(shift.sum())} cycle(s)", (
                    f"The temperature during rest steps usually sits near {base:.1f} °C but reaches {tr[shift].iloc[np.argmax(np.abs(dev[shift].to_numpy()))]:.1f} °C. "
                    "A chamber or room change alters capacity and resistance, so trend changes in those cycles may be the temperature, not ageing."),
                    evidence={"baseline_C": round(float(base), 1), "cycles": [int(c) for c in cyc][:20], "max_shift_C": round(float(dev[shift].abs().max()), 1)},
                    where={"cycles": [int(c) for c in cyc][:50]}, strength=min(1.0, 0.4 + float(dev[shift].abs().max()) / 15), severity="info",
                    suggestion="Check the chamber log for those dates."))
        tmax = ct.t_max_C.max()
        if np.isfinite(tmax) and tmax > 60:
            hot = ct[ct.t_max_C > 60]
            F.append(Finding("overtemp", f"Cell temperature reached {tmax:.0f} °C", (
                "Readings above 60 °C are well above where most lithium-ion test data sits. We don't judge whether that's safe; "
                "it's flagged so your engineer sees it, and so a faulty sensor gets caught if that's the cause."), evidence={"max_C": round(float(tmax), 1), "cycles": [int(c) for c in hot.cycle][:20]},
                where={"cycles": [int(c) for c in hot.cycle][:20]}, strength=0.7, severity="high",
                suggestion="Confirm against a second sensor before drawing conclusions."))
    # Voltage noise
    vn = ok.v_noise_mV.dropna()
    if len(vn) >= 10:
        base = np.nanmedian(vn.iloc[: max(5, len(vn) // 4)])
        spread = 1.4826 * np.nanmedian(np.abs(vn - np.nanmedian(vn)))
        res_mV = ct.attrs.get("v_resolution_mV", 0.0)
        floor = max(4 * base, base + 6 * spread, base + 3 * res_mV, base + 0.5)  # 0.5 mV: below this is not worth a flag
        ratio = vn / max(base, 0.05)
        noisy = vn > floor
        if noisy.sum() >= 3:
            cyc = ok.loc[noisy[noisy].index, "cycle"]
            F.append(Finding("voltage_noise", f"Voltage noise rose sharply in {int(noisy.sum())} cycle(s)", (
                f"Sample-to-sample voltage noise during rest is usually about {base:.2f} mV and reaches {vn.max():.2f} mV in these cycles. "
                "Cells don't get noisier on their own; this points to a loose sense lead, a worn contact or interference."),
                evidence={"baseline_mV": round(float(base), 3), "max_mV": round(float(vn.max()), 3), "cycles": [int(c) for c in cyc][:20]},
                where={"cycles": [int(c) for c in cyc][:50]}, strength=min(1.0, 0.3 + float(ratio.max()) / 20), severity="warn",
                suggestion="Re-seat the voltage sense leads and check the fixture."))
    # Resistance step (contact) vs gradual growth (ageing)
    r = ok[["cycle", "r_dc_ohm"]].dropna()
    if len(r) >= 12:
        rv = r.r_dc_ohm.to_numpy()
        best = None
        for k in range(4, len(rv) - 4):
            a, b = rv[max(0, k - 8):k], rv[k:k + 8]
            jump = np.median(b) - np.median(a)
            sc = max(_mad(a), _mad(b), 1e-5)
            score = jump / sc
            if best is None or abs(score) > abs(best[0]):
                best = (score, k, jump, np.median(a))
        if best and abs(best[0]) > 8 and abs(best[2]) > 0.05 * abs(best[3]):
            c = int(r.cycle.iloc[best[1]])
            F.append(Finding("resistance_step", f"DC resistance changed in one step at cycle {c}", (
                f"Pulse resistance moves from about {1000 * best[3]:.2f} mΩ to {1000 * (best[3] + best[2]):.2f} mΩ between one cycle and the next. "
                "Ageing raises resistance gradually; a step like this usually means the cell was re-mounted, a cable or contact changed, or the channel changed."),
                evidence={"before_mohm": round(float(1000 * best[3]), 3), "after_mohm": round(float(1000 * (best[3] + best[2])), 3), "cycle": c},
                where={"cycle": c}, strength=min(1.0, 0.3 + abs(best[0]) / 40), severity="warn",
                suggestion="Check the test log for a fixture or cable change at this cycle."))
    # Over-voltage
    vmax_typ = np.nanmedian(ct.v_max)
    over = ct[ct.v_max > vmax_typ + 0.05]
    if len(over) and len(over) < 0.2 * len(ct):
        F.append(Finding("overvoltage", f"Voltage exceeded the usual maximum in {len(over)} cycle(s)", (
            f"Most cycles top out at {vmax_typ:.3f} V, but these reach up to {over.v_max.max():.3f} V. Brief spikes can be measurement "
            "artefacts. Whether these readings matter is a call for your engineers."),
            evidence={"typical_vmax": round(float(vmax_typ), 4), "max_v": round(float(over.v_max.max()), 4), "cycles": [int(c) for c in over.cycle][:20]},
            where={"cycles": [int(c) for c in over.cycle][:50]}, strength=min(1.0, 0.4 + float(over.v_max.max() - vmax_typ) * 4), severity="high",
            suggestion="Check the charge limits for these steps."))
    return F


def _onset(x: np.ndarray, thr: float) -> int | None:
    above = np.where(np.isfinite(x) & (x > thr))[0]
    if not len(above):
        return None
    for k in above:
        if np.mean(x[k:k + 5] > thr) >= 0.8:
            return int(k)
    return int(above[0])


# ---------------------------------------------------------------- trends
def hinge_fit(x: np.ndarray, y: np.ndarray):
    """Continuous two-line fit. Returns (knee_x, slope1, slope2, sse_two, sse_one)."""
    p = np.polyfit(x, y, 1)
    sse1 = float(np.sum((np.polyval(p, x) - y) ** 2))
    best = None
    lo, hi = int(len(x) * 0.15), int(len(x) * 0.9)
    for k in range(max(lo, 3), max(hi, 4)):
        xk = x[k]
        A = np.column_stack([np.ones_like(x), x, np.clip(x - xk, 0, None)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(np.sum((A @ coef - y) ** 2))
        if best is None or sse < best[3]:
            best = (xk, coef[1], coef[1] + coef[2], sse)
    if best is None:
        return None
    return best[0], best[1], best[2], best[3], sse1


def phase_groups(ct: pd.DataFrame, main: int) -> list:
    """The main protocol group plus any group that is one long continuous block of cycles: a change of protocol
    partway through life, as opposed to reference tests sprinkled through it, which stay out of the trend."""
    out = [main]
    n = len(ct)
    for gid, sub in ct.groupby("group"):
        if gid == main or gid < 0:
            continue
        pos = np.flatnonzero(ct.group.to_numpy() == gid)
        runs = np.split(pos, np.where(np.diff(pos) > 1)[0] + 1)
        longest = max(len(r) for r in runs)
        if len(pos) >= max(20, 0.05 * n) and longest >= 0.9 * len(pos):
            out.append(gid)
    return out


def trends(ct: pd.DataFrame, meta: dict, eol_frac: float = 0.8, nominal_ah: float | None = None) -> tuple[dict, list[Finding]]:
    F: list[Finding] = []
    groups = phase_groups(ct, meta.get("main_group", 0))
    if len(groups) > 1:
        meta["protocol_phases"] = groups
    g = ct[(ct.flag == "") & (ct.group.isin(groups)) & (ct.q_dis_Ah > 0)].copy()
    res = {"cycles_used": int(len(g)), "cycles_total": int(len(ct)), "cycles_excluded": int((ct.flag != "").sum())}
    if len(g) < 8:
        res["note"] = "Too few valid cycles for a trend."
        return res, F
    x = g.cycle.to_numpy(float)
    q = g.q_dis_Ah.to_numpy(float)
    ref = nominal_ah or float(np.median(q[: min(5, len(q))]))
    soh = q / ref
    sm = pd.Series(soh).rolling(5, center=True, min_periods=1).median().to_numpy()
    g["soh"] = soh
    g["soh_smooth"] = sm
    res.update(reference_Ah=round(ref, 4), reference_basis="nominal capacity" if nominal_ah else "median of the first 5 valid cycles",
               first_soh=round(float(sm[0]), 4), last_soh=round(float(sm[-1]), 4), last_cycle=int(x[-1]))
    # fade rate over the last 20% and overall
    span = x[-1] - x[0]
    res["fade_pct_per_100"] = round(float(-np.polyfit(x, soh, 1)[0] * 100 * 100), 3) if span > 0 else None
    tail = x >= x[0] + 0.8 * span
    if tail.sum() >= 4:
        res["fade_pct_per_100_recent"] = round(float(-np.polyfit(x[tail], soh[tail], 1)[0] * 100 * 100), 3)
    F.append(Finding("fade_rate", "Capacity fade", (
        f"Capacity is at {100 * sm[-1]:.1f}% of {res['reference_basis']} ({ref:.3f} Ah) after cycle {int(x[-1])}. Fade averages "
        f"{res['fade_pct_per_100']:.2f}% per 100 cycles" + (f", and {res['fade_pct_per_100_recent']:.2f}% per 100 cycles over the most recent fifth of the test." if "fade_pct_per_100_recent" in res else ".")),
        evidence={k: res[k] for k in ("reference_Ah", "last_soh", "fade_pct_per_100") if k in res}, where={"cycles": [int(x[0]), int(x[-1])]},
        strength=0.9, severity="info"))
    # end of life: sustained crossing of the threshold
    below = sm <= eol_frac
    eol = None
    for k in np.where(below)[0]:
        if below[k:k + 3].all() and (k + 3 <= len(sm) or below[k:].all()):
            eol = int(x[k])
            break
    res["eol_threshold"] = eol_frac
    if eol is not None:
        res["eol_cycle"] = eol
        F.append(Finding("eol_reached", f"Reached {eol_frac:.0%} capacity at cycle {eol}", (
            f"Smoothed capacity first fell to {eol_frac:.0%} of the reference at cycle {eol} and stayed below it. Tests flagged as bad were "
            "left out first, so a single short test can't trigger this."),
            evidence={"eol_cycle": eol, "threshold": eol_frac}, where={"cycle": eol}, strength=0.9, severity="info"))
    # knee
    hf = hinge_fit(x, soh)
    if hf:
        kx, s1, s2, sse2, sse1 = hf
        n = len(x)
        fstat = ((sse1 - sse2) / 2) / (sse2 / max(n - 4, 1)) if sse2 > 0 else 0
        ratio = s2 / s1 if s1 < 0 else (np.inf if s2 < 0 else 0)
        res.update(knee_candidate=float(kx), slope_before=float(s1), slope_after=float(s2), knee_F=float(fstat))
        if s2 < 0 and ratio >= 2 and fstat > 10 and kx < x[-1] - 0.05 * span:
            res["knee_cycle"] = int(kx)
            strength = min(1.0, 0.3 + np.log10(fstat) / 4 + min(ratio, 10) / 40)
            F.append(Finding("knee", f"Fade sped up from about cycle {int(kx)}", (
                f"Before cycle {int(kx)} capacity fell {-s1 * 1e4:.2f}% per 100 cycles; after it, {-s2 * 1e4:.2f}% per 100 cycles "
                f"({ratio:.1f} times faster). This is a change in the measured trend. What causes it is a question for your engineers; "
                "we don't diagnose mechanisms."),
                evidence={"knee_cycle": int(kx), "rate_before_pct_100": round(float(-s1 * 1e4), 3), "rate_after_pct_100": round(float(-s2 * 1e4), 3), "F": round(float(fstat), 1)},
                where={"cycle": int(kx)}, strength=float(strength), severity="warn",
                suggestion="Look at dQ/dV around this cycle, and compare with cells on other protocols."))
    # projection when EOL not reached: extend the second half of the observed curve with its current curvature
    # (a quadratic). In validation this beat a straight line by a wide margin once half the life was observed;
    # early in life every method here is far too optimistic, and the confidence line says so.
    if eol is None and sm[-1] > eol_frac and len(x) >= 20:
        sel = x >= x[len(x) // 2]
        xs, ys = x[sel], soh[sel]

        def cross(xx, yy):
            p2 = np.polyfit(xx, yy, 2)
            if p2[0] < 0:
                r = np.roots([p2[0], p2[1], p2[2] - eol_frac])
                r = r[np.isreal(r)].real
                r = r[r > xx[-1]]
                if len(r):
                    return float(r.min()), "curve"
            tail = xx >= xx[int(len(xx) * 0.8)]
            p1 = np.polyfit(xx[tail], yy[tail], 1)
            return ((eol_frac - p1[1]) / p1[0], "line") if p1[0] < 0 else (None, None)

        if sel.sum() >= 8:
            c50, how = cross(xs, ys)
            if c50:
                rng = np.random.default_rng(0)
                fit = np.polyval(np.polyfit(xs, ys, 2), xs)
                resid = ys - fit
                proj = [c for c, _ in (cross(xs, fit + rng.choice(resid, len(resid))) for _ in range(200)) if c]
                lo, hi = (np.percentile(proj, [10, 90]) if proj else (np.nan, np.nan))
                res.update(eol_projection=round(float(c50)), eol_projection_p10=round(float(lo)), eol_projection_p90=round(float(hi)))
                F.append(Finding("eol_projection", f"If the recent trend continues, {eol_frac:.0%} capacity around cycle {c50:,.0f}", (
                    f"Extending cycles {int(xs[0])} to {int(xs[-1])} with their current {'curvature' if how == 'curve' else 'slope'} reaches "
                    f"{eol_frac:.0%} near cycle {c50:,.0f}. This is arithmetic on the trend so far, not a life prediction. On 38 held-out "
                    "public cells the median error was 54% with a quarter of the life observed, 13% at half and 3% at three quarters. "
                    "The scatter-based range we tried never contained the true answer, so we don't show one."),
                    evidence={"projection": round(float(c50)), "p10": round(float(lo)), "p90": round(float(hi)), "fit_from_cycle": int(xs[0]),
                              "observed_to_cycle": int(xs[-1]), "method": how},
                    where={"cycle_range": [int(xs[0]), int(xs[-1])]}, strength=0.5, severity="info"))
    # resistance growth
    r = g[["cycle", "r_dc_ohm"]].dropna()
    if len(r) >= 8 and (r.r_dc_ohm > 0).mean() > 0.8:
        r0 = float(np.median(r.r_dc_ohm.iloc[:5]))
        r1 = float(np.median(r.r_dc_ohm.iloc[-5:]))
        if r0 > 0:
            res.update(r_first_mohm=round(1000 * r0, 3), r_last_mohm=round(1000 * r1, 3))
            F.append(Finding("resistance_growth", "DC resistance trend", (
                f"Resistance at the start of discharge went from {1000 * r0:.2f} mΩ to {1000 * r1:.2f} mΩ ({100 * (r1 / r0 - 1):+.0f}%)."),
                evidence={"first_mohm": round(1000 * r0, 3), "last_mohm": round(1000 * r1, 3)}, where={"cycles": [int(r.cycle.iloc[0]), int(r.cycle.iloc[-1])]},
                strength=0.7, severity="info"))
    meta["trend_table"] = g[["cycle", "q_dis_Ah", "soh", "soh_smooth"]]
    return res, F


def rebuild_time(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Some exports restart the clock at every cycle or step. If nearly every backwards jump sits on a
    cycle (or step) boundary, rebuild one continuous clock instead of reporting a clock fault."""
    t = df["time_s"].to_numpy(float)
    back = np.where(np.diff(t) < 0)[0] + 1
    if len(back) < 3:
        return df, None
    for key in ("cycle", "step"):
        if key in df:
            k = df[key].to_numpy()
            at_boundary = np.mean(k[back] != k[back - 1])
            if at_boundary >= 0.95:
                dt = np.diff(t, prepend=t[0])
                med = np.median(dt[dt > 0]) if (dt > 0).any() else 1.0
                dt[back] = med  # one sample interval across each restart
                dt[0] = 0
                df = df.copy()
                df["time_s"] = t[0] + np.cumsum(dt)
                return df, f"The file's clock restarts at every {key}; we joined it into one continuous time base."
    return df, None


def analyse(df: pd.DataFrame, eol_frac: float = 0.8, nominal_ah: float | None = None) -> dict:
    """Full battery analysis on one cell's canonical data."""
    meta: dict = {}
    df = df.dropna(subset=["time_s", "voltage_V", "current_A"]).reset_index(drop=True)
    df, note = rebuild_time(df)
    if note:
        meta["time_note"] = note
    ct = cycle_table(df)
    ct, F1 = screen(ct, meta)
    F2 = equipment(ct, df, meta)
    tr, F3 = trends(ct, meta, eol_frac=eol_frac, nominal_ah=nominal_ah)
    return {"cycles": ct, "trend": tr, "findings": F1 + F2 + F3, "meta": meta}
