"""Telemetry and test-stand channels: anomaly events per channel, and run-vs-reference comparison.

Everything learns "normal" from a baseline the customer picks (default: the earliest 30% of the data,
or reference runs they mark as good). Nothing here needs a GPU.

The forecast-error detector follows the published approach of Hundman et al. (2018, KDD, "Detecting
Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding"), with a linear autoregressive
predictor in place of the LSTM so it runs on a CPU in seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .findings import Finding


def _mad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def _runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """[start, end] index pairs (inclusive) of True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_len]


def _merge(events: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out = []
    for s, e in sorted(events):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# ---------------------------------------------------------------- forecast-error detector
def ar_design(x: np.ndarray, lags: int, exog: np.ndarray | None = None):
    n = len(x)
    cols = [x[lags - k - 1:n - k - 1] for k in range(lags)]
    if exog is not None and exog.size:
        cols += [exog[lags:, j] for j in range(exog.shape[1])]
    X = np.column_stack(cols + [np.ones(n - lags)])
    return X, x[lags:]


def fit_ar(x, lags=30, exog=None, ridge=1e-2):
    X, y = ar_design(x, lags, exog)
    A = X.T @ X + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def predict_ar(x, coef, lags=30, exog=None, horizon=1):
    """One-step-ahead predictions. Returns array aligned with x (first `lags` are nan)."""
    X, _ = ar_design(x, lags, exog)
    p = np.full(len(x), np.nan)
    p[lags:] = X @ coef
    return p


def dynamic_threshold(e_s: np.ndarray, z_range=np.arange(2.0, 10.5, 0.5)):
    """Nonparametric threshold from Hundman et al.: pick z that best separates the anomalous tail."""
    mu, sd = np.nanmean(e_s), np.nanstd(e_s)
    if not np.isfinite(sd) or sd == 0:
        return np.inf, 0.0
    best, best_z = -np.inf, None
    for z in z_range:
        eps = mu + z * sd
        below = e_s[e_s < eps]
        above = e_s >= eps
        if not above.any():
            continue
        seqs = _runs(above)
        dmu = (mu - np.mean(below)) / mu if mu else 0
        dsd = (sd - np.std(below)) / sd
        score = (dmu + dsd) / (above.sum() + len(seqs) ** 2)
        if score > best:
            best, best_z = score, z
    if best_z is None:
        return np.inf, 0.0
    return mu + best_z * sd, best_z


def forecast_anomalies(train: np.ndarray, test: np.ndarray, exog_train=None, exog_test=None, lags: int = 30,
                       span: int = 70, prune: float = 0.13, window: int = 2100) -> list[dict]:
    """Anomalous index ranges in `test` with a 0..1 strength. Channels should be numeric 1-D arrays."""
    lags = min(lags, max(2, len(train) // 10))
    coef = fit_ar(train, lags, exog_train)
    pred = predict_ar(test, coef, lags, exog_test)
    err = np.abs(test - pred)
    err[:lags] = 0
    e_s = pd.Series(err).ewm(span=span).mean().to_numpy()
    # threshold in rolling windows, as in the paper, so slow regime changes don't swamp it
    flags = np.zeros(len(test), bool)
    peak = np.zeros(len(test))
    w = min(window, len(test))
    for s0 in range(0, len(test), max(1, w // 2)):
        seg = e_s[s0:s0 + w]
        if len(seg) < 50:
            continue
        eps, z = dynamic_threshold(seg)
        if not np.isfinite(eps):
            continue
        # ignore tiny errors relative to the channel's scale
        floor = 0.05 * (np.nanmax(train) - np.nanmin(train) + 1e-9)
        hit = (seg >= eps) & (seg > floor)
        flags[s0:s0 + w] |= hit
        peak[s0:s0 + w] = np.maximum(peak[s0:s0 + w], np.where(hit, seg, 0))
    events = _merge(_runs(flags), gap=max(5, lags))
    if not events:
        return []
    # pruning: drop sequences whose peak error is within `prune` of the next one down (Hundman et al.)
    maxes = np.array([e_s[s:e + 1].max() for s, e in events])
    non_anom = e_s[~flags]
    order = np.argsort(-maxes)
    vals = list(maxes[order]) + [np.nanmax(non_anom) if non_anom.size else 0.0]
    keep = np.zeros(len(events), bool)
    for k in range(len(order)):
        if vals[k] > 0 and (vals[k] - vals[k + 1]) / vals[k] > prune:
            keep[order[:k + 1]] = True
    out = []
    ref = np.nanmax(non_anom) if non_anom.size else 1.0
    for (s, e), m, kp in zip(events, maxes, keep):
        if kp:
            out.append({"start": s, "end": e, "peak_error": float(m), "strength": float(min(1.0, 0.3 + 0.2 * np.log2(max(m / (ref + 1e-12), 1.0))))})
    return out


# ---------------------------------------------------------------- simple per-channel checks
def channel_checks(x: np.ndarray, base: np.ndarray, name: str, t: np.ndarray | None = None, range_margin: float = 0.1) -> list[Finding]:
    F: list[Finding] = []
    n = len(x)
    tt = t if t is not None else np.arange(n)
    nan = ~np.isfinite(x)
    for s, e in _runs(nan, min_len=max(5, n // 1000)):
        F.append(Finding("channel_dropout", f"{name}: no data for {e - s + 1} samples", (
            f"The channel is empty from {tt[s]:.6g} to {tt[e]:.6g}. Anything computed from it over that stretch is missing, not zero."),
            evidence={"samples": e - s + 1}, where={"channel": name, "start": float(tt[s]), "end": float(tt[e]), "i0": s, "i1": e},
            strength=0.9, severity="warn"))
    bfin = base[np.isfinite(base)]
    if bfin.size < 20:
        return F
    # stuck: identical values for far longer than the baseline ever holds still
    same = np.concatenate([[False], np.diff(x) == 0]) & np.isfinite(x)
    bsame = np.concatenate([[False], np.diff(bfin) == 0])
    base_runs = [e - s + 1 for s, e in _runs(bsame)]
    base_max = max(base_runs) if base_runs else 0
    if np.std(bfin) > 0:
        min_len = max(20, 3 * base_max)
        for s, e in _runs(same, min_len=min_len):
            F.append(Finding("channel_stuck", f"{name}: stuck at {x[s]:.6g} for {e - s + 2} samples", (
                f"The value doesn't change at all for {e - s + 2} samples, while in the reference period it never held still for more than "
                f"{base_max + 1}. That usually means a frozen sensor, a dropped link holding the last value, or a saturated input."),
                evidence={"value": float(x[s]), "samples": e - s + 2, "baseline_longest_flat": base_max + 1},
                where={"channel": name, "start": float(tt[max(s - 1, 0)]), "end": float(tt[e]), "i0": max(s - 1, 0), "i1": e},
                strength=min(1.0, 0.5 + (e - s) / (10 * min_len)), severity="warn"))
    # range: outside the baseline envelope with margin
    lo, hi = np.percentile(bfin, [0.1, 99.9])
    margin = range_margin * (hi - lo) + 1e-12
    out = (x < lo - margin) | (x > hi + margin)
    for s, e in _merge(_runs(out & np.isfinite(x)), gap=10)[:50]:
        seg = x[s:e + 1]
        ext = np.nanmax(seg) if np.nanmax(seg) > hi else np.nanmin(seg)
        dist = (ext - hi) / (hi - lo + 1e-12) if ext > hi else (lo - ext) / (hi - lo + 1e-12)
        F.append(Finding("channel_range", f"{name}: outside its normal range", (
            f"Reaches {ext:.6g} where the reference period stayed between {lo:.6g} and {hi:.6g}."),
            evidence={"extreme": float(ext), "baseline_low": float(lo), "baseline_high": float(hi)},
            where={"channel": name, "start": float(tt[s]), "end": float(tt[e]), "i0": s, "i1": e},
            strength=float(min(1.0, 0.4 + dist)), severity="info"))
    return F


# ---------------------------------------------------------------- channel analysis
def analyse_channels(df: pd.DataFrame, channels: list[str], baseline_mask: np.ndarray | None = None,
                     time_col: str = "time_s", exog_cols: list[str] | None = None, forecast: bool = True, params: dict | None = None) -> dict:
    params = params or {}
    n = len(df)
    if baseline_mask is None:
        baseline_mask = np.arange(n) < int(0.3 * n)
    t = df[time_col].to_numpy(float) if time_col in df else np.arange(n, dtype=float)
    F: list[Finding] = []
    # time base problems
    dt = np.diff(t)
    if (dt < 0).any():
        F.append(Finding("time_backwards", "Timestamps go backwards", f"Time decreases {int((dt < 0).sum())} time(s).",
                         evidence={"count": int((dt < 0).sum())}, where={"channel": time_col}, strength=0.9, severity="warn"))
    med = np.median(dt[dt > 0]) if (dt > 0).any() else 0
    if med:
        big = np.where(dt > 20 * med)[0]
        if len(big):
            F.append(Finding("logging_gap", f"{len(big)} gap(s) in the time base", (
                f"Samples usually arrive every {med:.4g} s, but there are {len(big)} gap(s), the longest {dt.max():.4g} s."),
                evidence={"count": int(len(big)), "longest_s": float(dt.max())}, where={"channel": time_col, "i": [int(b) for b in big[:20]]},
                strength=0.8, severity="info"))
    exog = df[exog_cols].to_numpy(float) if exog_cols else None
    for c in channels:
        x = df[c].to_numpy(float)
        F += channel_checks(x, x[baseline_mask], c, t, range_margin=params.get("range_margin", 0.1))
        if forecast and np.isfinite(x).sum() > 200 and np.nanstd(x[baseline_mask]) > 0:
            xf = pd.Series(x).interpolate(limit_direction="both").to_numpy()
            tr = xf[baseline_mask]
            ev = forecast_anomalies(tr, xf, exog[baseline_mask] if exog is not None else None, exog, lags=params.get("lags", 30),
                                    span=params.get("span", 70), prune=params.get("prune", 0.13), window=params.get("window", 2100))
            for e in ev:
                F.append(Finding("telemetry_anomaly", f"{c}: unusual behaviour", (
                    f"From {t[e['start']]:.6g} to {t[e['end']]:.6g} the channel departs from what its own recent history predicts, "
                    "by more than the usual forecast error. This is the kind of change an engineer should look at; it can be a real event "
                    "(mode change, fault, load) or a sensor issue."),
                    evidence={"peak_error": round(e["peak_error"], 6)},
                    where={"channel": c, "start": float(t[e["start"]]), "end": float(t[e["end"]]), "i0": e["start"], "i1": e["end"]},
                    strength=e["strength"], severity="info"))
    return {"findings": F}


# ---------------------------------------------------------------- runs vs reference runs
def run_features(run: pd.DataFrame, channels: list[str]) -> dict:
    f = {"n": len(run)}
    for c in channels:
        x = run[c].to_numpy(float)
        x = x[np.isfinite(x)]
        if not x.size:
            continue
        d = np.diff(x) if x.size > 1 else np.array([0.0])
        f.update({f"{c}|mean": x.mean(), f"{c}|std": x.std(), f"{c}|p05": np.percentile(x, 5), f"{c}|p95": np.percentile(x, 95),
                  f"{c}|max": x.max(), f"{c}|min": x.min(), f"{c}|rough": np.sqrt(np.mean(d ** 2))})
    return f


def compare_runs(runs: dict[str, pd.DataFrame], channels: list[str], reference: list[str]) -> dict:
    """Score each run against the reference runs. Features are standardised by the reference spread."""
    feats = pd.DataFrame({k: run_features(v, channels) for k, v in runs.items()}).T
    ref = feats.loc[[r for r in reference if r in feats.index]]
    med = ref.median()
    scale = (1.4826 * (ref - med).abs().median()).replace(0, np.nan)
    scale = scale.fillna(ref.std().replace(0, np.nan)).fillna(1e-9)
    z = (feats - med) / scale
    score = z.abs().clip(upper=50).pow(2).mean(axis=1).pow(0.5)
    ref_scores = score.loc[ref.index]
    thr = float(np.percentile(ref_scores, 95) * 1.5) if len(ref_scores) >= 5 else 6.0
    F = []
    for run_id, s in score.items():
        if run_id in reference or s <= thr:
            continue
        top = z.loc[run_id].abs().sort_values(ascending=False).head(4)
        what = ", ".join(f"{k.replace('|', ' ')} ({z.loc[run_id, k]:+.0f} spreads)" for k in top.index)
        F.append(Finding("run_anomaly", f"Run {run_id} differs from the reference runs", (
            f"Its overall difference score is {s:.1f} against a limit of {thr:.1f} set from the reference runs. Biggest differences are in {what}."),
            evidence={"score": round(float(s), 2), "threshold": round(thr, 2), "top_features": {k: round(float(z.loc[run_id, k]), 2) for k in top.index}},
            where={"run": run_id}, strength=float(min(1.0, 0.3 + 0.1 * s / max(thr, 1e-9))), severity="info"))
    return {"scores": score, "threshold": thr, "findings": F}
