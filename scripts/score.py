"""Train small classifiers on frozen Surya features and score them against Icarus.

Question: does the Sun as Surya sees it (full-disk SDO images) warn of solar
proton storms better than Icarus, which sees only GOES proton fluxes?

Every forecast is issued at 00:00 UT for "a storm starts in the next 24 h".
Training uses 13 May 2010 to 2019; every choice (feature set, PCA size,
regularisation, warning threshold) is made with leave-one-year-out
cross-validation inside those years. The test years 2020-2024 are scored once.

Icarus's probabilities come from its strict past-to-future model (trained on
1986-2011), so they are out of sample for every year used here. Its warning
threshold is picked on 2012-2019 by the same rule as Surya's.

Usage:
    python scripts/score.py --features data/surya_features.npz
    python scripts/score.py --synthetic      # pipeline check with fake features
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from surya_sep.events import load_events  # noqa: E402

FEATURE_SETS = {"mean": ("mean",), "top": ("top",), "all": ("mean", "max", "top")}
PCA_SIZES = (8, 16, 32)
C_GRID = (0.01, 0.1, 1.0)
TEST_YEARS = 5.0  # 2020-2024


# ------------------------------------------------------------------ scoring
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def hss(y, w) -> float:
    y = np.asarray(y, bool); w = np.asarray(w, bool)
    tp = (y & w).sum(); fp = (~y & w).sum(); fn = (y & ~w).sum(); tn = (~y & ~w).sum()
    n = tp + fp + fn + tn
    exp = ((tp + fn) * (tp + fp) + (tn + fn) * (tn + fp)) / n
    return float((tp + tn - exp) / (n - exp)) if n != exp else np.nan


def pick_threshold(y, p, weight=None) -> float:
    """Threshold that maximises the Heidke skill score (rewards few false alarms)."""
    grid = np.unique(np.quantile(p, np.linspace(0.80, 0.999, 200)))
    if weight is None:
        vals = [hss(y, p >= g) for g in grid]
    else:  # weighted HSS: expand background days by their weight
        reps = np.round(weight).astype(int)
        yy, pp = np.repeat(y, reps), np.repeat(p, reps)
        vals = [hss(yy, pp >= g) for g in grid]
    return float(grid[int(np.nanargmax(vals))])


def evaluate(y, p, thr, years=TEST_YEARS, base_rate=None) -> dict:
    y = np.asarray(y, int); p = np.asarray(p, float); w = p >= thr
    hits = int((w & (y == 1)).sum()); n_storm = int(y.sum())
    fa = int((w & (y == 0)).sum())
    lo, hi = wilson(hits, n_storm)
    br = y.mean() if base_rate is None else base_rate
    bs = np.mean((p - y) ** 2); bs0 = np.mean((br - y) ** 2)
    return {"storm_days_warned": hits, "storm_days": n_storm,
            "warned_share": hits / n_storm if n_storm else np.nan, "ci_lo": lo, "ci_hi": hi,
            "false_alarms": fa, "false_alarms_per_year": fa / years,
            "false_share": fa / max(int(w.sum()), 1),
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "bss": float(1 - bs / bs0), "threshold": thr}


def storms_caught(issue_times: pd.DatetimeIndex, warned: np.ndarray, events: pd.DataFrame,
                  first: str = "2020-01-01", last: str = "2025-01-01") -> dict:
    """Score by storm rather than by day.

    Each storm has one forecast that could have warned it: the one issued at
    00:00 UT on the day it starts (the 24 h window that contains the onset).
    A storm counts as caught if that forecast was a warning. The lead time is
    the time from that issue time to the onset. Storms whose issue time fell
    inside an earlier running storm have no forecast and are counted apart.
    """
    ev = events[(events.start >= first) & (events.start < last)]
    warned_at = pd.Series(np.asarray(warned, bool), index=issue_times)
    caught, missed, unscored, leads = 0, 0, 0, []
    for t0 in ev.start:
        issue = t0.floor("D")
        if t0 == issue:  # onset exactly at 00:00 belongs to the previous window
            issue -= pd.Timedelta(days=1)
        if issue not in warned_at.index:
            unscored += 1
        elif warned_at.loc[issue]:
            caught += 1
            leads.append((t0 - issue) / pd.Timedelta(hours=1))
        else:
            missed += 1
    n = caught + missed
    lo, hi = wilson(caught, n)
    return {"storms_caught": caught, "storms_scored": n, "storms_unscored": unscored,
            "storm_share": caught / n if n else np.nan, "storm_ci_lo": lo, "storm_ci_hi": hi,
            "median_lead_h": float(np.median(leads)) if leads else np.nan}


# ------------------------------------------------------------------- models
def probe(n_pca: int, C: float):
    return make_pipeline(StandardScaler(), PCA(n_components=n_pca, random_state=0),
                         LogisticRegression(C=C, max_iter=2000))


def loyo_scores(X, y, wt, years, n_pca, C) -> np.ndarray:
    """Out-of-fold probabilities, one training year held out at a time."""
    oof = np.full(len(y), np.nan)
    for yr in np.unique(years):
        te = years == yr
        tr = ~te
        if y[tr].sum() < 3:
            continue
        m = probe(min(n_pca, tr.sum() - 1), C)
        m.fit(X[tr], y[tr], logisticregression__sample_weight=wt[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def weighted_pr_auc(y, p, w) -> float:
    ok = ~np.isnan(p)
    return float(average_precision_score(y[ok], p[ok], sample_weight=w[ok]))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# -------------------------------------------------------------------- data
def load_features(path: Path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=False)
    t = pd.to_datetime(z["time"])
    cols = {}
    for k in ("mean", "max", "top"):
        a = z[k].astype(np.float32)
        for j in range(a.shape[1]):
            cols[f"{k}_{j}"] = a[:, j]
    return pd.DataFrame(cols, index=t).sort_index()


def synthetic_features(plan: pd.DataFrame, dim: int = 64, seed: int = 0) -> pd.DataFrame:
    """Fake features with a weak storm signal, for checking the pipeline only."""
    rng = np.random.default_rng(seed)
    t = pd.to_datetime(plan.time)
    near = (plan.lead_h <= 48).to_numpy()
    cols = {}
    for k in ("mean", "max", "top"):
        a = rng.normal(size=(len(plan), dim)).astype(np.float32)
        a[:, :4] += 1.2 * near[:, None]
        for j in range(dim):
            cols[f"{k}_{j}"] = a[:, j]
    return pd.DataFrame(cols, index=t)


def main(features: Path | None, synthetic: bool, out: Path) -> dict:
    plan = pd.read_csv(ROOT / "data" / "plan.csv", parse_dates=["time"]).set_index("time")
    feats = synthetic_features(plan.reset_index()) if synthetic else load_features(features)
    icarus = pd.read_csv(ROOT / "data" / "icarus_daily_00ut.csv", parse_dates=["time"]).set_index("time")
    df = plan.join(feats, how="inner").join(icarus[["icarus_p24", "rule_24"]], how="left")
    missing = len(plan) - len(df)
    tr = df[df.split == "train"]; te = df[df.split == "test"]
    years = tr.index.year.to_numpy()
    y_tr, w_tr = tr.y24.to_numpy(), tr.weight.to_numpy()
    base_rate = np.average(y_tr, weights=w_tr)

    # 1. choose the Surya probe by leave-one-year-out CV on 2010-2019
    cv_rows, best = [], None
    for name, groups in FEATURE_SETS.items():
        cols = [c for c in df.columns if c.split("_")[0] in groups]
        X = tr[cols].to_numpy()
        for n_pca in PCA_SIZES:
            for C in C_GRID:
                oof = loyo_scores(X, y_tr, w_tr, years, n_pca, C)
                s = weighted_pr_auc(y_tr, oof, w_tr)
                cv_rows.append({"features": name, "pca": n_pca, "C": C, "cv_pr_auc": s})
                if best is None or s > best["cv_pr_auc"]:
                    best = {"features": name, "pca": n_pca, "C": C, "cv_pr_auc": s,
                            "cols": cols, "oof": oof}
    cv = pd.DataFrame(cv_rows).sort_values("cv_pr_auc", ascending=False)

    ok = ~np.isnan(best["oof"])
    thr_surya = pick_threshold(y_tr[ok], best["oof"][ok], w_tr[ok])
    model = probe(best["pca"], best["C"])
    model.fit(tr[best["cols"]].to_numpy(), y_tr, logisticregression__sample_weight=w_tr)
    p_surya = model.predict_proba(te[best["cols"]].to_numpy())[:, 1]

    # 2. Icarus, threshold picked on 2012-2019 at the same issue times
    ic_tr = tr[tr.icarus_p24.notna()]
    thr_icarus = pick_threshold(ic_tr.y24.to_numpy(), ic_tr.icarus_p24.to_numpy(),
                                ic_tr.weight.to_numpy())
    p_icarus = te.icarus_p24.to_numpy()

    # 3. Both together: logistic regression on Icarus's logit and Surya's
    #    out-of-fold score, fitted on 2012-2019 where both exist out of sample
    st = tr.assign(surya_oof=best["oof"])
    st = st[st.icarus_p24.notna() & st.surya_oof.notna()]
    Z = np.c_[logit(st.icarus_p24), logit(st.surya_oof)]
    stack = LogisticRegression(C=1.0, max_iter=1000).fit(Z, st.y24, sample_weight=st.weight)
    oof_stack = np.full(len(st), np.nan)
    for yr in np.unique(st.index.year):
        m = st.index.year == yr
        s_ = LogisticRegression(C=1.0, max_iter=1000).fit(Z[~m], st.y24[~m], sample_weight=st.weight[~m])
        oof_stack[m] = s_.predict_proba(Z[m])[:, 1]
    thr_stack = pick_threshold(st.y24.to_numpy(), oof_stack, st.weight.to_numpy())
    p_stack = stack.predict_proba(np.c_[logit(p_icarus), logit(p_surya)])[:, 1]

    y_te = te.y24.to_numpy()
    events = load_events()
    res = {}
    for label, p, thr in (("Icarus alone (GOES protons only)", p_icarus, thr_icarus),
                          ("Surya alone (SDO images)", p_surya, thr_surya),
                          ("Icarus + Surya combined", p_stack, thr_stack)):
        res[label] = {**evaluate(y_te, p, thr, base_rate=base_rate),
                      **storms_caught(te.index, p >= thr, events)}
    # paired block bootstrap (by calendar month) for the PR-AUC gap
    rng = np.random.default_rng(0)
    months = te.index.to_period("M").astype(str).to_numpy()
    um = np.unique(months)
    gaps = []
    for _ in range(2000):
        pick = rng.choice(um, len(um))
        idx = np.concatenate([np.flatnonzero(months == m) for m in pick])
        if y_te[idx].sum() == 0:
            continue
        gaps.append(average_precision_score(y_te[idx], p_stack[idx])
                    - average_precision_score(y_te[idx], p_icarus[idx]))
    gap_ci = np.percentile(gaps, [2.5, 97.5]).tolist()

    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(res).T
    lines = ["| Model | Storms caught | Median lead (h) | False alarms per year | Share of warnings false | ROC AUC | PR AUC | Brier skill |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in table.iterrows():
        lines.append(f"| {k} | {int(r.storms_caught)} of {int(r.storms_scored)} "
                     f"({r.storm_share:.0%}, {r.storm_ci_lo:.0%}-{r.storm_ci_hi:.0%}) | {r.median_lead_h:.1f} | "
                     f"{r.false_alarms_per_year:.1f} | {r.false_share:.0%} | "
                     f"{r.roc_auc:.2f} | {r.pr_auc:.2f} | {r.bss:.2f} |")
    n_unscored = int(table.storms_unscored.iloc[0])
    tag = "synthetic (pipeline check, not a result)" if synthetic else "SDO features"
    md = [f"# Test 2020-2024, daily 00:00 UT, 24 h horizon ({tag})", "",
          f"Probe chosen by CV: features={best['features']}, PCA={best['pca']}, C={best['C']}.",
          f"Samples missing from the feature file: {missing}.",
          f"Storms starting while an earlier storm was still running (no forecast to score): {n_unscored}.",
          "", *lines, "",
          f"PR AUC gain of Icarus + Surya over Icarus, 95% month-block bootstrap: "
          f"{gap_ci[0]:+.3f} to {gap_ci[1]:+.3f}."]
    name = "synthetic_check" if synthetic else "test_2020_2024"
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    table.to_csv(out / f"{name}.csv")
    cv.to_csv(out / f"{name}_cv.csv", index=False)
    pd.DataFrame({"time": te.index, "y24": y_te, "surya": p_surya, "icarus": p_icarus,
                  "both": p_stack}).to_csv(out / f"{name}_predictions.csv", index=False)
    summary = {"table": res, "pr_auc_gap_ci": gap_ci, "probe": {k: best[k] for k in ("features", "pca", "C")},
               "missing": missing}
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n".join(md))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "surya_features.npz")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    main(None if a.synthetic else a.features, a.synthetic, a.out)
