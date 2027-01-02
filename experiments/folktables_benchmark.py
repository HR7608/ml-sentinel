#!/usr/bin/env python3
"""
Folktables cross-state benchmark: does input drift tell you when a model got worse?

Train on California (2018 ACS data), deploy to the other 49 states, and compare
label-free signals (KS, PSI, confidence drop, ATC) with the real accuracy drop.
"""

import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from folktables import ACSEmployment, ACSIncome, ACSPublicCoverage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from ml_sentinel import (
    SentinelMonitor,
    atc_accuracy,
    atc_threshold,
    ks_scores,
    psi_scores,
)

ROOT = Path(__file__).parent.parent
RESULTS_CSV = ROOT / "results" / "folktables_2018.csv"
SUMMARY_JSON = ROOT / "results" / "folktables_2018_summary.json"

YEAR = "2018"
SOURCE_STATE = "CA"
SEED = 42
DEGRADED_PP = 0.02  # accuracy drop that counts as degradation
KS_THRESHOLD = 0.10
PSI_THRESHOLD = 0.25
CONF_THRESHOLD = 0.02
ATC_THRESHOLD = 0.02

TASKS = {
    "income": ACSIncome,
    "employment": ACSEmployment,
    "public_coverage": ACSPublicCoverage,
}

STATES = """
AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO
MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY
""".split()

COLUMNS = set()
for task in TASKS.values():
    COLUMNS |= set(task.features) | {task.target}
COLUMNS |= {"PWGTP", "ST", "AGEP", "PINCP", "WKHP"}


def load_state(state: str, data_dir: Path) -> pd.DataFrame:
    """Download (once) and read the needed columns of one state's file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / f"{YEAR}_csv_p{state.lower()}.zip"

    if not zpath.exists():
        url = (
            "https://www2.census.gov/programs-surveys/acs/data/pums/"
            f"{YEAR}/1-Year/csv_p{state.lower()}.zip"
        )
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(zpath)

    with zipfile.ZipFile(zpath) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as f:
            return pd.read_csv(f, usecols=lambda c: c in COLUMNS)

def run(data_dir: Path) -> None:
    """Train on the source state, then score every other state."""
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    done = set()
    if RESULTS_CSV.exists():
        prev = pd.read_csv(RESULTS_CSV)
        done = set(zip(prev["task"], prev["state"]))

    source = load_state(SOURCE_STATE, data_dir)

    for task_name, task in TASKS.items():
        todo = [s for s in STATES if s != SOURCE_STATE and (task_name, s) not in done]
        if not todo:
            continue

        X, y, _ = task.df_to_numpy(source)
        # State code is constant within a state, so it would always look like drift
        cols = [i for i, f in enumerate(task.features) if f != "ST"]
        names = [task.features[i] for i in cols]

        X_tr, X_ho, y_tr, y_ho = train_test_split(
            X, y, test_size=0.3, random_state=SEED, stratify=y
        )
        model = HistGradientBoostingClassifier(random_state=SEED).fit(X_tr, y_tr)

        p_ho = model.predict_proba(X_ho)
        ho_acc = float((p_ho.argmax(1) == y_ho).mean())
        monitor = SentinelMonitor(method="max_prob")
        ho_conf = monitor.score_from_predictions(p_ho)
        t_atc = atc_threshold(p_ho, y_ho)
        print(f"[{task_name}] holdout accuracy {ho_acc:.4f}", flush=True)

        for state in todo:
            t0 = time.time()
            Xs, ys, _ = task.df_to_numpy(load_state(state, data_dir))
            ps = model.predict_proba(Xs)
            acc = float((ps.argmax(1) == ys).mean())
            ks = ks_scores(X_tr[:, cols], Xs[:, cols])
            psi = psi_scores(X_tr[:, cols], Xs[:, cols])

            row = {
                "task": task_name,
                "state": state,
                "n": len(ys),
                "ca_holdout_acc": ho_acc,
                "acc": acc,
                "acc_drop": ho_acc - acc,
                "ks_max": float(ks.max()),
                "psi_max": float(psi.max()),
                "conf_drop": ho_conf - monitor.score_from_predictions(ps),
                "atc_drop": ho_acc - atc_accuracy(ps, t_atc),
                "ks_feature": names[int(ks.argmax())],
                "psi_feature": names[int(psi.argmax())],
            }
            # Save after every state, so an interrupted run can resume
            pd.DataFrame([row]).to_csv(
                RESULTS_CSV, mode="a", header=not RESULTS_CSV.exists(), index=False
            )
            print(f"  {state} drop={row['acc_drop']:+.3f} ({time.time() - t0:.1f}s)")

def bootstrap_ci(fn, df: pd.DataFrame, n: int = 2000) -> list:
    """95% interval for fn(df), resampling deployments with replacement."""
    rng = np.random.default_rng(SEED)
    vals = [fn(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(n)]
    return [float(np.nanpercentile(vals, q)) for q in (2.5, 97.5)]


def auroc(df: pd.DataFrame, col: str) -> float:
    degraded = df["acc_drop"] > DEGRADED_PP
    if degraded.nunique() < 2:
        return np.nan
    return float(roc_auc_score(degraded, df[col]))


def rank_corr(df: pd.DataFrame, col: str) -> float:
    return float(stats.spearmanr(df[col], df["acc_drop"])[0])


def summarize() -> dict:
    df = pd.read_csv(RESULTS_CSV)
    degraded = df["acc_drop"] > DEGRADED_PP
    signals = {
        "ks_max": KS_THRESHOLD,
        "psi_max": PSI_THRESHOLD,
        "conf_drop": CONF_THRESHOLD,
        "atc_drop": ATC_THRESHOLD,
    }
    out = {
        "data": "ACS 2018 1-Year, train CA, test 49 other states",
        "n_scenarios": len(df),
        "n_test_samples": int(df["n"].sum()),
        "degraded_definition": "accuracy drop vs CA holdout > 2% absolute",
        "n_degraded": int(degraded.sum()),
        "signals": {},
        "per_task": {},
        "cutoff_sensitivity": {},
    }

    for col, thr in signals.items():
        alert = df[col] > thr
        sig = {
            "threshold": thr,
            "tpr": float((alert & degraded).sum() / max(degraded.sum(), 1)),
            "fpr": float((alert & ~degraded).sum() / max((~degraded).sum(), 1)),
            "auroc": auroc(df, col),
            "auroc_ci95": bootstrap_ci(lambda d, c=col: auroc(d, c), df),
            "spearman_vs_acc_drop": rank_corr(df, col),
        }
        if col in ("conf_drop", "atc_drop"):
            sig["mae_vs_acc_drop"] = float((df[col] - df["acc_drop"]).abs().mean())
        out["signals"][col] = sig

    err = df["atc_drop"] - df["acc_drop"]
    out["signals"]["atc_drop"]["max_abs_error"] = float(err.abs().max())
    out["signals"]["atc_drop"]["mean_error"] = float(err.mean())

    for name, g in df.groupby("task"):
        out["per_task"][name] = {
            "n": len(g),
            "n_degraded": int((g["acc_drop"] > DEGRADED_PP).sum()),
            "median_acc_drop": float(g["acc_drop"].median()),
            "max_acc_drop": float(g["acc_drop"].max()),
            "spearman_vs_acc_drop": {c: rank_corr(g, c) for c in signals},
            "atc_mae": float((g["atc_drop"] - g["acc_drop"]).abs().mean()),
            "ks_feature_counts": g["ks_feature"].value_counts().to_dict(),
            "psi_feature_counts": g["psi_feature"].value_counts().to_dict(),
        }

    # Do the conclusions hold if "degraded" is defined differently?
    for cut in (0.01, 0.02, 0.03, 0.05):
        deg = df["acc_drop"] > cut
        thresholds = {**signals, "conf_drop": cut, "atc_drop": cut}
        entry = {"n_degraded": int(deg.sum())}
        for c, v in thresholds.items():
            entry[c] = {
                "alarms_on_degraded": int(((df[c] > v) & deg).sum()),
                "alarms_on_healthy": int(((df[c] > v) & ~deg).sum()),
            }
        out["cutoff_sensitivity"][f"{cut:.2f}"] = entry

    SUMMARY_JSON.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "acs")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not args.summarize:
        run(args.data_dir)
    summarize()