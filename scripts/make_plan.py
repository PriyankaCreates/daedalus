"""Choose the issue times whose Sun images Surya will read.

Each sample costs two full-disk SDO frames (t - 60 min and t, about 570 MB
each), so the plan is kept small:

* test, 2020-2024 (after Surya's 2011-2019 pretraining years): one forecast
  every day at 00:00 UT, nothing skipped, so false alarms per year are real;
* train, 13 May 2010 to 2019: every day with a storm starting in the next
  24 h or the 48 h after that, plus every 4th day as background. Background
  days are reweighted in training so the base rate matches the full record.

Writes data/plan.csv with a shard number for each row.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from surya_sep.events import ROOT, hours_to_next_onset, in_event, load_events  # noqa: E402

SDO_START = pd.Timestamp("2010-05-14")
TRAIN_END = pd.Timestamp("2020-01-01")
TEST_END = pd.Timestamp("2025-01-01")


def build(background_every: int = 4, n_shards: int = 6) -> pd.DataFrame:
    ev = load_events()
    days = pd.date_range(SDO_START, TEST_END - pd.Timedelta(days=1), freq="D")
    lead = hours_to_next_onset(days, ev)
    df = pd.DataFrame({"time": days, "lead_h": lead})
    df["eligible"] = ~in_event(days, ev)
    df["y24"] = ((df.lead_h > 0) & (df.lead_h <= 24)).astype(int)
    df["split"] = np.where(df.time < TRAIN_END, "train", "test")

    tr = df.split.eq("train")
    near = df.lead_h <= 72
    bg_pick = (np.arange(len(df)) % background_every) == 0
    keep = df.eligible & (~tr | near | bg_pick)
    df = df[keep].copy()
    # weight background train days up so the train base rate is the true one
    df["weight"] = 1.0
    df.loc[tr[keep] & ~near[keep], "weight"] = float(background_every)
    # spread rows round-robin so every shard has train and test days
    df = df.reset_index(drop=True)
    df["shard"] = np.arange(len(df)) % n_shards
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--background-every", type=int, default=4)
    ap.add_argument("--shards", type=int, default=6)
    a = ap.parse_args()
    plan = build(a.background_every, a.shards)
    out = ROOT / "data" / "plan.csv"
    plan.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    g = plan.groupby("split")
    print(g.size().to_string())
    print("storm days:", g.y24.sum().to_string())
    print("per shard:", plan.shard.value_counts().sort_index().tolist())
    print(f"frames to stream: {2 * len(plan)} (~{2 * len(plan) * 0.57 / 1000:.1f} TB)")
