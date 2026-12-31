"""Storm list and forecast targets.

A storm is a >10 MeV proton event that crosses 10 pfu at geostationary orbit,
as listed in NASA CCMC's CLEAR SEP benchmark. At issue time t the target is
whether a storm starts in (t, t + H]. Issue times inside a running storm are
not scored, because then the storm is already happening.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVENT_FILE = ROOT / "data" / "clear_sep_events.csv"
EVENT_URL = ("https://ccmc.gsfc.nasa.gov/swxcoe/clear/clear_data/core_lists/"
             "GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv")
PREFIX = ">10.0 MeV 10.0 pfu"


def load_events(path: Path | str = EVENT_FILE) -> pd.DataFrame:
    raw = pd.read_csv(path)
    ev = pd.DataFrame({
        "start": pd.to_datetime(raw[f"{PREFIX} SEP Start Time"], errors="coerce"),
        "end": pd.to_datetime(raw[f"{PREFIX} SEP End Time"], errors="coerce"),
        "peak_pfu": pd.to_numeric(raw[f"{PREFIX} Max Flux (pfu)"], errors="coerce"),
        "flare_class": raw.get("Flare Class"),
        "source_lon": pd.to_numeric(raw.get("Event Source Longitude"), errors="coerce"),
    })
    ev = ev.dropna(subset=["start"]).sort_values("start").reset_index(drop=True)
    ev["end"] = ev["end"].fillna(ev["start"] + pd.Timedelta(hours=1))
    return ev


def in_event(t: pd.DatetimeIndex, ev: pd.DataFrame) -> np.ndarray:
    s, e = ev["start"].values, ev["end"].values
    i = np.searchsorted(s, t.values, side="right") - 1
    out = np.zeros(len(t), bool)
    ok = i >= 0
    out[ok] = t.values[ok] <= e[i[ok]]
    return out


def hours_to_next_onset(t: pd.DatetimeIndex, ev: pd.DataFrame) -> np.ndarray:
    s = np.sort(ev["start"].values)
    j = np.searchsorted(s, t.values, side="right")
    nxt = np.where(j < len(s), s[np.minimum(j, len(s) - 1)], np.datetime64("NaT", "ns"))
    lead = (nxt - t.values) / np.timedelta64(1, "h")
    return np.where(j < len(s), lead, np.inf)
