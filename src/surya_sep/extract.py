"""Turn SDO frames into Surya features, one issue time at a time.

Runs on a GPU machine (Kaggle or Colab) next to a checkout of NASA-IMPACT/Surya.
For each issue time t it streams the two frames Surya expects (t - 60 min and
t) from the public `nasa-surya-bench` S3 bucket, runs the frozen 366M encoder
once, pools the 65,536 output tokens and deletes the frames. The next sample
downloads while the GPU works on the current one.

Saved per issue time (float16):
  mean (1280)   average over the whole disk
  max (1280)    per-feature maximum over the disk
  top (1280)    average of the 64 tokens with the largest norm, which are
                almost always the active regions
  grid (16x1280) 4 x 4 average-pooled map, kept for later work

Results are appended to <out>/shard_<k>.npz every few samples, so a stopped
run picks up where it left off.
"""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "nasa-surya-bench"
OFFSETS_MIN = (-60, 0)
TOLERANCE_MIN = 12
TOP_K = 64


# ----------------------------------------------------------------- S3 access
def s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED,
                                            max_pool_connections=32))


class FrameIndex:
    """Lists the bucket one month at a time and finds the frame nearest a time."""

    def __init__(self, client):
        self.client = client
        self.months: dict[tuple[int, int], pd.Series] = {}
        self.lock = threading.Lock()

    def _month(self, y: int, m: int) -> pd.Series:
        key = (y, m)
        with self.lock:
            if key in self.months:
                return self.months[key]
        keys = []
        pager = self.client.get_paginator("list_objects_v2")
        for page in pager.paginate(Bucket=BUCKET, Prefix=f"{y}/{m:02d}/"):
            keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".nc")]
        times = pd.to_datetime([Path(k).stem for k in keys], format="%Y%m%d_%H%M", errors="coerce")
        s = pd.Series(keys, index=times).dropna().sort_index()
        s = s[~s.index.duplicated()]
        with self.lock:
            self.months[key] = s
        return s

    def nearest(self, t: pd.Timestamp) -> tuple[str, pd.Timestamp] | None:
        cands = []
        for d in (t - pd.Timedelta(days=1), t, t + pd.Timedelta(days=1)):
            s = self._month(d.year, d.month)
            if len(s):
                cands.append(s)
        if not cands:
            return None
        s = pd.concat(cands)
        s = s[~s.index.duplicated()].sort_index()
        gap = np.abs((s.index - t) / pd.Timedelta(minutes=1))
        i = int(np.argmin(gap))
        if gap[i] > TOLERANCE_MIN:
            return None
        return s.iloc[i], s.index[i]


def download(client, key: str, dest: Path) -> Path:
    from boto3.s3.transfer import TransferConfig

    cfg = TransferConfig(multipart_chunksize=16 * 1024**2, max_concurrency=16)
    tmp = dest.with_suffix(".part")
    client.download_file(BUCKET, key, str(tmp), Config=cfg)
    tmp.rename(dest)
    return dest


# --------------------------------------------------------------------- model
def load_model(surya_dir: Path, assets: Path, device: str):
    """Build Surya-1.0 exactly as NASA's easy-inference script does."""
    import torch
    import yaml

    sys.path.insert(0, str(surya_dir))
    sys.path.insert(0, str(surya_dir / "easy_inference"))
    from run_easy_inference import build_model  # noqa: E402
    from surya.utils.data import build_scalers  # noqa: E402

    cfg = yaml.safe_load(open(assets / "config.yaml"))
    cfg["data"]["time_delta_input_minutes"] = list(OFFSETS_MIN)
    cfg["data"]["n_input_timestamps"] = len(OFFSETS_MIN)
    cfg["model"]["finetune"] = True  # return encoder tokens, skip the image decoder
    model = build_model(cfg)
    state = torch.load(assets / "surya.366m.v1.pt", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith("unembed")]
    if bad:
        raise RuntimeError(f"weights missing for {bad[:5]}")
    model.to(device).eval()
    scalers = build_scalers(info=yaml.safe_load(open(assets / "scalers.yaml")))
    channels = list(cfg["data"]["sdo_channels"])
    return model, scalers, channels


def read_frame(path: Path, channels: list[str], scalers) -> np.ndarray:
    import h5netcdf
    from surya.datasets.helio import transform

    with h5netcdf.File(path, "r") as nc:
        data = np.stack([np.asarray(nc.variables[c][:], dtype=np.float32) for c in channels])
    means = np.array([scalers[c].mean for c in channels])
    stds = np.array([scalers[c].std for c in channels])
    eps = np.array([scalers[c].epsilon for c in channels])
    slf = np.array([scalers[c].sl_scale_factor for c in channels])
    return transform(data, means, stds, slf, eps).astype(np.float32, copy=False)


def pool_tokens(tokens, top_k: int = TOP_K) -> dict[str, np.ndarray]:
    """tokens: (1, L, D) with L a square number. Returns float16 feature arrays."""
    import torch
    import torch.nn.functional as F

    x = tokens[0].float()  # L, D
    L, D = x.shape
    g = int(round(L ** 0.5))
    assert g * g == L, f"{L} tokens is not a square grid"
    norms = x.norm(dim=1)
    k = min(top_k, L)
    top = x[torch.topk(norms, k).indices].mean(0)
    grid = F.adaptive_avg_pool2d(x.T.reshape(1, D, g, g), 4)[0].reshape(D, 16).T
    out = {"mean": x.mean(0), "max": x.amax(0), "top": top, "grid": grid}
    return {k: v.detach().cpu().numpy().astype(np.float16) for k, v in out.items()}


def _amp_dtype(device: str):
    import torch

    if device != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability()
    # Surya was trained in bfloat16; T4 and P100 lack it, so use float16 there
    return torch.bfloat16 if major >= 8 else torch.float16


def encode(model, frames: list[np.ndarray], device: str):
    """Frozen encoder forward. Falls back to float32 if half precision overflows."""
    import torch

    ts = torch.from_numpy(np.stack(frames, axis=1))[None].to(device)  # 1, C, T, H, W
    dt = torch.tensor([[(OFFSETS_MIN[-1] - o) / 60.0 for o in OFFSETS_MIN]],
                      dtype=torch.float32, device=device)
    batch = {"ts": ts, "time_delta_input": dt}
    amp = _amp_dtype(device)
    with torch.inference_mode():
        if amp is not None:
            with torch.autocast(device_type="cuda", dtype=amp):
                tok = model(batch)
            if torch.isfinite(tok).all():
                return tok
            encode.fp32_fallbacks = getattr(encode, "fp32_fallbacks", 0) + 1
        return model(batch)


# ------------------------------------------------------------------ the loop
class ShardStore:
    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, list] = {}
        if path.exists():
            z = np.load(path, allow_pickle=False)
            self.rows = {k: list(z[k]) for k in z.files}

    def done(self) -> set[str]:
        return set(self.rows.get("time", []))

    def add(self, time_str: str, frame_times: list[str], feats: dict[str, np.ndarray]):
        self.rows.setdefault("time", []).append(time_str)
        self.rows.setdefault("frames", []).append("|".join(frame_times))
        for k, v in feats.items():
            self.rows.setdefault(k, []).append(v)

    def save(self):
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.asarray(v) for k, v in self.rows.items()})
        os.replace(tmp, self.path)


def run(plan: pd.DataFrame, shard: int, surya_dir: Path, assets: Path, out: Path,
        scratch: Path, device: str = "cuda", limit: int | None = None,
        save_every: int = 10, time_budget_h: float = 11.0) -> pd.DataFrame:
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    store = ShardStore(out / f"shard_{shard}.npz")
    todo = plan[plan["shard"] == shard].copy()
    todo["tstr"] = pd.to_datetime(todo["time"]).dt.strftime("%Y-%m-%d %H:%M")
    todo = todo[~todo.tstr.isin(store.done())]
    if limit:
        todo = todo.head(limit)
    print(f"shard {shard}: {len(todo)} issue times left", flush=True)

    client = s3_client()
    index = FrameIndex(client)
    model, scalers, channels = load_model(surya_dir, assets, device)
    log = []

    def fetch(tstr: str):
        t = pd.Timestamp(tstr)
        got = []
        for off in OFFSETS_MIN:
            hit = index.nearest(t + pd.Timedelta(minutes=off))
            if hit is None:
                return tstr, None
            key, ft = hit
            dest = scratch / Path(key).name
            if not dest.exists():
                download(client, key, dest)
            got.append((dest, ft))
        return tstr, got

    pool = ThreadPoolExecutor(max_workers=2)
    queue = list(todo.tstr)
    pending = [pool.submit(fetch, s) for s in queue[:2]]
    nxt = 2
    for n in range(len(queue)):
        t0 = time.time()
        tstr, got = pending.pop(0).result()
        if nxt < len(queue):
            pending.append(pool.submit(fetch, queue[nxt]))
            nxt += 1
        t_dl = time.time() - t0
        if got is None:
            log.append({"time": tstr, "status": "missing frame"})
            continue
        try:
            frames = [read_frame(p, channels, scalers) for p, _ in got]
            t1 = time.time()
            feats = pool_tokens(encode(model, frames, device))
            t_gpu = time.time() - t1
            store.add(tstr, [str(ft) for _, ft in got], feats)
            log.append({"time": tstr, "status": "ok", "wait_s": round(t_dl, 1),
                        "model_s": round(t_gpu, 1)})
        except Exception as e:  # keep going, record why
            log.append({"time": tstr, "status": f"error: {e}"[:200]})
        finally:
            for p, _ in got:
                p.unlink(missing_ok=True)
        if (n + 1) % save_every == 0:
            store.save()
            ok = [r for r in log if r["status"] == "ok"]
            rate = (time.time() - t_start) / max(len(ok), 1)
            print(f"{n + 1}/{len(queue)} done, {rate:.0f} s each, "
                  f"~{rate * (len(queue) - n - 1) / 3600:.1f} h left", flush=True)
        if (time.time() - t_start) / 3600 > time_budget_h:
            print("time budget reached, saving and stopping; run this shard again to finish")
            break
    store.save()
    pool.shutdown(wait=False, cancel_futures=True)
    shutil.rmtree(scratch, ignore_errors=True)
    logdf = pd.DataFrame(log)
    logdf.to_csv(out / f"shard_{shard}_log.csv", index=False)
    return logdf


def compact(out: Path, shard: int | None = None) -> Path:
    """Small upload file (no grid): one shard, or every shard merged."""
    parts = [out / f"shard_{shard}.npz"] if shard is not None else sorted(out.glob("shard_[0-9]*.npz"))
    keep = ("time", "frames", "mean", "max", "top")
    loaded = [np.load(p) for p in parts]
    merged = {k: np.concatenate([z[k] for z in loaded]) for k in keep}
    name = f"surya_features_shard{shard}.npz" if shard is not None else "surya_features.npz"
    dest = out / name
    np.savez_compressed(dest, **merged)
    return dest


def merge_uploads(files: list[Path], dest: Path) -> Path:
    """Join the per-shard upload files into one, dropping repeats."""
    loaded = [np.load(p) for p in files]
    keys = ("time", "frames", "mean", "max", "top")
    merged = {k: np.concatenate([z[k] for z in loaded]) for k in keys}
    _, first = np.unique(merged["time"], return_index=True)
    merged = {k: v[np.sort(first)] for k, v in merged.items()}
    np.savez_compressed(dest, **merged)
    return dest
