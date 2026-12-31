"""Runs the feature extractor on a tiny random-weight Surya and fake frames.

Checks the parts that can't be checked without a GPU and the real data:
model construction from a config, the forward call, token pooling, the
normalisation of a NetCDF frame and the resumable shard file.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SURYA = Path(os.environ.get("SURYA_DIR", "../Surya"))
if not SURYA.exists():
    pytest.skip("needs a checkout of NASA-IMPACT/Surya", allow_module_level=True)
sys.path.insert(0, str(SURYA))
sys.path.insert(0, str(SURYA / "easy_inference"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surya_sep import extract  # noqa: E402

CHANNELS = ['aia94', 'aia131', 'aia171', 'aia193', 'aia211', 'aia304', 'aia335',
            'aia1600', 'hmi_m', 'hmi_bx', 'hmi_by', 'hmi_bz', 'hmi_v']


def tiny_config(img=128):
    return {
        "data": {"sdo_channels": CHANNELS, "time_delta_input_minutes": [-60, 0]},
        "model": {"img_size": img, "patch_size": 16, "embed_dim": 64, "depth": 4,
                  "n_spectral_blocks": 2, "num_heads": 4, "mlp_ratio": 2.0,
                  "drop_rate": 0.0, "window_size": 2, "dp_rank": 4,
                  "learned_flow": False, "rpe": False, "ensemble": None,
                  "finetune": True},
    }


def test_encode_and_pool():
    from run_easy_inference import build_model
    model = build_model(tiny_config()).eval()
    frames = [np.random.randn(13, 128, 128).astype(np.float32) for _ in range(2)]
    tokens = extract.encode(model, frames, "cpu")
    assert tokens.shape == (1, 64, 64)  # (128/16)^2 tokens, embed 64
    f = extract.pool_tokens(tokens, top_k=8)
    assert f["mean"].shape == (64,) and f["top"].shape == (64,)
    assert f["grid"].shape == (16, 64)
    assert f["mean"].dtype == np.float16
    assert np.allclose(f["mean"], tokens[0].mean(0).numpy(), atol=1e-2)


def test_read_frame(tmp_path):
    import h5netcdf
    p = tmp_path / "20240510_0000.nc"
    with h5netcdf.File(p, "w") as nc:
        nc.dimensions = {"y": 8, "x": 8}
        for c in CHANNELS:
            v = nc.create_variable(c, ("y", "x"), "f4")
            v[:] = np.abs(np.random.randn(8, 8)) * 100
    from types import SimpleNamespace
    sc = {c: SimpleNamespace(mean=1.0, std=2.0, epsilon=1e-8, sl_scale_factor=1.0) for c in CHANNELS}
    arr = extract.read_frame(p, CHANNELS, sc)
    assert arr.shape == (13, 8, 8) and np.isfinite(arr).all()


def test_shard_store_resumes(tmp_path):
    s = extract.ShardStore(tmp_path / "shard_0.npz")
    feats = {k: np.zeros(4, np.float16) for k in ("mean", "max", "top")}
    feats["grid"] = np.zeros((16, 4), np.float16)
    s.add("2024-05-10 00:00", ["a", "b"], feats)
    s.save()
    s2 = extract.ShardStore(tmp_path / "shard_0.npz")
    assert s2.done() == {"2024-05-10 00:00"}
    s2.add("2024-05-11 00:00", ["c", "d"], feats)
    s2.save()
    z = np.load(tmp_path / "shard_0.npz")
    assert list(z["time"]) == ["2024-05-10 00:00", "2024-05-11 00:00"]
    assert z["grid"].shape == (2, 16, 4)


def test_run_loop_with_fake_bucket(tmp_path, monkeypatch):
    """The whole loop: listing, nearest-frame match, download, encode, save, resume."""
    import h5netcdf
    import pandas as pd
    from types import SimpleNamespace
    from run_easy_inference import build_model

    days = pd.to_datetime(["2024-05-10", "2024-05-11", "2024-05-12"])
    keys = []
    for d in days:  # frames 6 min off the hour, within the 12 min tolerance
        for off in (-60, 0):
            t = d + pd.Timedelta(minutes=off + 6)
            keys.append(f"{t:%Y/%m}/{t:%Y%m%d_%H%M}.nc")
    keys.remove(keys[-1])  # last day lacks its 00 UT frame -> skipped

    class Pager:
        def paginate(self, Bucket, Prefix):
            yield {"Contents": [{"Key": k} for k in keys if k.startswith(Prefix)]}

    class Client:
        def get_paginator(self, name):
            return Pager()

    def fake_download(client, key, dest):
        with h5netcdf.File(dest, "w") as nc:
            nc.dimensions = {"y": 128, "x": 128}
            for c in CHANNELS:
                nc.create_variable(c, ("y", "x"), "f4")[:] = np.abs(np.random.randn(128, 128))
        return dest

    sc = {c: SimpleNamespace(mean=0.0, std=1.0, epsilon=1e-8, sl_scale_factor=1.0) for c in CHANNELS}
    monkeypatch.setattr(extract, "s3_client", lambda: Client())
    monkeypatch.setattr(extract, "download", fake_download)
    monkeypatch.setattr(extract, "load_model",
                        lambda *a: (build_model(tiny_config()).eval(), sc, CHANNELS))
    plan = pd.DataFrame({"time": days, "shard": 0})
    out = tmp_path / "features"
    log = extract.run(plan, 0, SURYA, tmp_path, out, tmp_path / "scratch", device="cpu", save_every=1)
    assert list(log.status) == ["ok", "ok", "missing frame"]
    z = np.load(out / "shard_0.npz")
    assert list(z["time"]) == ["2024-05-10 00:00", "2024-05-11 00:00"]
    assert z["mean"].shape == (2, 64)
    # running again does nothing new for the finished days
    log2 = extract.run(plan, 0, SURYA, tmp_path, out, tmp_path / "scratch", device="cpu")
    assert list(log2.status) == ["missing frame"]
    small = extract.compact(out, 0)
    merged = extract.merge_uploads([small, small], tmp_path / "all.npz")
    assert len(np.load(merged)["time"]) == 2
