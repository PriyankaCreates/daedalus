"""Write notebooks/kaggle_extract.ipynb, a self-contained GPU notebook.

The notebook carries its own copy of src/surya_sep/extract.py and of the
issue-time plan, so it runs on Kaggle or Colab without this repository
being public.
"""
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

intro = """# Surya features for proton storm forecasting

This notebook reads full-disk Solar Dynamics Observatory images from NASA's public
`nasa-surya-bench` bucket, runs NASA-IBM's Surya-1.0 encoder (frozen) on them and saves a
small feature vector for each forecast day. Training and scoring happen afterwards on a
laptop with `scripts/score.py`.

**Settings:** Accelerator *GPU T4 x1* (or P100), Internet *on*.

The 2,735 forecast days are split into 6 shards of about 456. Set `SHARD` below, then use
*Save Version -> Save & Run All (Commit)* so it runs in the background and keeps its output.
A shard stops itself before Kaggle's 12-hour limit; running the same shard again continues
where it stopped.

Run the timing cell first (`LIMIT = 3`) to see how long one shard will take."""

settings = """SHARD = 0          # 0 to 5
LIMIT = None       # set to 3 for a quick timing run
TIME_BUDGET_H = 11.0"""

install = """%%bash
set -e
pip install -q einops timm hdf5plugin h5netcdf numba scikit-image xarray boto3 wandb "huggingface_hub>=0.24" pyyaml
if [ ! -d /kaggle/working/Surya ]; then
  git clone --depth 1 https://github.com/NASA-IMPACT/Surya /kaggle/working/Surya
fi
mkdir -p /kaggle/working/assets"""

weights = """from huggingface_hub import hf_hub_download
for f in ("config.yaml", "scalers.yaml", "surya.366m.v1.pt"):
    hf_hub_download("nasa-ibm-ai4science/Surya-1.0", f, local_dir="/kaggle/working/assets")
import torch
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU found: turn on the GPU accelerator")"""

run = """import sys, io, pandas as pd
from pathlib import Path
sys.path.insert(0, "/kaggle/working")
import surya_sep_extract as ex

plan = pd.read_csv(io.StringIO(PLAN_CSV), parse_dates=["time"])
log = ex.run(plan, SHARD, surya_dir=Path("/kaggle/working/Surya"),
             assets=Path("/kaggle/working/assets"), out=Path("/kaggle/working/features"),
             scratch=Path("/kaggle/tmp/frames"), device="cuda", limit=LIMIT,
             time_budget_h=TIME_BUDGET_H)
print(log.status.value_counts())
ok = log[log.status == "ok"]
if len(ok):
    per = (ok.wait_s + ok.model_s).mean()
    print(f"about {per:.0f} s per day, so one shard of ~456 days is ~{per * 456 / 3600:.1f} h")
print("half-precision fallbacks to float32:", getattr(ex.encode, "fp32_fallbacks", 0))
small = ex.compact(Path("/kaggle/working/features"), SHARD)
print(small.name, round(small.stat().st_size / 1e6, 1), "MB  <- download this file from the Output tab")"""

finish = """Each committed shard leaves `surya_features_shard<k>.npz` (a few MB) in its Output tab.
Download the six files and send them back; `scripts/merge_and_score.py` does the rest."""


def main():
    src = (ROOT / "src" / "surya_sep" / "extract.py").read_text()
    plan = pd.read_csv(ROOT / "data" / "plan.csv")[["time", "shard"]]
    plan_csv = plan.to_csv(index=False)
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(intro),
        nbf.v4.new_code_cell(settings),
        nbf.v4.new_code_cell(install),
        nbf.v4.new_code_cell(weights),
        nbf.v4.new_code_cell("%%writefile /kaggle/working/surya_sep_extract.py\n" + src),
        nbf.v4.new_code_cell(f'PLAN_CSV = """{plan_csv}"""\nprint(PLAN_CSV.count(chr(10)) - 1, "forecast days in the plan")'),
        nbf.v4.new_code_cell(run),
        nbf.v4.new_markdown_cell(finish),
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
    out = ROOT / "notebooks" / "kaggle_extract.ipynb"
    nbf.write(nb, out)
    print(out, round(out.stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()
