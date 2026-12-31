"""Merge the per-shard feature files from Kaggle and score them.

    python scripts/merge_and_score.py path/to/surya_features_shard*.npz
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from surya_sep.extract import merge_uploads  # noqa: E402
import score  # noqa: E402

if __name__ == "__main__":
    files = [Path(f) for f in sys.argv[1:]]
    dest = merge_uploads(files, ROOT / "data" / "surya_features.npz")
    score.main(dest, False, ROOT / "results")
