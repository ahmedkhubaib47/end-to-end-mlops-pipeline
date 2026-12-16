"""Download the public UCI dataset into git-ignored ``data/raw/``.

Source: UCI Machine Learning Repository, dataset 350,
"Default of Credit Card Clients" (Yeh & Lien, 2009).
URL: https://archive.ics.uci.edu/static/public/350/data.csv
Dataset page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The raw file is never committed; this script is the reproducible
acquisition step. It verifies the expected shape/columns after
download and prints the file SHA-256 for the experiment registry.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import DATASET_URL, RAW_DATA_PATH, file_sha256, load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DATASET_URL)
    parser.add_argument("--out", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--force", action="store_true",
                        help="re-download even if the file exists")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        print(f"Already present: {args.out} (use --force to re-download)")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {args.url} -> {args.out}")
        request = urllib.request.Request(
            args.url, headers={"User-Agent": "mlops-pipeline-demo/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            args.out.write_bytes(response.read())

    df = load_dataset(args.out)
    print(f"Rows: {len(df)}  Columns: {df.shape[1]}  "
          f"Target rate: {df['default_next_month'].mean():.4f}")
    print(f"SHA-256: {file_sha256(args.out)}")


if __name__ == "__main__":
    main()
