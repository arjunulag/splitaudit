"""Download the two public datasets into data/.

Usage:
    python scripts/fetch_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from splitaudit.data import DATASETS  # noqa: E402


def main() -> None:
    target = ROOT / "data"
    target.mkdir(exist_ok=True)
    for name, spec in DATASETS.items():
        path = target / spec["file"]
        if path.exists():
            print(f"{name}: already have {path.name}")
            continue
        print(f"{name}: downloading {spec['url']}")
        urllib.request.urlretrieve(spec["url"], path)
        print(f"  saved {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
