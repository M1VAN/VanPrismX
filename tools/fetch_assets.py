#!/usr/bin/env python3
"""Download and SHA-256 verify external 3D scenes for VanPrismX."""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "assets" / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_asset(entry: dict, out_dir: Path) -> None:
    name = entry["name"]
    url = entry["url"]
    expected_sha = entry["sha256"].lower()

    stamp = out_dir / f".{name}.sha256"
    if stamp.exists() and stamp.read_text().strip() == expected_sha:
        print(f"[ok]   {name} (already up to date)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{name}.zip"

    print(f"[dl]   {name} <- {url}")
    urllib.request.urlretrieve(url, archive)

    actual_sha = sha256_file(archive)
    if actual_sha != expected_sha:
        archive.unlink(missing_ok=True)
        sys.exit(f"[FAIL] {name}: SHA-256 mismatch!\n  expected: {expected_sha}\n  actual:   {actual_sha}")

    print(f"[unzip] {name} -> {out_dir}")
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(out_dir)

    archive.unlink()
    stamp.write_text(expected_sha + "\n")
    print(f"[done] {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch external VanPrismX scenes.")
    parser.add_argument("names", nargs="*", help="Specific asset names to fetch (default: all)")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / manifest["output_dir"]

    selected = manifest["assets"]
    if args.names:
        wanted = set(args.names)
        selected = [a for a in selected if a["name"] in wanted]
        if not selected:
            sys.exit(f"No matching assets in manifest: {args.names}")

    for entry in selected:
        fetch_asset(entry, out_dir)


if __name__ == "__main__":
    main()
