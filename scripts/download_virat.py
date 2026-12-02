"""Download the VIRAT Ground 2.0 clips for one scene from Kitware's public data server.

Only clips with a non-empty events annotation file are downloaded (see docs/decisions.md, D2).
Each file is checked against the release's MD5 sums; finished files are skipped on rerun.

Usage:
    uv run python scripts/download_virat.py            # scene 0002, all clips with events
    uv run python scripts/download_virat.py --limit 10 # first 10 clips only
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

API = "https://data.kitware.com/api/v1"
VIDEOS_FOLDER_ID = "56f581ce8d777f753209ca43"  # VIRAT Ground Dataset / videos_original
RELEASE_DIR = Path("data/raw/release2")
ANNOTATIONS_DIR = RELEASE_DIR / "annotations"
OUT_DIR = RELEASE_DIR / "videos_original"
SUMS_FILE = RELEASE_DIR / "viratdata.sums.txt"


def has_events(clip_id: str) -> bool:
    f = ANNOTATIONS_DIR / f"{clip_id}.viratdata.events.txt"
    return f.is_file() and f.stat().st_size > 0  # some entries are empty folders (D5)


def load_md5s() -> dict[str, str]:
    md5s = {}
    for line in SUMS_FILE.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        md5s[Path(path).name] = digest
    return md5s


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_items() -> list[dict]:
    with urllib.request.urlopen(f"{API}/item?folderId={VIDEOS_FOLDER_ID}&limit=1000") as r:
        return json.load(r)


def download(item_id: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(f"{API}/item/{item_id}/download") as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="0002", help="4-digit scene id, e.g. 0002")
    p.add_argument("--limit", type=int, default=None, help="download only the first N clips")
    args = p.parse_args()

    md5s = load_md5s()
    items = sorted(
        (i for i in list_items() if i["name"].startswith(f"VIRAT_S_{args.scene}")),
        key=lambda i: i["name"],
    )
    items = [i for i in items if has_events(i["name"].removesuffix(".mp4"))][: args.limit]
    total_gb = sum(i["size"] for i in items) / 1e9
    print(f"Scene {args.scene}: {len(items)} clips with events, {total_gb:.2f} GB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for n, item in enumerate(items, 1):
        name = item["name"]
        dest = OUT_DIR / name
        if dest.exists() and md5_of(dest) == md5s[name]:
            print(f"[{n}/{len(items)}] {name} already done")
            continue
        print(f"[{n}/{len(items)}] {name} ({item['size'] / 1e6:.0f} MB)", flush=True)
        download(item["_id"], dest)
        if md5_of(dest) != md5s[name]:
            print(f"    MD5 mismatch, deleting {name}")
            dest.unlink()
            failed.append(name)

    if failed:
        sys.exit(f"{len(failed)} files failed the checksum; rerun to retry: {failed}")
    print("All files downloaded and verified.")


if __name__ == "__main__":
    main()
