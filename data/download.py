"""Stream a monthly Lichess database file (.pgn.zst) to disk.

A full month is ~30 GB compressed (~100 M games). Usually we only need a prefix:
use --max-mb to stop after that many compressed megabytes (the file is a single
zstd stream, so a prefix still decompresses fine up to the cut-off point).

    python -m data.download --month 2026-11 --max-mb 2000
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def download(month: str, out_dir: str, max_mb: float | None, retries: int = 8) -> str:
    """Download with automatic resume (HTTP Range) on dropped connections."""
    for attempt in range(retries + 1):
        try:
            return _download_once(month, out_dir, max_mb)
        except (OSError, urllib.error.URLError) as e:  # ConnectionReset, timeouts, ...
            if attempt == retries:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"  connection problem ({e}); resuming in {wait}s (attempt {attempt + 1}/{retries})", flush=True)
            time.sleep(wait)


def _download_once(month: str, out_dir: str, max_mb: float | None) -> str:
    url = BASE.format(month=month)
    os.makedirs(out_dir, exist_ok=True)
    suffix = f".first{int(max_mb)}MB" if max_mb else ""
    path = os.path.join(out_dir, f"lichess_{month}{suffix}.pgn.zst")
    limit = int(max_mb * 1024 * 1024) if max_mb else None
    done = os.path.getsize(path) if os.path.exists(path) else 0
    if limit and done >= limit:
        print(f"already have {path} ({done / 1e6:.0f} MB)")
        return path
    req = urllib.request.Request(url, headers={"User-Agent": "chess-ml-trainer"})
    if done:
        req.add_header("Range", f"bytes={done}-")  # resume
    t0, got = time.time(), 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(path, "ab" if done else "wb") as f:
        total = resp.headers.get("Content-Length")
        print(f"downloading {url}\n  -> {path} (server size {int(total) / 1e9 if total else 0:.1f} GB, "
              f"limit {max_mb or 'none'} MB)")
        while True:
            want = 1 << 20
            if limit:
                want = min(want, limit - done - got)
                if want <= 0:
                    break
            chunk = resp.read(want)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if got % (64 << 20) < (1 << 20):
                rate = got / max(time.time() - t0, 1e-9) / 1e6
                print(f"  {(done + got) / 1e6:8.0f} MB  ({rate:.1f} MB/s)", flush=True)
    print(f"done: {(done + got) / 1e6:.0f} MB in {time.time() - t0:.0f}s")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", default="2026-11", help="YYYY-MM")
    ap.add_argument("--max-mb", type=float, default=None, help="stop after this many compressed MB")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "raw"))
    args = ap.parse_args(argv)
    download(args.month, args.out, args.max_mb)


if __name__ == "__main__":
    sys.exit(main())
