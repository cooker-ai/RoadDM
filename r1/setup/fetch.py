#!/usr/bin/env python3
"""Rate-limited, resumable, verified downloader (stdlib only).

Used for every external download so that the total inbound rate stays
below the cluster red line (default 2.8 MB/s, one file at a time).

Manifest: JSON list of {"name", "urls": [...], "dest", "sha256"?, "size"?}.
Usage:  python3 fetch.py MANIFEST.json ROOT [--only NAME ...]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RATE = float(os.environ.get("RDM_RATE_BPS", "2800000"))
CHUNK = 256 * 1024
UA = "Mozilla/5.0 (RoadDM-R1 research downloader)"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verified(dest: Path, size, sha) -> bool:
    if not dest.exists():
        return False
    st = dest.stat()
    if size and st.st_size != int(size):
        return False
    if not sha:
        return st.st_size > 0
    ok = dest.with_name(dest.name + ".ok")
    stamp = f"{st.st_size}:{int(st.st_mtime)}:{sha}"
    if ok.exists() and ok.read_text().strip() == stamp:
        return True
    if sha256_file(dest) == sha:
        ok.write_text(stamp)
        return True
    return False


def _download(url: str, part: Path, log) -> None:
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        code = r.getcode()
        if start and code != 206:  # server ignored Range: restart
            start = 0
            mode = "wb"
        else:
            mode = "ab" if start else "wb"
        total = r.headers.get("Content-Length")
        total = (int(total) + start) if total else None
        got, t0, last = start, time.time(), time.time()
        sent_window, win_t0 = 0, time.time()
        with open(part, mode) as f:
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                f.write(b)
                got += len(b)
                sent_window += len(b)
                # token bucket: keep the average rate at or below RATE
                need = sent_window / RATE - (time.time() - win_t0)
                if need > 0:
                    time.sleep(need)
                if time.time() - win_t0 > 10:
                    sent_window, win_t0 = 0, time.time()
                if time.time() - last > 30:
                    rate = (got - start) / max(1e-6, time.time() - t0)
                    pct = f"{100*got/total:.1f}%" if total else "?"
                    log(f"  {part.name}: {got/1e6:.1f} MB {pct} @ {rate/1e6:.2f} MB/s")
                    last = time.time()


def fetch_one(item: dict, root: Path, log) -> bool:
    dest = root / item["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, sha = item.get("size"), item.get("sha256")
    if verified(dest, size, sha):
        log(f"[cached] {item['name']}")
        return True
    part = dest.with_name(dest.name + ".part")
    urls = item["urls"] if isinstance(item.get("urls"), list) else [item["url"]]
    for attempt in range(10):
        url = urls[attempt % len(urls)]
        try:
            log(f"[get] {item['name']} <- {url.split('?')[0]} (try {attempt+1})")
            _download(url, part, log)
            if size and part.stat().st_size != int(size):
                if part.stat().st_size > int(size):
                    part.unlink()
                raise RuntimeError(f"size {part.stat().st_size} != {size}")
            if sha and sha256_file(part) != sha:
                part.unlink()
                raise RuntimeError("sha256 mismatch")
            os.replace(part, dest)
            if sha:
                st = dest.stat()
                dest.with_name(dest.name + ".ok").write_text(f"{st.st_size}:{int(st.st_mtime)}:{sha}")
            log(f"[ok] {item['name']} {dest.stat().st_size/1e6:.1f} MB")
            return True
        except (urllib.error.URLError, OSError, RuntimeError, TimeoutError) as e:
            log(f"[retry] {item['name']}: {e!r}")
            time.sleep(min(120, 5 * 2 ** min(attempt, 4)))
    log(f"[FAIL] {item['name']}")
    return False


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root = Path(sys.argv[2])
    only = set(sys.argv[sys.argv.index("--only") + 1:]) if "--only" in sys.argv else None
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    log(f"rate limit {RATE/1e6:.2f} MB/s, {len(manifest)} items")
    bad = []
    for item in manifest:
        if only and item["name"] not in only and not any(item["name"].startswith(o) for o in only):
            continue
        if not fetch_one(item, root, log):
            bad.append(item["name"])
    if bad:
        log(f"FAILED: {bad}")
        return 1
    log("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
