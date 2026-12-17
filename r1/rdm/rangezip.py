"""Fetch selected members of remote zip archives through HTTP range requests (stdlib only).

Used for the gantry-camera datasets: only the frames and labels that the experiments use are transferred,
from the original public hosts, at the cluster rate limit (RDM_RATE_BPS, default 2.8 MB/s). Members of a zip
that is itself stored (uncompressed) inside an outer zip are read in place. Every member is CRC-checked by
zipfile on extraction.

Spec (JSON list): {"url", "auth": "user:pass" | null, "inner": "path/of/stored/inner.zip" | null,
                   "members": [...], "dest": "relative/dir", "strip": "prefix to drop" | ""}
usage: python -m rdm.rangezip SPEC.json ROOT
"""
from __future__ import annotations

import base64
import io
import json
import os
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RATE = float(os.environ.get("RDM_RATE_BPS", "2800000"))
UA = "Mozilla/5.0 (RoadDM-R1 research downloader)"
BLOCK = 256 * 1024


class _Bucket:
    def __init__(self, rate):
        import threading
        self.rate, self.t0, self.n = rate, time.time(), 0
        self.lock = threading.Lock()

    def take(self, n):
        with self.lock:
            self.n += n
            need = self.n / self.rate - (time.time() - self.t0)
            if time.time() - self.t0 > 30:
                self.t0, self.n = time.time(), 0
        if need > 0:
            time.sleep(need)


BUCKET = _Bucket(RATE)


class RangeFile(io.RawIOBase):
    """Seekable read-only view of bytes [start, start+size) of a remote file."""

    def __init__(self, url, auth=None, start=0, size=None):
        self.url, self.start = url, start
        self.headers = {"User-Agent": UA}
        if auth:
            self.headers["Authorization"] = "Basic " + base64.b64encode(auth.encode()).decode()
        self.size = size if size is not None else self._total() - start
        self.pos = 0
        self.cache = {}

    def _get(self, a, b, tries=6):
        for k in range(tries):
            try:
                req = urllib.request.Request(self.url, headers={**self.headers, "Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.getcode() != 206:
                        raise IOError(f"server ignored the range request (HTTP {r.getcode()})")
                    data = r.read()
                BUCKET.take(len(data))
                return data
            except Exception:
                if k == tries - 1:
                    raise
                time.sleep(5 * (k + 1))

    def _total(self):
        req = urllib.request.Request(self.url, headers={**self.headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            cr = r.headers.get("Content-Range", "")
        return int(cr.rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        out = bytearray()
        a, end = self.pos, self.pos + n
        if n > 4 * BLOCK:   # large member: one request
            out += self._get(self.start + a, self.start + end - 1)
        else:               # small reads (zip headers): cached blocks
            while a < end:
                bi = a // BLOCK
                if bi not in self.cache:
                    lo = bi * BLOCK
                    hi = min(self.size, lo + BLOCK) - 1
                    if len(self.cache) > 64:
                        self.cache.clear()
                    self.cache[bi] = self._get(self.start + lo, self.start + hi)
                blk = self.cache[bi]
                o = a - bi * BLOCK
                take = min(len(blk) - o, end - a)
                out += blk[o:o + take]
                a += take
        self.pos += len(out)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_remote_zip(url, auth=None, inner=None):
    z, _ = open_remote_zip_base(url, auth, inner)
    return z


def open_remote_zip_base(url, auth=None, inner=None):
    """(ZipFile, RangeFile of the archive bytes) for a remote zip or a stored zip inside a remote zip."""
    rf = RangeFile(url, auth)
    z = zipfile.ZipFile(rf)
    if not inner:
        return z, rf
    info = z.getinfo(inner)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{inner} is compressed inside the outer zip; range access needs a stored member")
    rf.seek(info.header_offset)
    hdr = rf.read(30)
    n_name, n_extra = struct.unpack("<HH", hdr[26:30])
    data_off = info.header_offset + 30 + n_name + n_extra
    rin = RangeFile(url, auth, start=data_off, size=info.compress_size)
    return zipfile.ZipFile(rin), rin


def read_member(rf: RangeFile, info: zipfile.ZipInfo) -> bytes:
    """One range request per member: local header + data, decompressed and CRC-checked."""
    import zlib
    slack = 30 + len(info.filename.encode()) + 1024
    a = info.header_offset
    buf = rf._get(rf.start + a, rf.start + min(rf.size, a + slack + info.compress_size) - 1)
    if buf[:4] != b"PK\x03\x04":
        raise IOError(f"bad local header for {info.filename}")
    n_name, n_extra = struct.unpack("<HH", buf[26:30])
    ds = 30 + n_name + n_extra
    data = buf[ds:ds + info.compress_size]
    if len(data) < info.compress_size:
        data += rf._get(rf.start + a + ds + len(data), rf.start + a + ds + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_STORED:
        raw = data
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(data, -15)
    else:
        raise IOError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    return raw


def fetch(spec_path: Path, root: Path, workers: int = int(os.environ.get("RDM_FETCH_WORKERS", "8"))):
    import concurrent.futures as cf
    spec = json.loads(Path(spec_path).read_text())
    for part in spec:
        dest = root / part["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        strip = part.get("strip", "")
        todo = [m for m in part["members"] if not (dest / m[len(strip):]).exists()]
        print(f"[rangezip] {part['url'][:60]} {part.get('inner') or ''}: {len(todo)}/{len(part['members'])} to fetch", flush=True)
        if not todo:
            continue
        z, rf = open_remote_zip_base(part["url"], part.get("auth"), part.get("inner"))
        infos = {i.filename: i for i in z.infolist()}
        t0 = time.time()

        def one(m):
            out = dest / m[len(strip):]
            out.parent.mkdir(parents=True, exist_ok=True)
            for k in range(4):
                try:
                    data = read_member(rf, infos[m])
                    break
                except Exception:
                    if k == 3:
                        raise
                    time.sleep(5 * (k + 1))
            tmp = out.with_name(out.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(out)

        with cf.ThreadPoolExecutor(workers) as ex:
            for k, _ in enumerate(ex.map(one, todo)):
                if k % 100 == 0:
                    print(f"[rangezip] {k + 1}/{len(todo)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("[rangezip] done", flush=True)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]), Path(sys.argv[2]))
