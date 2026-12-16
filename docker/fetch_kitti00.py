#!/usr/bin/env python3
"""Fetch left grey images of KITTI odometry sequence 00 (or a subset) plus its ground-truth poses.

KITTI odometry 00 is KITTI raw 2011_10_03_drive_0027 (synced/rectified), odometry frame i == raw
frame i, image_00 == odometry image_0 (left grey camera). Instead of downloading the 18 GB raw zip
(or the 22 GB odometry zip), only the needed PNG members are read with HTTP range requests (the zip
central directory sits at the end of the file and is read once).

Output:
  OUT/image_0/NNNNNN.png   (file name == odometry frame number)
  OUT/poses_00.txt         (KITTI ground-truth poses of sequence 00, 4541 lines)

Usage:
  python3 -I fetch_kitti00.py OUT                 # demo subset: frames 50-299 and 1500-1749 (~120 MB)
  python3 -I fetch_kitti00.py OUT all             # the whole sequence, 4541 frames (~1.1 GB)
  python3 -I fetch_kitti00.py OUT 0-999 3000-3499 # any list of inclusive ranges
"""
import io
import json
import os
import sys
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

RAW = ("https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_10_03_drive_0027/"
       "2011_10_03_drive_0027_sync.zip")
POSES = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip"
MEMBER = "2011_10_03/2011_10_03_drive_0027_sync/image_00/data/%010d.png"
NUM_FRAMES = 4541


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310 - fixed https URL
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + n, self.size) - 1
        data = http_range(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def http_range(url, lo, hi, tries=6):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (lo, hi)})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:  # nosec B310 - fixed https URL
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
    return b""


def parse_frames(args):
    if not args:
        args = ["50-299", "1500-1749"]
    if args == ["all"]:
        return list(range(NUM_FRAMES))
    frames = set()
    for a in args:
        lo, _, hi = a.partition("-")
        frames.update(range(int(lo), int(hi or lo) + 1))
    return sorted(f for f in frames if 0 <= f < NUM_FRAMES)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    frames = parse_frames(sys.argv[2:])
    os.makedirs(os.path.join(out, "image_0"), exist_ok=True)

    poses = os.path.join(out, "poses_00.txt")
    if not os.path.exists(poses):
        z = zipfile.ZipFile(io.BufferedReader(HttpFile(POSES), buffer_size=1 << 20))
        with z.open("dataset/poses/00.txt") as src, open(poses + ".part", "wb") as f:
            f.write(src.read())
        os.replace(poses + ".part", poses)

    cache = os.path.join(out, "raw_zip_index.json")
    if os.path.exists(cache):
        with open(cache) as f:
            infos = json.load(f)
    else:
        z = zipfile.ZipFile(io.BufferedReader(HttpFile(RAW), buffer_size=1 << 22))
        infos = {i.filename: (i.header_offset, i.compress_size, i.compress_type, i.CRC)
                 for i in z.infolist() if "/image_00/data/" in i.filename}
        with open(cache, "w") as f:
            json.dump(infos, f)
    print("zip index: %d image_00 members; fetching %d frames" % (len(infos), len(frames)), flush=True)

    def get(frame):
        dst = os.path.join(out, "image_0", "%06d.png" % frame)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return
        name = MEMBER % frame
        offset, csize, ctype, crc = infos[name]
        # one request: local header (30 bytes + name + extra field) + compressed data
        buf = http_range(RAW, offset, offset + 30 + len(name) + 1024 + csize - 1)
        nlen = int.from_bytes(buf[26:28], "little")
        xlen = int.from_bytes(buf[28:30], "little")
        data = buf[30 + nlen + xlen:30 + nlen + xlen + csize]
        if ctype == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) & 0xffffffff != crc:
            raise IOError("CRC mismatch for " + name)
        with open(dst + ".part", "wb") as f:
            f.write(data)
        os.replace(dst + ".part", dst)

    with ThreadPoolExecutor(int(os.environ.get("FETCH_THREADS", "16"))) as ex:
        for n, _ in enumerate(ex.map(get, frames)):
            if n % 250 == 0:
                print("fetched %d/%d" % (n, len(frames)), flush=True)
    print("done: %s (%d frames)" % (out, len(frames)), flush=True)


if __name__ == "__main__":
    main()
