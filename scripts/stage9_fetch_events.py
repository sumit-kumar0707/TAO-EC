"""Stage 9a: build a small labelled event mini-set WITHOUT downloading large archives.

Sources
  * UR Fall Detection (Kwolek & Kepski 2014, CC BY-NC-SA 4.0): fall-NN-cam0.mp4 (falls) and adl-NN-cam0.mp4 (normal
    daily activity), direct HTTP.
  * UCF-Crime (Sultani et al. 2018) mirror on Hugging Face (jinmang2/ucf_crime): the Anomaly-Videos-Part-*.zip archives
    are 5-7 GB each, so we read only the zip central directory over HTTP range requests and download just the
    smallest N clips of the wanted classes (Fighting, RoadAccidents) plus a few Normal clips if present.
Run:  .venv\\Scripts\\python scripts\\stage9_fetch_events.py --list            (inspect archives, no video download)
      .venv\\Scripts\\python scripts\\stage9_fetch_events.py --per-class 8    (fetch)
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import DATA  # noqa: E402

URFALL = "http://fenix.ur.edu.pl/~mkepski/ds/data/"
HF = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/"
PARTS = [f"Anomaly-Videos-Part-{i}.zip" for i in range(1, 5)] + ["Testing_Normal_Videos.zip"]
WANTED = {"fight": "fighting", "accident": "roadaccident", "normal": "normal"}


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url = url
        r = requests.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.url = r.url
        self.pos = 0

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, n=-1):
        if n == -1 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def list_archive(name):
    zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(HF + name + "?download=true"), buffer_size=1 << 20))
    return zf, [i for i in zf.infolist() if not i.is_dir()]


def fetch_urfall(out, n):
    out.mkdir(parents=True, exist_ok=True)
    for cls, prefix in (("fall", "fall"), ("normal_adl", "adl")):
        d = out / cls
        d.mkdir(exist_ok=True)
        for k in range(1, n + 1):
            fn = f"{prefix}-{k:02d}-cam0.mp4"
            dst = d / fn
            if dst.exists():
                continue
            r = requests.get(URFALL + fn, timeout=300)
            if r.status_code == 200 and len(r.content) > 1000:
                dst.write_bytes(r.content)
                print(f"  {cls}/{fn}: {len(r.content) / 1e6:.1f} MB")
            else:
                print(f"  missing {fn} ({r.status_code})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--urfall", type=int, default=8)
    ap.add_argument("--max-mb", type=float, default=60, help="skip clips larger than this")
    args = ap.parse_args()
    out = DATA / "events"
    out.mkdir(parents=True, exist_ok=True)

    print("UR Fall ...")
    if not args.list:
        fetch_urfall(out, args.urfall)

    chosen = {k: [] for k in WANTED}
    for part in PARTS:
        try:
            zf, infos = list_archive(part)
        except Exception as e:  # noqa: BLE001
            print(f"{part}: cannot read remotely ({e})")
            continue
        folders = sorted({i.filename.split("/")[-2] if "/" in i.filename else "" for i in infos})
        print(f"{part}: {len(infos)} files, folders: {folders}")
        for cls, key in WANTED.items():
            hits = [i for i in infos if key in i.filename.lower() and i.filename.lower().endswith(".mp4")]
            hits.sort(key=lambda i: i.file_size)
            for i in hits:
                if i.file_size <= args.max_mb * 1e6:
                    chosen[cls].append((part, zf, i))
    for cls, items in chosen.items():
        items.sort(key=lambda t: t[2].file_size)
        items = items[:args.per_class]
        print(f"{cls}: {len(items)} clips chosen, total {sum(i.file_size for _, _, i in items) / 1e6:.0f} MB")
        if args.list:
            for _, _, i in items:
                print(f"   {i.filename}  {i.file_size / 1e6:.1f} MB")
            continue
        d = out / cls
        d.mkdir(exist_ok=True)
        for part, zf, i in items:
            dst = d / Path(i.filename).name
            if dst.exists():
                continue
            with zf.open(i) as src:
                dst.write_bytes(src.read())
            print(f"  {cls}/{dst.name}: {i.file_size / 1e6:.1f} MB")
    print("STAGE 9a DONE" if not args.list else "LIST DONE")


if __name__ == "__main__":
    main()
