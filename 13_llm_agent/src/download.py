"""Download the Building Data Genome Project 2 files into data/raw/.

Streams each file to disk (the electricity table alone is ~175 MB) and skips
files that are already complete, so an interrupted run can simply be repeated.
"""

from __future__ import annotations

import sys

import requests

import config


def remote_size(url: str) -> int | None:
    """Return the Content-Length of a URL, or None if the server omits it."""
    resp = requests.head(url, allow_redirects=True, timeout=30)
    resp.raise_for_status()
    size = resp.headers.get("Content-Length")
    return int(size) if size else None


def download(url: str, dest) -> None:
    """Stream a URL to dest through a .part file, renamed only when complete."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for block in resp.iter_content(chunk_size=1 << 20):
                fh.write(block)
    tmp.replace(dest)


def main() -> int:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, path in config.BDG2_FILES.items():
        url = f"{config.BDG2_BASE_URL}/{path}"
        dest = config.RAW_DIR / name
        expected = remote_size(url)
        if dest.exists() and expected is not None and dest.stat().st_size == expected:
            print(f"skip  {name} (already complete)")
            continue
        print(f"get   {name} ({(expected or 0) / 1e6:.1f} MB)", flush=True)
        download(url, dest)
        # A Git LFS pointer is ~130 bytes of text; catching it here avoids a
        # confusing parse error later if the LFS endpoint ever stops serving.
        if dest.stat().st_size < 1000:
            print(f"ERROR {name} looks like an LFS pointer, not data", file=sys.stderr)
            return 1
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
