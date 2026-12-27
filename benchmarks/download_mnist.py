"""Download and verify official MNIST IDX files from Google Cloud CVDF mirror."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def main() -> None:
    out_dir = Path("datasets/mnist")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_md5 in FILES.items():
        target = out_dir / name
        if not target.is_file():
            url = BASE_URL + name
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, target)
        raw = target.read_bytes()
        actual_md5 = hashlib.md5(raw).hexdigest()
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        ok = actual_md5 == expected_md5
        print(
            f"  {name}: {len(raw):,} bytes | md5={actual_md5} "
            f"({'OK' if ok else 'MISMATCH'}) | sha256={actual_sha256[:16]}..."
        )
        if not ok:
            target.unlink(missing_ok=True)
            raise SystemExit(f"Checksum mismatch for {name}!")


if __name__ == "__main__":
    main()
