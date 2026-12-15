"""Write {tensor name: {dtype, shape}} for a safetensors checkpoint by reading only the shard headers.

  python code/scripts/snapshot_tensor_shapes.py --repo google/gemma-4-26B-A4B-it --revision <sha> --out x.tensors.json
  python code/scripts/snapshot_tensor_shapes.py --local <snapshot dir> --out x.tensors.json

--repo reads each header with two HTTP range requests (no weights are downloaded) and so needs read access to the repo.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import urllib.request
from pathlib import Path


def _header_bytes(read) -> dict:
    n = struct.unpack("<Q", read(0, 7))[0]
    header = json.loads(read(8, 7 + n))
    header.pop("__metadata__", None)
    return {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in header.items()}


def remote(repo: str, revision: str, filename: str, token: str) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"

    def read(start: int, end: int) -> bytes:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "Range": f"bytes={start}-{end}"})
        return urllib.request.urlopen(req).read()

    return _header_bytes(read)


def local(path: Path) -> dict:
    with open(path, "rb") as f:
        def read(start: int, end: int) -> bytes:
            f.seek(start)
            return f.read(end - start + 1)

        return _header_bytes(read)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo")
    src.add_argument("--local", type=Path)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out: dict = {}
    if a.local:
        for shard in sorted(a.local.glob("*.safetensors")):
            out |= local(shard)
    else:
        token = Path(os.environ.get("HF_TOKEN_PATH", Path.home() / ".cache/huggingface/token")).read_text().strip()
        req = urllib.request.Request(f"https://huggingface.co/{a.repo}/resolve/{a.revision}/model.safetensors.index.json",
                                     headers={"Authorization": f"Bearer {token}"})
        shards = sorted(set(json.loads(urllib.request.urlopen(req).read())["weight_map"].values()))
        for shard in shards:
            out |= remote(a.repo, a.revision, shard, token)
    a.out.write_text(json.dumps(dict(sorted(out.items())), separators=(",", ":")))
    print(f"{len(out)} tensors -> {a.out}")


if __name__ == "__main__":
    main()
