"""Download a pinned snapshot with parallel HTTP range requests and check every LFS file's sha256.

  python code/scripts/fetch_parallel.py gemma4

The xet path of huggingface_hub reached about 1 MB/s on this link while a single plain HTTPS stream reached 18 MB/s,
so large files are fetched in 256 MB ranges by several curl processes into a preallocated file. Files that already
exist with the right size and sha256 are kept. Writes snapshot.json last, so its presence means a complete snapshot.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_medgemma2 import SOURCES  # noqa: E402

RANGE = 256 << 20
WORKERS = 8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, token: str, dest: Path, size: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    with part.open("ab") as f:
        f.truncate(size)

    def one(start: int) -> None:
        end = min(start + RANGE, size) - 1
        for _ in range(5):
            data = subprocess.run(["curl", "-sfL", "--max-time", "600", "-H", f"Authorization: Bearer {token}",
                                   "-r", f"{start}-{end}", url], capture_output=True).stdout
            if len(data) == end - start + 1:
                with part.open("r+b") as f:
                    f.seek(start)
                    f.write(data)
                return
        raise RuntimeError(f"range {start}-{end} of {url} failed")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, range(0, size, RANGE)))
    part.rename(dest)


def main() -> None:
    from huggingface_hub import HfApi

    source = sys.argv[1]
    repo, rev = SOURCES[source]
    data = Path(os.environ.get("MEDGEMMA2_DATA", Path.home() / "data" / "medgemma-2-p150"))
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    rev = info.sha
    out = data / "hf" / source / rev
    out.mkdir(parents=True, exist_ok=True)
    token = (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()
    for s in info.siblings:
        dest = out / s.rfilename
        dest.parent.mkdir(parents=True, exist_ok=True)
        want = s.lfs.sha256 if s.lfs else None
        if dest.is_file() and dest.stat().st_size == s.size and (want is None or sha256(dest) == want):
            print("kept", s.rfilename, flush=True)
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{s.rfilename}"
        fetch(url, token, dest, s.size)
        if want is not None and sha256(dest) != want:
            dest.unlink()
            raise RuntimeError(f"sha256 mismatch for {s.rfilename}")
        print("fetched", s.rfilename, s.size, flush=True)
    (out.parent / "snapshot.json").write_text(json.dumps({"repo": repo, "revision": rev, "path": str(out)}, indent=1))
    print("DL_DONE", rev, flush=True)


if __name__ == "__main__":
    main()
