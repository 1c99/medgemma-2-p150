"""Fill the ttnn weight cache for the first N decoder layers (plus embedding, lm_head, norm), then exit.

  flock ~/.p150.lock python code/scripts/build_cache.py --source gemma4 --layers 10

The cold conversion is slow, so the cache is filled a few layers per locked job; layers already cached are skipped.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gemma4")
    ap.add_argument("--profile", default="bfp8")
    ap.add_argument("--layers", type=int, required=True)
    a = ap.parse_args()

    import ttnn

    from run_text_stages import DATA
    from tt_medgemma2.tt.model import build, cache_dir, cached_layers, model_dir_for, open_p150, weights_key

    model_dir = model_dir_for(a.source)
    root = DATA / "tt_cache" / a.source
    key = weights_key(model_dir, a.source)
    before = cached_layers(cache_dir(root, key, a.profile), key, a.profile)
    mesh = open_p150()
    try:
        t = time.perf_counter()
        build(mesh, model_dir, root, a.profile, num_layers=a.layers)
        ttnn.synchronize_device(mesh)
        seconds = time.perf_counter() - t
    finally:
        ttnn.close_mesh_device(mesh)
    print(json.dumps({"layers": a.layers, "cached_before": before, "seconds": round(seconds, 1),
                      "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}))


if __name__ == "__main__":
    main()
