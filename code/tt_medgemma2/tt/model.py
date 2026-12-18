"""Build the tt-metal 18b718f8 `models/demos/gemma4` text model on one p150 (1x1 mesh) from a lazy state dict.

Upstream code is used unchanged except for nine things done here (`install_overlay`, `PROFILES`):
- `substate` in the gemma4 modules is swapped for the lazy-aware one, so each weight is read from its shard only when
  its module is built (`lazy_state.py`);
- the per-module dtypes come from `PROFILES` instead of `precision_overrides.json`, which has no 26B-A4B 1x1 entry;
- the cache-filename suffix knows bfloat4_b ("bfp4"), so the bfp4-experts profile caches like the others;
- the MoE prefill runs as batched matmuls over 512-token chunks (`moe_prefill.py`) instead of the upstream
  32-token sparse_matmul chunks: same outputs to the gate precision, 0.8 s instead of 22.9 s for a 298-token prompt;
- the MoE router computes its scores, softmax and top-k in fp32 with HiFi4 and fp32 accumulation (`router.py`);
- the expert decode runs on the 8 routed experts only (indexed sparse_matmuls, compact outputs), on more cores, with
  deeper K blocks and fp32 accumulation (`expert_decode.py`);
- the one-token o_proj and shared-MLP matmuls run planned program configs with fp32 accumulation (`dense_decode.py`);
- the one-token decoder layer keeps its residual stream width-sharded between the norms (`layer_decode.py`);
- the `accurate` profile (device row bfp8) runs the one-token RMSNorms, the decode per-head norms, the LM head and
  decode SDPA at HiFi4 with fp32 accumulation where upstream leaves the op default (`accurate.py` ROWS).

A build writes the ttnn tensor cache (bfp8: about 30 GB in all) for the layers it constructs, then a marker with the
layer count and every cache file. Later builds check the marker and hand out placeholders for the cached layers, except
for the host weights. The cache can so be filled a few layers per run (`--layers 8`, then 16, ...).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

PROFILES: dict[str, dict[str, str]] = {
    # Every matmul weight bfloat8_b; router and lm_head weights stay bf16 (expert choice and 262k-way argmax).
    "bfp8": {"shared_mlp": "bfp8", "attention": "bfp8", "experts": "bfp8", "router": "bf16", "lm_head": "bf16",
             "embedding": "bf16"},
    # Experts (22.8 B of the 25.8 B parameters) in bfloat4_b: half the expert bytes read per decoded token.
    "bfp4-experts": {"shared_mlp": "bfp8", "attention": "bfp8", "experts": "bfp4", "router": "bf16",
                     "lm_head": "bf16", "embedding": "bf16"},
}
MARKER = "complete.json"
_GEMMA4_MODULES = ("model", "layer", "moe", "router")
_LAYER_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def cache_dir(root: Path, revision: str, profile: str) -> Path:
    return Path(root) / revision / profile


def cached_layers(path: Path, revision: str, profile: str) -> int:
    """How many leading decoder layers (plus embedding, lm_head and final norm) the cache at `path` holds in full for
    this build; 0 when there is no marker, it is for another build, or any recorded file is gone."""
    marker = Path(path) / MARKER
    if not marker.is_file():
        return 0
    meta = json.loads(marker.read_text())
    if meta.get("revision") != revision or meta.get("profile") != profile:
        return 0
    if not all((Path(path) / f).is_file() for f in meta["files"]):
        return 0
    return int(meta["layers"])


def mark_complete(path: Path, revision: str, profile: str, layers: int) -> None:
    files = sorted(p.relative_to(path).as_posix() for p in Path(path).rglob("*.tensorbin"))
    marker = {"revision": revision, "profile": profile, "layers": layers, "files": files}
    (Path(path) / MARKER).write_text(json.dumps(marker))


def cached_key(layers: int):
    """Predicate for LazyStateDict: True for checkpoint keys whose tensors the cache already holds."""

    def cached(key: str) -> bool:
        m = _LAYER_KEY.match(key)
        return layers > 0 and (m is None or int(m.group(1)) < layers)

    return cached


def install_overlay() -> None:
    """The lazy-aware `substate` in the gemma4 modules, and a cache-file suffix for bfloat4_b, which the upstream
    `dtype_to_str` (cache filenames) does not know."""
    import importlib

    import ttnn
    import models.demos.gemma4.tt.precision as precision

    from .lazy_state import substate

    for name in _GEMMA4_MODULES:
        importlib.import_module(f"models.demos.gemma4.tt.{name}").substate = substate
    upstream = getattr(precision.dtype_to_str, "__wrapped__", precision.dtype_to_str)

    def dtype_to_str(dtype):
        return "bfp4" if dtype == ttnn.bfloat4_b else upstream(dtype)

    dtype_to_str.__wrapped__ = upstream
    precision.dtype_to_str = dtype_to_str


def dtypes() -> dict:
    import ttnn

    return {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "fp32": ttnn.float32}


def weights_key(model_dir: Path, source: str) -> str:
    """The tensor cache key of a weights directory: its resolved revision when the directory records one (a
    `snapshot.json` beside it naming this directory, or a Hugging Face hub `snapshots/<commit>` path), else
    `local-<hash>` of the source name, config.json and the shard index (or the shard sizes). A key never comes from a
    directory name alone, so two checkpoints in same-named directories cannot share a cache."""
    model_dir = Path(model_dir)
    snap = model_dir.parent / "snapshot.json"
    if snap.is_file():
        rev = json.loads(snap.read_text()).get("revision")
        if rev and rev == model_dir.name:
            return rev
    if model_dir.parent.name == "snapshots" and _COMMIT.fullmatch(model_dir.name):
        return model_dir.name
    h = hashlib.sha256(source.encode() + b"\0" + (model_dir / "config.json").read_bytes() + b"\0")
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        h.update(index.read_bytes())
    else:
        h.update(json.dumps(sorted((f.name, f.stat().st_size) for f in model_dir.glob("*.safetensors"))).encode())
    return f"local-{h.hexdigest()[:16]}"


def build(mesh_device, model_dir: Path, cache_root: Path, profile: str = "bfp8", max_seq_len: int = 4096,
          num_layers: int | None = None, paged_block_size: int | None = 64, source: str = ""):
    """Returns (model, model_args, kv_cache, page_table or None, warm). `source` (the weights repo) keys the cache of
    weights that record no revision (`weights_key`)."""
    import torch
    import ttnn
    from models.demos.gemma4.config import MeshConfig, ModeConfig
    from models.demos.gemma4.tt.model import Gemma4Model
    from models.demos.gemma4.tt.model_config import Gemma4ModelArgs
    from models.demos.gemma4.tt.precision import Gemma4Precision
    from models.tt_transformers.tt.common import PagedAttentionConfig

    from ..reference.streaming import Checkpoint
    from . import accurate, dense_decode, expert_decode, layer_decode, moe_prefill, router
    from .lazy_state import LazyStateDict

    install_overlay()
    moe_prefill.install()
    router.install()
    expert_decode.install()
    dense_decode.install()
    layer_decode.install()
    accurate.install(profile)
    hf_config = Gemma4ModelArgs.load_hf_config(str(model_dir))
    args = Gemma4ModelArgs.from_hf_config(hf_config)
    args._hf_text_config = getattr(hf_config, "text_config", hf_config)
    args.max_seq_len = max_seq_len
    if num_layers is not None:
        args.num_hidden_layers = num_layers

    revision = weights_key(model_dir, source)
    path = cache_dir(cache_root, revision, profile)
    path.mkdir(parents=True, exist_ok=True)
    n_layers = num_layers or args.num_hidden_layers
    have = cached_layers(path, revision, profile)
    state = LazyStateDict(Checkpoint(model_dir), placeholders=cached_key(have))

    paged = None
    if paged_block_size:
        paged = PagedAttentionConfig(block_size=paged_block_size, max_num_blocks=max_seq_len // paged_block_size)
    precision = Gemma4Precision({k: dtypes()[v] for k, v in PROFILES[profile].items()})
    model = Gemma4Model(
        mesh_device=mesh_device,
        hf_config=args,
        state_dict=state,
        ccl_manager=None,
        dtype=ttnn.bfloat16,
        tensor_cache_path=str(path),
        mesh_config=MeshConfig((1, 1), decode=ModeConfig(tp=1)),
        max_seq_len=max_seq_len,
        max_local_batch_size=1,
        num_layers=num_layers,
        paged_attention_config=paged,
        create_kv_cache=True,
        precision=precision,
    )
    if n_layers > have:
        mark_complete(path, revision, profile, n_layers)

    page_table = None
    if paged is not None:
        table = torch.arange(paged.max_num_blocks, dtype=torch.int32).reshape(1, paged.max_num_blocks)
        page_table = ttnn.from_torch(table, device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.int32)
    return model, args, model.tt_kv_cache, page_table, have >= n_layers


def open_p150(trace_region_size: int = 0):
    import ttnn

    kwargs = {"mesh_shape": ttnn.MeshShape(1, 1)}
    if trace_region_size:
        kwargs["trace_region_size"] = trace_region_size
    return ttnn.open_mesh_device(**kwargs)


def model_dir_for(source: str, data: Path | None = None) -> Path:
    data = Path(data or os.environ.get("MEDGEMMA2_DATA", Path.home() / "data" / "medgemma-2-p150"))
    snap = json.loads((data / "hf" / source / "snapshot.json").read_text())
    return data / "hf" / source / snap["revision"]
