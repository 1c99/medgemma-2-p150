"""Device DRAM plan for Gemma-4 26B-A4B checkpoints (MedGemma 2) on one Blackhole p150a.

The plan is computed from a checkpoint's tensor list (name, shape) so it counts what the loader will place, with tile
padding, rather than a hand-written parameter formula.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

CONFIGS = Path(__file__).parent / "configs"
TILE = 32

# Allocatable DRAM of a p150a at tt-metal 18b718f8 (code/scripts/dram_probe.py): 8 banks x 4,272,341,376 B with
# trace_region_size=0; a trace region is carved out of this.
P150_DRAM_BYTES = 8 * 4_272_341_376


class Group(str, Enum):
    EXPERTS = "experts"
    DENSE_MLP = "dense_mlp"
    ATTN_SLIDING = "attn_sliding"
    ATTN_GLOBAL = "attn_global"
    ROUTER = "router"
    NORMS = "norms"
    EMBED = "embed"
    LM_HEAD = "lm_head"
    VISION = "vision"
    VISION_POS = "vision_pos"
    PROJECTOR = "projector"


class Placement(str, Enum):
    HOST = "host"
    BF16 = "bf16"
    BFP8 = "bfp8"
    BFP4 = "bfp4"


# Bytes per element of a 32x32 tile: bf16 2048 B, bfloat8_b 1024 + 64 exponent B, bfloat4_b 512 + 64 B.
BYTES_PER_ELEMENT = {Placement.BF16: 2.0, Placement.BFP8: 1088 / 1024, Placement.BFP4: 576 / 1024, Placement.HOST: 0.0}

_RULES: tuple[tuple[str, Group], ...] = (
    (r"\.experts\.", Group.EXPERTS),
    (r"\.router\.proj\.", Group.ROUTER),
    (r"\.mlp\.(gate|up|down)_proj\.weight$", Group.DENSE_MLP),
    (r"language_model\.layers\.\d+\.self_attn\.\w_proj\.weight$", Group.ATTN_SLIDING),
    (r"embed_tokens\.weight$", Group.EMBED),
    (r"position_embedding_table$", Group.VISION_POS),
    (r"vision_tower\..*(proj|input_proj)(\.linear)?\.weight$", Group.VISION),
    (r"embed_vision\.", Group.PROJECTOR),
)


def classify(name: str) -> Group:
    for pattern, group in _RULES:
        if re.search(pattern, name):
            return group
    return Group.NORMS


def load_tensors(path: Path | None = None) -> dict[str, list[int]]:
    path = path or CONFIGS / "gemma4_26b_a4b_it.tensors.json"
    return {k: v["shape"] for k, v in json.loads(Path(path).read_text()).items()}


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIGS / "gemma4_26b_a4b_it.config.json").read_text())


def global_layers(config: dict) -> set[int]:
    return {i for i, t in enumerate(config["text_config"]["layer_types"]) if t == "full_attention"}


def _tiled_elements(shape: list[int]) -> int:
    if len(shape) < 2:
        return math.prod(shape)
    *batch, rows, cols = shape
    return math.prod(batch) * (-(-rows // TILE) * TILE) * (-(-cols // TILE) * TILE)


@dataclass(frozen=True)
class Inventory:
    """Parameter count and tile-padded element count per group, from one checkpoint's tensor list."""

    params: dict[Group, int]
    tiled: dict[Group, int]

    @property
    def total_params(self) -> int:
        return sum(v for g, v in self.params.items() if g is not Group.LM_HEAD)


def inventory(tensors: dict[str, list[int]], config: dict) -> Inventory:
    glob = global_layers(config)
    params = {g: 0 for g in Group}
    tiled = {g: 0 for g in Group}
    for name, shape in tensors.items():
        group = classify(name)
        if group is Group.ATTN_SLIDING and int(re.search(r"layers\.(\d+)\.", name).group(1)) in glob:
            group = Group.ATTN_GLOBAL
        params[group] += math.prod(shape)
        tiled[group] += _tiled_elements(shape)
        if group is Group.EMBED and config["text_config"].get("tie_word_embeddings", True):
            params[Group.LM_HEAD] += math.prod(shape)
            tiled[Group.LM_HEAD] += _tiled_elements(shape[::-1])
    return Inventory(params, tiled)


@dataclass(frozen=True)
class Profile:
    name: str
    placement: dict[Group, Placement]
    kv: Placement = Placement.BF16
    bounded_sliding: bool = True
    note: str = ""


def _profile(name: str, experts: Placement, rest: Placement, note: str, **kw) -> Profile:
    placement = {g: rest for g in Group}
    placement.update({
        Group.EXPERTS: experts,
        Group.ROUTER: Placement.BF16,
        Group.NORMS: Placement.BF16,
        Group.VISION_POS: Placement.BF16,
        Group.LM_HEAD: Placement.BF16,
        Group.EMBED: Placement.BF16 if rest is Placement.BF16 else Placement.HOST,
    })
    return Profile(name, placement, note=note, **kw)


PROFILES: tuple[Profile, ...] = (
    _profile("bf16", Placement.BF16, Placement.BF16,
             "upstream gemma4 default: every weight bf16, embedding table and lm_head both on device"),
    _profile("bfp8", Placement.BFP8, Placement.BFP8,
             "every matmul weight bfloat8_b; lm_head bf16; embedding lookup on host"),
    _profile("bfp4-experts", Placement.BFP4, Placement.BFP8,
             "routed experts bfloat4_b; attention, dense MLP, vision bfloat8_b; lm_head bf16; embedding on host"),
)


@dataclass(frozen=True)
class Runtime:
    max_seq_len: int = 8192
    batch: int = 1
    sliding_ring: int = 1024 + 128  # window plus one decode tile row of headroom
    activations_bytes: int = 1_000_000_000  # guess; replaced by the measured peak in phase 1
    trace_region_bytes: int = 100_000_000  # medgemma-4b used 70 MB; a 30-layer MoE decode trace is larger (guess)


def kv_bytes(config: dict, profile: Profile, rt: Runtime) -> int:
    t = config["text_config"]
    per_elem = BYTES_PER_ELEMENT[profile.kv]
    total = 0.0
    for kind in t["layer_types"]:
        if kind == "full_attention":
            heads, dim, length = t["num_global_key_value_heads"], t["global_head_dim"], rt.max_seq_len
        else:
            heads, dim = t["num_key_value_heads"], t["head_dim"]
            length = min(rt.sliding_ring, rt.max_seq_len) if profile.bounded_sliding else rt.max_seq_len
        length = -(-length // TILE) * TILE
        total += 2 * rt.batch * heads * length * dim * per_elem  # K and V: k_norm+rope vs v_norm differ
    return int(total)


@dataclass
class Plan:
    profile: Profile
    weights: dict[Group, int]
    kv: int
    runtime: Runtime
    budget: int = P150_DRAM_BYTES
    rows: list[tuple[str, int]] = field(default_factory=list)

    @property
    def weight_bytes(self) -> int:
        return sum(self.weights.values())

    @property
    def total(self) -> int:
        return self.weight_bytes + self.kv + self.runtime.activations_bytes + self.runtime.trace_region_bytes

    @property
    def headroom(self) -> int:
        return self.budget - self.total

    @property
    def fits(self) -> bool:
        return self.headroom > 0


def plan(profile: Profile, inv: Inventory, config: dict, rt: Runtime = Runtime(), budget: int = P150_DRAM_BYTES) -> Plan:
    weights = {g: int(inv.tiled[g] * BYTES_PER_ELEMENT[profile.placement[g]]) for g in Group}
    return Plan(profile, weights, kv_bytes(config, profile, rt), rt, budget)


def first_fit(plans: list[Plan]) -> Plan | None:
    return next((p for p in plans if p.fits), None)


def render(plans: list[Plan], inv: Inventory) -> str:
    gb = lambda b: f"{b / 1e9:6.2f}"  # noqa: E731
    head = "| group | params (M) | " + " | ".join(f"{p.profile.name} GB" for p in plans) + " |"
    lines = [head, "|" + "---|" * (2 + len(plans))]
    for g in Group:
        cells = " | ".join(f"{p.profile.placement[g].value} {gb(p.weights[g])}" for p in plans)
        lines.append(f"| {g.value} | {inv.params[g] / 1e6:,.1f} | {cells} |")
    for label, get in (("weights", lambda p: p.weight_bytes), ("kv cache", lambda p: p.kv),
                       ("activations (budget)", lambda p: p.runtime.activations_bytes),
                       ("trace region (budget)", lambda p: p.runtime.trace_region_bytes),
                       ("total", lambda p: p.total), ("p150a DRAM", lambda p: p.budget),
                       ("headroom", lambda p: p.headroom)):
        lines.append(f"| **{label}** | | " + " | ".join(gb(get(p)) for p in plans) + " |")
    lines.append("| **fits** | | " + " | ".join("yes" if p.fits else "no" for p in plans) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tensors", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--max-seq-len", type=int, default=Runtime.max_seq_len)
    ap.add_argument("--kv", choices=[p.value for p in (Placement.BF16, Placement.BFP8)], default="bf16")
    ap.add_argument("--unbounded-sliding", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    config, tensors = load_config(a.config), load_tensors(a.tensors)
    inv = inventory(tensors, config)
    rt = Runtime(max_seq_len=a.max_seq_len)
    profiles = [Profile(p.name, p.placement, Placement(a.kv), not a.unbounded_sliding, p.note) for p in PROFILES]
    plans = [plan(p, inv, config, rt) for p in profiles]
    chosen = first_fit(plans)
    if a.json:
        print(json.dumps({
            "total_params": inv.total_params,
            "runtime": rt.__dict__,
            "plans": [{"profile": p.profile.name, "kv": p.profile.kv.value, "weights": p.weight_bytes, "kv_bytes": p.kv,
                       "total": p.total, "headroom": p.headroom, "fits": p.fits,
                       "by_group": {g.value: b for g, b in p.weights.items()}} for p in plans],
            "first_fit": chosen.profile.name if chosen else None,
        }, indent=1))
        return
    print(f"parameters: {inv.total_params:,}; max_seq_len {rt.max_seq_len}; kv {a.kv}; "
          f"sliding {'unbounded' if a.unbounded_sliding else f'ring {rt.sliding_ring}'}\n")
    print(render(plans, inv))
    print(f"\nfirst profile that fits: {chosen.profile.name if chosen else 'none'}")


if __name__ == "__main__":
    main()
