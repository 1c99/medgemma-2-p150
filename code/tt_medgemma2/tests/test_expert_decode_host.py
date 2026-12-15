"""The expert decode forward with a fake ttnn and fake upstream modules (no device): after `install`, the experts
decode a `Route` through the package's forward, whose three sparse_matmuls gather only the routed experts
(`indices=`), run the planned grids and K blocks with HiFi2 and fp32 dest accumulation, and whose k-slot output is
weighted by the route and summed into the [1, 1, 1, hidden] MoE output. Dense routing keeps the upstream call."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.memory_plan import load_config
from tt_medgemma2.tt import expert_decode
from tt_medgemma2.tt.expert_decode import Route


FREED = []


class T:
    def __init__(self, *shape, name="", dtype="uint32", layout="tile"):
        self.shape = tuple(shape)
        self.name = name
        self.dtype = dtype
        self.layout = layout

    def device(self):
        return SimpleNamespace(arch=lambda: "blackhole")

    def deallocate(self, force=False):
        FREED.append(self)


def fake_ttnn(log):
    ttnn = ModuleType("ttnn")
    ttnn.ROW_MAJOR_LAYOUT = "row_major"
    ttnn.L1_MEMORY_CONFIG = "l1"
    ttnn.bfloat16, ttnn.uint16 = "bf16", "uint16"
    ttnn.typecast = lambda t, dtype: T(*t.shape, name=f"{t.name}:{dtype}", dtype=dtype, layout=t.layout)
    ttnn.MathFidelity = SimpleNamespace(HiFi2="HiFi2", LoFi="LoFi")
    ttnn.Tile = lambda hw: tuple(hw)
    ttnn.CoreCoord = lambda x, y: (x, y)
    ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(upstream=False, **kw)
    ttnn.init_device_compute_kernel_config = lambda arch, **kw: SimpleNamespace(arch=arch, **kw)

    def sparse_matmul(x, w, **kw):
        log.sparse.append(SimpleNamespace(x=x, w=w, **kw))
        k = kw["indices"].shape[-1]
        lead = (1, k) if kw.get("is_input_a_sparse") else (1, 1, 1, k)
        return T(*lead, x.shape[-2], w.shape[-1], name=f"sparse{len(log.sparse)}")

    def mul(a, b):
        log.mul.append((a, b))
        return T(*a.shape, name="mul")

    def sum_(t, dim, keepdim=False):
        log.sum.append((t, dim))
        return T(*(1 if i == dim else s for i, s in enumerate(t.shape)), name="sum")

    ttnn.sparse_matmul = sparse_matmul
    ttnn.reshape = lambda t, shape, padded=None: T(*shape, name=t.name)
    ttnn.mul = mul
    ttnn.sum = sum_
    ttnn.to_layout = lambda t, layout: T(*t.shape, name=f"{t.name}:{layout}", dtype=t.dtype, layout=layout)
    ttnn.gather = lambda t, dim, index: T(*index.shape, name=f"gather({t.name})")
    return ttnn


@pytest.fixture
def env(monkeypatch):
    log = SimpleNamespace(sparse=[], mul=[], sum=[])
    FREED.clear()
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn(log))
    for name in ("models", "models.demos", "models.demos.gemma4", "models.demos.gemma4.tt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    experts = ModuleType("models.demos.gemma4.tt.experts")

    class Gemma4Experts:
        def __call__(self, hidden_states, routing):
            return "upstream"

    experts.Gemma4Experts = Gemma4Experts
    decode = ModuleType("models.demos.gemma4.tt.experts.decode")
    decode._build_sparse_matmul_config = lambda m, n, in0_block_w=1: SimpleNamespace(upstream=True, n=n)
    ops = ModuleType("models.demos.gemma4.tt.experts.operations")
    ops.apply_geglu = lambda gate, up: T(*gate.shape, name="act")
    ccl = ModuleType("models.demos.gemma4.tt.ccl")
    ccl.ccl_allreduce = lambda *a: pytest.fail("no all-reduce on a 1x1 mesh")
    for mod in (experts, decode, ops, ccl):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return SimpleNamespace(log=log, experts=experts)


def layer(hidden, width, experts=128):
    weights = SimpleNamespace(intermediate_size_per_device=width, gate_proj=T(1, experts, hidden, width),
                              up_proj=T(1, experts, hidden, width), down_proj=T(1, experts, width, hidden))
    config = SimpleNamespace(num_experts=experts, hidden_size=hidden, top_k=8)
    return weights, config


def a_route(k=8):
    return Route(T(1, 1, 1, k, name="ids"), T(1, k, 1, 1, name="w"))


def run(hidden, width, routing=None):
    weights, config = layer(hidden, width)
    return expert_decode.decode_forward(T(1, 1, 1, hidden), routing or a_route(), weights, config,
                                        T(1, 1, 1, 128, name="sparsity"), mesh_config=SimpleNamespace(tp=1))


def sizes():
    t = load_config()["text_config"]
    return t["hidden_size"], t["moe_intermediate_size"]


def test_experts_decode_a_route_through_the_package_and_dense_routing_upstream(env):
    expert_decode.install()
    expert_decode.install()
    hidden, width = sizes()
    weights, config = layer(hidden, width)
    mod = env.experts.Gemma4Experts()
    mod.weights, mod.config, mod.mesh_config, mod.ccl_manager = weights, config, None, None
    mod.prefill_sparsity = T(1, 1, 1, 128, name="ones")
    assert mod(T(1, 1, 32, hidden), T(1, 1, 32, 128)) == "upstream"
    r = a_route()
    out = mod(T(1, 1, 1, hidden), r)
    assert out.shape == (1, 1, 1, hidden)
    assert len(env.log.sparse) == 3 and all(c.sparsity.name == "ones" for c in env.log.sparse)
    assert r.indices in FREED and r.weights in FREED and out not in FREED


def test_decode_returns_one_hidden_row(env):
    hidden, width = sizes()
    assert run(hidden, width).shape == (1, 1, 1, hidden)


def test_every_expert_matmul_gathers_only_the_routed_experts(env):
    r = a_route()
    run(*sizes(), routing=r)
    assert len(env.log.sparse) == 3
    for c in env.log.sparse:
        assert c.indices is r.indices and "nnz" not in vars(c)


def test_the_route_weights_the_k_down_outputs_before_one_sum_over_the_slots(env):
    r = a_route()
    hidden, width = sizes()
    run(hidden, width, routing=r)
    down = env.log.sparse[2]
    assert down.x.name == "act" and down.x.shape == (1, 8, 1, width) and down.is_input_a_sparse
    (product, w), = [m for m in env.log.mul if m[1] is r.weights]
    assert product.name == "sparse3" and product.shape == (1, 8, 1, hidden)
    (summed, dim), = env.log.sum
    assert summed.name == "mul" and dim == 1


def test_every_expert_matmul_accumulates_in_fp32_at_hifi2(env):
    run(*sizes())
    for c in env.log.sparse:
        ckc = c.compute_kernel_config
        assert ckc.fp32_dest_acc_en and ckc.packer_l1_acc and ckc.math_fidelity == "HiFi2"


def test_gate_and_up_run_on_11x2_cores_in_one_k_block(env):
    hidden, width = sizes()
    run(hidden, width)
    for c in env.log.sparse[:2]:
        pc = c.program_config
        assert not c.is_input_a_sparse
        assert pc.compute_with_storage_grid_size == (11, 2) and pc.in0_block_w == hidden // 32
        assert pc.per_core_N == pc.out_block_w == width // 32 // 22 and pc.per_core_M == 1 and pc.mcast_in0


def test_down_runs_on_11x8_cores_with_11_k_tiles_per_block(env):
    hidden, width = sizes()
    run(hidden, width)
    down = env.log.sparse[2]
    assert down.program_config.compute_with_storage_grid_size == (11, 8) and down.program_config.in0_block_w == 11
    assert down.program_config.per_core_N == hidden // 32 // 88


def test_a_shape_the_plan_does_not_tile_gets_the_upstream_config(env):
    run(64, 32)
    assert all(c.program_config.upstream for c in env.log.sparse)


def test_route_scales_each_slot_by_its_experts_scale_and_lists_ids_row_major(env):
    r = expert_decode.route(T(1, 1, 1, 8, name="ids"), T(1, 1, 1, 8, name="w"), T(1, 1, 1, 128, name="pes"))
    assert r.indices.name == "ids:uint16:row_major" and r.indices.shape == (1, 1, 1, 8)
    assert r.weights.shape == (1, 8, 1, 1)
    (w, scale), = env.log.mul
    assert w.name == "w" and scale.name == "gather(pes)" and scale.shape == (1, 1, 1, 8)


def test_route_without_per_expert_scale_keeps_the_weights(env):
    r = expert_decode.route(T(1, 1, 1, 8, name="ids"), T(1, 1, 1, 8, name="w"))
    assert not env.log.mul and r.weights.name == "w" and r.weights.shape == (1, 8, 1, 1)


def test_route_frees_each_input_a_conversion_replaces(env):
    ids, w = T(1, 1, 1, 8, name="ids"), T(1, 1, 1, 8, name="w")
    r = expert_decode.route(ids, w, T(1, 1, 1, 128, name="pes"))
    assert ids in FREED and w in FREED
    assert r.indices not in FREED and r.indices.layout == "row_major" and r.indices.dtype == "uint16"


def test_route_keeps_uint16_row_major_ids_as_they_are(env):
    ids = T(1, 1, 1, 8, name="ids", dtype="uint16", layout="row_major")
    r = expert_decode.route(ids, T(1, 1, 1, 8, name="w"))
    assert r.indices is ids and not FREED
