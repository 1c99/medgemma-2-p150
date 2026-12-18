"""The package router with a fake ttnn (no device): its projection runs HiFi4 with fp32 dest accumulation into fp32
scores, and for one token on 4 cores with 44 K tiles per block; prefill rows keep the default program config. One
token returns a `Route`: top k of the fp32 scores weighted by a softmax over those k, normed width-sharded when the
layer hands it a sharded residual; prefill rows return the dense scattered weights of softmax, top-k and renormalize."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.tt import router
from tt_medgemma2.tt.expert_decode import Route


class T:
    def __init__(self, *shape, name="", sharded=False):
        self.shape = tuple(shape)
        self.dtype, self.layout = "uint32", "tile"
        self.name, self.sharded = name, sharded

    def is_sharded(self):
        return self.sharded

    def memory_config(self):
        return "memcfg" if self.sharded else "dram"

    def device(self):
        return SimpleNamespace(arch=lambda: "blackhole")

    def deallocate(self, force=False):
        pass


@pytest.fixture
def linear_calls(monkeypatch):
    calls = []
    ttnn = ModuleType("ttnn")
    ttnn.MathFidelity = SimpleNamespace(HiFi4="HiFi4")
    ttnn.float32, ttnn.bfloat16, ttnn.uint16 = "fp32", "bf16", "uint16"
    ttnn.CoreCoord = lambda x, y: (x, y)
    ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(**kw)
    ttnn.init_device_compute_kernel_config = lambda arch, **kw: SimpleNamespace(**kw)
    ttnn.mul = lambda a, b: a
    ttnn.div = lambda a, b: a
    ttnn.linear = lambda x, w, **kw: calls.append(kw) or T(*x.shape[:-1], w.shape[-1], name="scores")
    ttnn.DRAM_MEMORY_CONFIG = "dram"
    ttnn.softmax = lambda t, **kw: calls.append(("softmax", t.name)) or T(*t.shape, name=f"softmax({t.name})")
    ttnn.topk = lambda t, k, dim: (calls.append(("topk", t.name)) or T(*t.shape[:-1], k, name=f"top({t.name})"),
                                   T(*t.shape[:-1], k, name="ids"))
    ttnn.rms_norm = lambda t, epsilon, program_config: calls.append(("sharded_norm", program_config)) or T(
        *t.shape, sharded=True)
    ttnn.sharded_to_interleaved = lambda t, memcfg: T(*t.shape)
    ttnn.sum = lambda t, dim, keepdim: T(*t.shape[:-1], 1)
    ttnn.typecast = lambda t, dtype: t
    ttnn.zeros_like = lambda t: t
    ttnn.scatter = lambda t, dim, index, src: T(*t.shape)
    ttnn.ROW_MAJOR_LAYOUT = "row_major"
    ttnn.to_layout = lambda t, layout: t
    ttnn.reshape = lambda t, shape: T(*shape)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    return calls


class Norm:
    eps, _sharded_cfg, _sharded_dim = 1e-6, None, None

    def __init__(self, calls, memcfg="memcfg"):
        self.calls, self.memcfg = calls, memcfg

    def forward(self, x):
        self.calls.append(("plain_norm",))
        return x

    def _build_sharded_cfg(self, dim):
        return None if self.memcfg is None else (self.memcfg, f"pc{dim}")


def route(rows, calls=None, sharded=False, norm_memcfg="memcfg"):
    me = SimpleNamespace(norm=Norm(calls if calls is not None else [], norm_memcfg), scale=1.0, scalar_root_size=1.0, top_k=8,
                         proj_weight=T(1, 1, 2816, 128), per_expert_scale=None)
    return router.precise_call(me, T(1, 1, rows, 2816, sharded=sharded))


def linear_kwargs(calls):
    return [c for c in calls if isinstance(c, dict)]


def test_one_token_runs_4_cores_with_44_k_tiles_per_block(linear_calls):
    route(1)
    (kw,) = linear_kwargs(linear_calls)
    pc, ckc = kw["program_config"], kw["compute_kernel_config"]
    assert pc.compute_with_storage_grid_size == (4, 1) and pc.in0_block_w == 44 and pc.per_core_N == 1
    assert ckc.fp32_dest_acc_en and ckc.math_fidelity == "HiFi4" and kw["dtype"] == "fp32"


def test_prefill_rows_keep_the_default_program_config(linear_calls):
    route(64)
    (kw,) = linear_kwargs(linear_calls)
    assert "program_config" not in kw and kw["compute_kernel_config"].fp32_dest_acc_en


def test_one_token_returns_its_top_k_route(linear_calls):
    r = route(1)
    assert isinstance(r, Route) and r.indices.shape == (1, 1, 1, 8) and r.weights.shape == (1, 8, 1, 1)


def test_prefill_rows_return_dense_weights_over_every_expert(linear_calls):
    dense = route(64)
    assert not isinstance(dense, Route) and dense.shape == (1, 1, 64, 128)


def test_one_token_takes_the_top_k_scores_and_a_softmax_over_them(linear_calls):
    route(1)
    assert ("topk", "scores") in linear_calls and ("softmax", "top(scores)") in linear_calls


def test_prefill_rows_rank_softmax_probabilities(linear_calls):
    route(64)
    assert ("softmax", "scores") in linear_calls and ("topk", "softmax(scores)") in linear_calls


def test_a_sharded_residual_is_normed_sharded_with_the_norms_own_config(linear_calls):
    route(1, linear_calls, sharded=True)
    assert ("sharded_norm", "pc2816") in linear_calls and ("plain_norm",) not in linear_calls
    linear_calls.clear()
    route(1, linear_calls)
    assert ("plain_norm",) in linear_calls


@pytest.mark.parametrize("norm_memcfg", [None, "other_memcfg"])
def test_a_router_norm_without_the_residuals_shard_layout_norms_an_interleaved_copy(linear_calls, norm_memcfg):
    route(1, linear_calls, sharded=True, norm_memcfg=norm_memcfg)
    assert ("plain_norm",) in linear_calls and not any(c[0] == "sharded_norm" for c in linear_calls
                                                         if isinstance(c, tuple))


def test_accurate_sharded_router_norm_passes_the_rows_compute_config(linear_calls, monkeypatch):
    from tt_medgemma2.tt import accurate

    ttnn = sys.modules["ttnn"]
    monkeypatch.setattr(ttnn, "rms_norm", lambda t, epsilon, program_config, **kw: linear_calls.append(
        ("sharded_norm", program_config, kw)) or T(*t.shape, sharded=True))
    monkeypatch.setattr(accurate, "norm_kwargs", lambda x: {"compute_kernel_config": "hifi4_fp32"})
    route(1, linear_calls, sharded=True)
    assert ("sharded_norm", "pc2816", {"compute_kernel_config": "hifi4_fp32"}) in linear_calls
