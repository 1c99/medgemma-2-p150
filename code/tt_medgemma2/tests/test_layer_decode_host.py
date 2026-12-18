"""The one-token decoder layer with a fake ttnn and fake upstream modules (no device): after `install`, a decode call
of a MoE layer shards its input once, runs all seven norms on sharded tensors with the norm's own program config,
adds the residuals sharded, hands the router the sharded residual, and converts back to interleaved only for the
attention, shared-MLP and expert inputs and the layer output; prefill and a norm without a sharded config take the
upstream call."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.tt import accurate, layer_decode

MEMCFG = "width_sharded_11x8"


class T:
    def __init__(self, name, rows=1, sharded=False):
        self.name, self.shape, self.sharded = name, (1, 1, rows, 2816), sharded

    def is_sharded(self):
        return self.sharded

    def deallocate(self, force=False):
        pass


def fake_ttnn(log):
    ttnn = ModuleType("ttnn")
    ttnn.DRAM_MEMORY_CONFIG = "dram"

    def rms_norm(x, weight, epsilon, program_config, **kw):
        assert x.sharded, f"norm of interleaved {x.name}"
        log.append(("norm", weight))
        if kw:
            log.append(("norm_kw", weight, kw))
        return T(f"norm({weight})", sharded=True)

    def to_memory_config(x, memcfg):
        assert not x.sharded and memcfg == MEMCFG
        log.append(("shard", x.name))
        return T(x.name, sharded=True)

    def sharded_to_interleaved(x, memcfg):
        assert x.sharded and memcfg == "dram"
        log.append(("interleave", x.name))
        return T(x.name)

    def add(a, b, memory_config):
        assert a.sharded and b.sharded and memory_config == MEMCFG
        log.append(("add", a.name, b.name))
        return T(f"({a.name}+{b.name})", sharded=True)

    ttnn.rms_norm, ttnn.to_memory_config, ttnn.sharded_to_interleaved, ttnn.add = (
        rms_norm, to_memory_config, sharded_to_interleaved, add)
    ttnn.mul = lambda x, s: log.append(("scale", s)) or T(x.name)
    return ttnn


class Norm:
    def __init__(self, name, cfg=(MEMCFG, "pc")):
        self.tt_weight, self.eps, self.with_scale, self.is_distributed = name, 1e-6, True, False
        self._sharded_cfg, self._sharded_dim, self.cfg = None, None, cfg

    def _build_sharded_cfg(self, dim):
        return self.cfg


@pytest.fixture
def env(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn(log))
    for name in ("models", "models.demos", "models.demos.gemma4", "models.demos.gemma4.tt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    mod = ModuleType("models.demos.gemma4.tt.layer")

    class Gemma4DecoderLayer:
        def __call__(self, hidden_states, rope_mats, position_idx, page_table, kv_cache, is_decode, **kw):
            log.append(("upstream", is_decode))
            return "upstream"

    mod.Gemma4DecoderLayer = Gemma4DecoderLayer
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    layer_decode.install()
    layer_decode.install()
    return SimpleNamespace(log=log, cls=Gemma4DecoderLayer)


def a_layer(cls, log, moe=True, scalar=0.5):
    layer = cls()
    for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
              "post_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_2"):
        setattr(layer, n, Norm(n))
    layer.enable_moe_block, layer.layer_scalar = moe, scalar

    def call(name):
        def f(x, *a, **k):
            assert not x.sharded, f"{name} reads a sharded tensor"
            log.append((name, x.name))
            return T(name)
        return f

    layer.self_attn, layer.shared_mlp = call("attn"), call("mlp")

    class MoE:
        router = SimpleNamespace(norm=Norm("router_norm"))

        def __call__(self, router_in, expert_in):
            assert router_in.sharded
            log.append(("router", router_in.name))
            return call("experts")(expert_in)

    layer.moe = MoE()
    return layer


def decode(layer, rows=1):
    return layer(T("x", rows=rows), "rope", "pos", "pt", "kv", True)


def test_moe_layer_shards_once_and_interleaves_only_where_a_matmul_reads(env):
    out = decode(a_layer(env.cls, env.log))
    assert out.name == "((x+norm(post_attention_layernorm))+norm(post_feedforward_layernorm))" and not out.sharded
    ops = [e[0] for e in env.log]
    assert ops.count("norm") == 7 and ops.count("add") == 3
    assert [e[1] for e in env.log if e[0] == "shard"] == ["x", "attn", "mlp", "experts"]
    assert [e[1] for e in env.log if e[0] == "interleave"] == [
        "norm(input_layernorm)", "norm(pre_feedforward_layernorm)", "norm(pre_feedforward_layernorm_2)",
        "((x+norm(post_attention_layernorm))+norm(post_feedforward_layernorm))"]
    assert ("router", "(x+norm(post_attention_layernorm))") in env.log
    assert ("experts", "norm(pre_feedforward_layernorm_2)") in env.log
    assert ("add", "norm(post_feedforward_layernorm_1)", "norm(post_feedforward_layernorm_2)") in env.log
    assert env.log[-1] == ("scale", 0.5)


def test_layer_without_moe_adds_the_normed_mlp_output_to_the_residual(env):
    out = decode(a_layer(env.cls, env.log, moe=False, scalar=1.0))
    assert out.name == "((x+norm(post_attention_layernorm))+norm(post_feedforward_layernorm))"
    assert [e[1] for e in env.log if e[0] == "norm"] == [
        "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
    assert not any(e[0] == "scale" for e in env.log)


def test_prefill_rows_take_the_upstream_call(env):
    assert decode(a_layer(env.cls, env.log), rows=32) == "upstream"
    assert env.log == [("upstream", True)]


def test_a_norm_without_a_sharded_config_takes_the_upstream_call(env):
    layer = a_layer(env.cls, env.log)
    layer.post_feedforward_layernorm_2 = Norm("post_feedforward_layernorm_2", cfg=None)
    assert decode(layer) == "upstream"


def test_a_router_norm_with_another_shard_layout_takes_the_upstream_call(env):
    layer = a_layer(env.cls, env.log)
    layer.moe.router = SimpleNamespace(norm=Norm("router_norm", cfg=("width_sharded_8x8", "pc")))
    assert decode(layer) == "upstream"


def test_a_router_replaced_by_a_plain_callable_keeps_the_sharded_path(env):
    layer = a_layer(env.cls, env.log)
    layer.moe.router = lambda x: x
    assert decode(layer) != "upstream"


def test_fast_norms_pass_no_compute_config(env):
    decode(a_layer(env.cls, env.log))
    assert not any(e[0] == "norm_kw" for e in env.log)


def test_accurate_norms_pass_the_rows_compute_config(env, monkeypatch):
    monkeypatch.setattr(accurate, "norm_kwargs", lambda x: {"compute_kernel_config": "hifi4_fp32"})
    decode(a_layer(env.cls, env.log))
    kws = [e for e in env.log if e[0] == "norm_kw"]
    assert len(kws) == 7 and all(e[2] == {"compute_kernel_config": "hifi4_fp32"} for e in kws)
