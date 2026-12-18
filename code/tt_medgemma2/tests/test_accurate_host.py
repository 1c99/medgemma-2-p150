"""The accurate profile's compute-kernel row with a fake ttnn and fake upstream modules (no device): after
`install("bfp8")` the one-token RMSNorms, the LM head, decode SDPA and the dense attention / shared-MLP matmuls get
HiFi4 with fp32 accumulation where the caller passes no compute config, a caller's own config is kept, the decode
per-head norms keep upstream's choice (head_norm is off), and `install("bfp4-experts")` (fast) leaves every call as
upstream makes it."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.api import PROFILES
from tt_medgemma2.tt import accurate
from tt_medgemma2.tt.model import PROFILES as DEVICE_ROWS


class T:
    shape = (1, 1, 64, 2816)  # a prefill activation: no dense_decode plan

    def device(self):
        return SimpleNamespace(arch=lambda: "blackhole")


class W:
    shape = (2816, 4096)


@pytest.fixture
def env(monkeypatch):
    calls = []
    ttnn = ModuleType("ttnn")
    ttnn.MathFidelity = SimpleNamespace(HiFi4="HiFi4")
    ttnn.init_device_compute_kernel_config = lambda arch, **kw: SimpleNamespace(arch=arch, **kw)
    ttnn.rms_norm = lambda x, *a, **kw: calls.append(("rms_norm", kw)) or "normed"
    ttnn.linear = lambda x, w, *a, **kw: calls.append(("linear", kw)) or "logits"
    ttnn.transformer = SimpleNamespace(
        scaled_dot_product_attention_decode=lambda q, *a, **kw: calls.append(("sdpa", kw)) or "attn",
        paged_scaled_dot_product_attention_decode=lambda q, *a, **kw: calls.append(("paged_sdpa", kw)) or "attn")
    ttnn.TILE_SIZE = 32
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    mods = {}
    for name in ("models", "models.demos", "models.demos.gemma4", "models.demos.gemma4.tt",
                 "models.demos.gemma4.tt.rms_norm", "models.demos.gemma4.tt.model",
                 "models.demos.gemma4.tt.attention", "models.demos.gemma4.tt.attention.decode",
                 "models.demos.gemma4.tt.attention.operations", "models.demos.gemma4.tt.shared_mlp"):
        mods[name] = ModuleType(name)
        mods[name].ttnn = ttnn
        monkeypatch.setitem(sys.modules, name, mods[name])

    def apply_per_head_norm(tensor, weight, eps, with_scale=True, memory_config=None, fp32_accumulate=False):
        calls.append(("head_norm", fp32_accumulate))
        return tensor

    mods["models.demos.gemma4.tt.attention.decode"].apply_per_head_norm = apply_per_head_norm
    monkeypatch.setattr(accurate, "_active", accurate.Row())
    monkeypatch.delenv(accurate.OFF_ENV, raising=False)
    return SimpleNamespace(calls=calls, ttnn=ttnn, norm=mods["models.demos.gemma4.tt.rms_norm"],
                           model=mods["models.demos.gemma4.tt.model"],
                           decode=mods["models.demos.gemma4.tt.attention.decode"],
                           ops=mods["models.demos.gemma4.tt.attention.operations"],
                           mlp=mods["models.demos.gemma4.tt.shared_mlp"])


def run_all(env):
    env.calls.clear()
    env.norm.ttnn.rms_norm(T(), weight="w", epsilon=1e-6, program_config="sharded")       # sharded decode norm
    env.norm.ttnn.rms_norm(T(), weight="w", epsilon=1e-6, compute_kernel_config=None)     # plain path, <= 32 rows
    env.norm.ttnn.rms_norm(T(), weight="w", epsilon=1e-6, compute_kernel_config="prefill")
    env.model.ttnn.linear(T(), "lm_head", program_config=None)
    env.decode.ttnn.transformer.paged_scaled_dot_product_attention_decode(T(), "k", "v", program_config="pc")
    env.decode.ttnn.transformer.scaled_dot_product_attention_decode(T(), "k", "v", compute_kernel_config="caller")
    env.decode.apply_per_head_norm(T(), "qn", 1e-6, with_scale=True)
    env.decode.apply_per_head_norm(T(), "kn", 1e-6, with_scale=True, fp32_accumulate=True)
    env.ops.ttnn.linear(T(), W(), memory_config=None)                                     # prefill QKV
    env.mlp.ttnn.linear(T(), W(), compute_kernel_config="caller")
    return list(env.calls)


def is_hifi4_fp32(ckc):
    return ckc.math_fidelity == "HiFi4" and ckc.fp32_dest_acc_en and not ckc.math_approx_mode


ACCURATE = accurate.Row(norm=True, lm_head=True, sdpa_decode=True, dense=True, moe_prefill_fp32=True)


def test_every_device_profile_has_a_row_and_accurate_is_the_measured_one():
    assert set(accurate.ROWS) == set(DEVICE_ROWS)
    assert accurate.ROWS[PROFILES["accurate"]] == ACCURATE
    assert accurate.ROWS[PROFILES["fast"]] == accurate.Row()


def test_accurate_row_fills_in_hifi4_fp32_and_keeps_caller_configs(env):
    assert accurate.install("bfp8") == ACCURATE
    calls = run_all(env)
    sharded, plain, prefill, head, paged, sdpa, qn, kn, qkv, mlp = calls
    assert is_hifi4_fp32(sharded[1]["compute_kernel_config"]) and sharded[1]["program_config"] == "sharded"
    assert is_hifi4_fp32(plain[1]["compute_kernel_config"])
    assert prefill[1]["compute_kernel_config"] == "prefill"
    assert is_hifi4_fp32(head[1]["compute_kernel_config"]) and head[1]["compute_kernel_config"].packer_l1_acc
    assert head[1]["program_config"] is None
    assert is_hifi4_fp32(paged[1]["compute_kernel_config"]) and paged[1]["program_config"] == "pc"
    assert sdpa[1]["compute_kernel_config"] == "caller"
    assert qn == ("head_norm", False) and kn == ("head_norm", True)
    assert is_hifi4_fp32(qkv[1]["compute_kernel_config"]) and "program_config" not in qkv[1]
    assert mlp[1]["compute_kernel_config"] == "caller"


def test_fast_row_leaves_every_call_as_upstream_makes_it(env):
    assert accurate.install("bfp4-experts") == accurate.Row()
    sharded, plain, prefill, head, paged, sdpa, qn, kn, qkv, mlp = run_all(env)
    assert "compute_kernel_config" not in sharded[1] and plain[1]["compute_kernel_config"] is None
    assert "compute_kernel_config" not in qkv[1] and mlp[1]["compute_kernel_config"] == "caller"
    assert prefill[1]["compute_kernel_config"] == "prefill"
    assert "compute_kernel_config" not in head[1] and "compute_kernel_config" not in paged[1]
    assert sdpa[1]["compute_kernel_config"] == "caller"
    assert qn == ("head_norm", False) and kn == ("head_norm", True)


def test_install_is_idempotent_and_the_row_switches_per_build(env):
    accurate.install("bfp8")
    views = (env.norm.ttnn, env.model.ttnn, env.decode.ttnn, env.decode.apply_per_head_norm, env.ops.ttnn, env.mlp.ttnn)
    accurate.install("bfp4-experts")
    accurate.install("bfp8")
    assert (env.norm.ttnn, env.model.ttnn, env.decode.ttnn, env.decode.apply_per_head_norm, env.ops.ttnn,
            env.mlp.ttnn) == views
    assert env.norm.ttnn._ttnn is env.ttnn and env.decode.apply_per_head_norm.__wrapped__.__name__ == "apply_per_head_norm"
    assert is_hifi4_fp32(run_all(env)[0][1]["compute_kernel_config"])
    accurate.install("bfp4-experts")
    assert "compute_kernel_config" not in run_all(env)[0][1]


def test_other_ttnn_attributes_pass_through(env):
    accurate.install("bfp8")
    assert env.norm.ttnn.TILE_SIZE == 32 and env.model.ttnn.MathFidelity is env.ttnn.MathFidelity


def test_off_env_turns_single_fields_off_and_rejects_unknown_names(env, monkeypatch):
    monkeypatch.setenv(accurate.OFF_ENV, "lm_head, sdpa_decode")
    assert accurate.install("bfp8") == accurate.Row(norm=True, dense=True, moe_prefill_fp32=True)
    sharded, _, _, head, paged, *_ = run_all(env)
    assert is_hifi4_fp32(sharded[1]["compute_kernel_config"])
    assert "compute_kernel_config" not in head[1] and "compute_kernel_config" not in paged[1]
    monkeypatch.setenv(accurate.OFF_ENV, "gelu")
    with pytest.raises(ValueError, match="gelu"):
        accurate.install("bfp8")


def test_norm_kwargs_follow_the_active_row(env):
    accurate.install("bfp8")
    assert is_hifi4_fp32(accurate.norm_kwargs(T())["compute_kernel_config"])
    accurate.install("bfp4-experts")
    assert accurate.norm_kwargs(T()) == {}


def test_dense_decode_shapes_keep_the_planned_program_config_at_hifi4(env):
    from tt_medgemma2.tt import dense_decode

    accurate.install("bfp8")

    class One:
        shape = (1, 1, 1, 2816)

        def device(self):
            return T().device()

    class Wgu:
        shape = (2816, 4224)

    env.ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(**kw)
    env.ttnn.CoreCoord = lambda x, y: (x, y)
    env.calls.clear()
    env.mlp.ttnn.linear(One(), Wgu())
    (_, kw), = env.calls
    assert is_hifi4_fp32(kw["compute_kernel_config"]) and kw["compute_kernel_config"].packer_l1_acc
    assert kw["program_config"].compute_with_storage_grid_size == (dense_decode.GRID_X, 4)


def test_expert_decode_config_follows_the_row(env):
    from tt_medgemma2.tt import expert_decode

    env.ttnn.MathFidelity = SimpleNamespace(HiFi4="HiFi4", HiFi2="HiFi2")
    accurate.install("bfp8")
    assert expert_decode.compute_config(T().device()).math_fidelity == "HiFi2"   # expert_decode stays off
    accurate._active = accurate.Row(expert_decode=True)
    assert expert_decode.compute_config(T().device()).math_fidelity == "HiFi4"
