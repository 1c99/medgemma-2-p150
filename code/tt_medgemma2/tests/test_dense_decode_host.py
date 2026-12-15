"""Dense decode matmul configs with a fake ttnn and fake upstream modules (no device): after `install`, a one-row
o_proj or shared-MLP matmul runs the planned 1D config with HiFi2 and fp32 dest accumulation, and prefill rows, other
shapes and caller-chosen configs reach ttnn.linear unchanged."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.tt import dense_decode


class T:
    def __init__(self, *shape):
        self.shape = tuple(shape)

    def device(self):
        return SimpleNamespace(arch=lambda: "blackhole")


@pytest.fixture
def env(monkeypatch):
    calls = []
    ttnn = ModuleType("ttnn")
    ttnn.MathFidelity = SimpleNamespace(HiFi2="HiFi2")
    ttnn.CoreCoord = lambda x, y: (x, y)
    ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig = lambda **kw: SimpleNamespace(**kw)
    ttnn.init_device_compute_kernel_config = lambda arch, **kw: SimpleNamespace(arch=arch, **kw)
    ttnn.linear = lambda x, w, **kw: calls.append(kw) or "out"
    ttnn.gelu = "ttnn.gelu"
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    mods = {}
    for name in ("models", "models.demos", "models.demos.gemma4", "models.demos.gemma4.tt",
                 "models.demos.gemma4.tt.attention", "models.demos.gemma4.tt.attention.operations",
                 "models.demos.gemma4.tt.shared_mlp"):
        mods[name] = ModuleType(name)
        mods[name].ttnn = ttnn
        monkeypatch.setitem(sys.modules, name, mods[name])
    dense_decode.install()
    dense_decode.install()
    ops = mods["models.demos.gemma4.tt.attention.operations"].ttnn
    mlp = mods["models.demos.gemma4.tt.shared_mlp"].ttnn
    return SimpleNamespace(calls=calls, ttnn=ttnn, ops=ops, mlp=mlp)


@pytest.mark.parametrize("k,n,rows,block", [(4096, 2816, 2, 8), (8192, 2816, 8, 8), (2112, 2816, 4, 6),
                                            (2816, 4224, 4, 4)])
def test_one_row_planned_shapes_run_the_plan_in_fp32_accumulation(env, k, n, rows, block):
    assert env.mlp.linear(T(1, 1, 1, k), T(1, 1, k, n)) == "out"
    kw = env.calls[-1]
    pc, ckc = kw["program_config"], kw["compute_kernel_config"]
    assert pc.compute_with_storage_grid_size == (11, rows) and pc.in0_block_w == block
    assert pc.per_core_N * 11 * rows == n // 32 and (k // 32) % block == 0
    assert ckc.fp32_dest_acc_en and ckc.packer_l1_acc and ckc.math_fidelity == "HiFi2"


def test_prefill_rows_other_shapes_and_caller_configs_pass_through(env):
    env.ops.linear(T(1, 1, 64, 4096), T(1, 1, 4096, 2816))
    env.ops.linear(T(1, 1, 1, 2816), T(1, 1, 2816, 8192), memory_config="l1")
    env.ops.linear(T(1, 1, 1, 4096), T(1, 1, 4096, 2816), compute_kernel_config="caller")
    assert env.calls == [{}, {"memory_config": "l1"}, {"compute_kernel_config": "caller"}]


def test_both_upstream_modules_see_one_view_of_ttnn(env):
    assert env.ops.gelu == "ttnn.gelu" and env.mlp.gelu == "ttnn.gelu"
    assert env.ops._ttnn is env.ttnn and env.mlp._ttnn is env.ttnn
