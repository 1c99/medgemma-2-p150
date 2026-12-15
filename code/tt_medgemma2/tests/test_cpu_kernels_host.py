"""Canonical x86 CPU kernels (tt_medgemma2.host_kernels): every fp32 host computation of the package runs with the AVX2
ATen kernels, the MKL AVX2 code branch in strict mode and 8 intra-op threads, so its bits do not depend on the host's
ISA or core count. The subprocess tests run on x86 only; the rule is a no-op elsewhere."""

import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from tt_medgemma2 import host_kernels

CODE = Path(__file__).resolve().parents[2]
X86 = platform.machine().lower() in ("x86_64", "amd64")
x86_only = pytest.mark.skipif(not X86, reason="canonical kernels are an x86 rule")

MLP = """
import hashlib, sys
import tt_medgemma2
from tt_medgemma2.host_kernels import pin
import torch
pin()
g = torch.Generator().manual_seed(0)
x = torch.randn(1119, 2816, generator=g)
w = [torch.randn(2112, 2816, generator=g) * 0.02 for _ in range(2)] + [torch.randn(2816, 2112, generator=g) * 0.02]
F = torch.nn.functional
y = F.linear(F.gelu(F.linear(x, w[0]), approximate="tanh") * F.linear(x, w[1]), w[2])
small = torch.randn(7, 2816, generator=g) @ torch.randn(2816, 4096, generator=g)
print(torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(),
      hashlib.sha256(y.numpy().tobytes() + small.numpy().tobytes()).hexdigest())
"""


def run(code: str, env: dict | None = None, prefix: list[str] | None = None) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k not in host_kernels.CANONICAL_ENV and k != "OMP_NUM_THREADS"}
    clean["PYTHONPATH"] = str(CODE)
    return subprocess.run([*(prefix or []), sys.executable, "-c", code], env=clean | (env or {}), capture_output=True,
                          text=True, timeout=300)


def test_off_x86_pin_changes_nothing(monkeypatch):
    monkeypatch.setattr(host_kernels, "X86", False)
    monkeypatch.delenv("ATEN_CPU_CAPABILITY", raising=False)
    assert host_kernels.pin() == {"isa": "native"}
    assert "ATEN_CPU_CAPABILITY" not in os.environ


def test_conflicting_kernel_setting_is_refused(monkeypatch):
    monkeypatch.setattr(host_kernels, "X86", True)
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx512")
    with pytest.raises(RuntimeError, match="ATEN_CPU_CAPABILITY=avx512"):
        host_kernels.set_env()


def test_mkl_cbwr_case_is_free_but_aten_case_is_not(monkeypatch):
    """MKL reads MKL_CBWR in any case; torch ignores ATEN_CPU_CAPABILITY=AVX2 and runs its default kernels."""
    monkeypatch.setattr(host_kernels, "X86", True)
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx2")
    monkeypatch.setenv("MKL_CBWR", "avx2,strict")
    host_kernels.set_env()
    monkeypatch.setenv("ATEN_CPU_CAPABILITY", "AVX2")
    with pytest.raises(RuntimeError, match="ATEN_CPU_CAPABILITY=AVX2"):
        host_kernels.set_env()


@x86_only
def test_pin_refuses_mkl_that_started_before_the_package():
    """MKL reads MKL_CBWR once, at its first call: a GEMM before the import leaves it on its default branch."""
    out = run("import torch; torch.ones(64, 64) @ torch.ones(64, 64)\n"
              "from tt_medgemma2.host_kernels import pin; pin()", {"ATEN_CPU_CAPABILITY": "avx2"})
    assert out.returncode != 0
    assert "MKL is not on its AVX2 strict branch" in out.stderr


@x86_only
def test_pin_selects_avx2_kernels_and_eight_threads():
    out = run(MLP, {"OMP_NUM_THREADS": "3"})
    assert out.returncode == 0, out.stderr
    cap, threads, _ = out.stdout.split()
    assert (cap, threads) == ("AVX2", "8")


@x86_only
def test_canonical_bits_do_not_depend_on_core_count():
    """A 2-core affinity and a different OMP_NUM_THREADS give the same MLP and small-M GEMM bits as the full host."""
    full = run(MLP)
    two_cores = run(MLP, {"OMP_NUM_THREADS": "2"}, prefix=["taskset", "-c", "0,1"])
    assert full.returncode == 0 and two_cores.returncode == 0, full.stderr + two_cores.stderr
    assert full.stdout.split()[2] == two_cores.stdout.split()[2]


@x86_only
def test_pin_refuses_a_process_that_already_ran_default_kernels():
    default = run("import torch; print(torch.backends.cpu.get_cpu_capability())").stdout.strip()
    if default == "AVX2":
        pytest.skip("this CPU's default kernels are already AVX2 (no AVX-512), so there is nothing to refuse")
    out = run("import torch; torch.ones(4).sum(); torch.backends.cpu.get_cpu_capability()\n"
              "from tt_medgemma2.host_kernels import pin; pin()")
    assert out.returncode != 0
    assert "import tt_medgemma2 before torch" in out.stderr
