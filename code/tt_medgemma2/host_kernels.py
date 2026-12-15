"""Canonical x86 CPU kernels for every fp32 host computation of the package (fp32 reference, goldens, gate metrics,
host preprocessing), so its bits do not depend on the host's ISA or core count.

Three things move fp32 CPU results between x86 hosts with the same torch:
- the ATen kernel ISA torch picks for the CPU (AVX-512 where present, else AVX2);
- the MKL code branch, which follows the CPU vendor and model, and MKL's thread-dependent split of small-M GEMMs;
- the intra-op thread count, which moves the boundary between the vectorized body and the scalar tail of elementwise
  kernels such as the tanh GELU.
The canonical setting pins all three to what every supported x86-64-v3 host runs: ATen AVX2, MKL's AVX2 branch in
strict conditional-numerical-reproducibility mode, and 8 intra-op threads.

Importing tt_medgemma2 sets the two environment variables (torch reads them at its first CPU kernel and MKL at its
first call). `pin()` then fixes the thread count and refuses a process whose torch already chose other kernels, or
whose MKL is not on the canonical branch: MKL's branch cannot be queried through torch, so a small GEMM that the MKL
branches round differently must give the canonical bits.

What this does and does not show: on one AMD Zen 5 host, the canonical setting gives the same bits for the probe and
for GEMMs of 4 to 256 rows under 1, 3 and 8 threads and under MKL's Intel code paths (reached with a
preload library). It does not make every shape identical across vendors: a one-row GEMM (M = 1) still differs
between MKL's AMD and Intel paths in strict mode. No second host was available.
"""

from __future__ import annotations

import hashlib
import os
import platform

X86 = platform.machine().lower() in ("x86_64", "amd64")
CANONICAL_ENV = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2,STRICT"}
CANONICAL_THREADS = 8
# torch honours ATEN_CPU_CAPABILITY in lower case only (AVX2 selects the default kernels); MKL reads MKL_CBWR in any case.
CASE_INSENSITIVE = {"MKL_CBWR"}
# [7, 512] @ [512, 512] of a fixed pattern on MKL's AVX2 strict branch; its default AMD and Intel branches, and its SSE4.2
# branch, give other bits.
MKL_PROBE_SHA256 = "80201b2ebbf06cc053b3843eb45183f8d1a110f350a9cdca07a4e3154487a148"


def set_env() -> None:
    if not X86:
        return
    for key, value in CANONICAL_ENV.items():
        have = os.environ.setdefault(key, value)
        if (have.upper() != value.upper()) if key in CASE_INSENSITIVE else (have != value):
            raise RuntimeError(f"{key}={have}: tt_medgemma2 runs its x86 host math with {key}={value}; unset it")


def pin() -> dict:
    """Canonical kernels and threads for this process; the record goes into goldens and device info."""
    if not X86:
        return {"isa": "native"}
    set_env()
    import torch

    isa = torch.backends.cpu.get_cpu_capability()
    if isa != "AVX2":
        raise RuntimeError(f"torch already runs {isa} CPU kernels: import tt_medgemma2 before torch runs any CPU op")
    torch.set_num_threads(CANONICAL_THREADS)
    if mkl_probe() != MKL_PROBE_SHA256:
        raise RuntimeError("MKL is not on its AVX2 strict branch (it reads MKL_CBWR at its first call): import "
                           "tt_medgemma2 before torch runs any CPU op")
    return {"isa": isa, "mkl_cbwr": CANONICAL_ENV["MKL_CBWR"], "mkl_probe": "canonical", "threads": CANONICAL_THREADS}


def mkl_probe() -> str:
    import torch

    def pattern(m: int, k: int, salt: int) -> torch.Tensor:
        i = torch.arange(m * k, dtype=torch.int64)
        return (((i * 2654435761 + salt) % 2039).to(torch.float32) / 2039.0 - 0.5).reshape(m, k)

    return hashlib.sha256((pattern(7, 512, 1) @ pattern(512, 512, 2)).numpy().tobytes()).hexdigest()
