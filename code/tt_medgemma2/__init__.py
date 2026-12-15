"""MedGemma 2 (google/medgemma-2-26B-A4B-it, Gemma-4 26B-A4B MoE) on one Tenstorrent Blackhole p150a."""

from typing import NamedTuple

from tt_medgemma2 import host_kernels

host_kernels.set_env()

__version__ = "0.1.0"
PACKAGE_REPO = "1c99/medgemma-2-p150"
WEIGHTS_REPO = "google/medgemma-2-26B-A4B-it"
# Head of the gated repo when access arrived; every MedGemma 2 gate and golden is keyed to it.
WEIGHTS_REVISION = "7b3cfd24a9016d61812993108993b225c840f38e"
# Public base checkpoint with the same architecture and the same 25,805,936,206 parameters (HF API).
BASE_REPO = "google/gemma-4-26B-A4B-it"
BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


class WeightSource(NamedTuple):
    repo: str
    revision: str
    gated: bool = False


SOURCES = {"gemma4": WeightSource(BASE_REPO, BASE_REVISION), "medgemma2": WeightSource(WEIGHTS_REPO, WEIGHTS_REVISION, gated=True)}


def __getattr__(name):
    if name in ("MedGemma2", "MedGemma2Output"):
        from tt_medgemma2 import api

        return getattr(api, name)
    raise AttributeError(name)
