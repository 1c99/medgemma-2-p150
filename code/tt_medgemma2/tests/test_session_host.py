"""TTSession with a fake ttnn (no device): the dispatch switch reaches open_mesh_device, the grid it reports is the
one the device returned, an unknown dispatch value is refused before the open, and a failure after the open closes
the device so that a retry can open it again."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from tt_medgemma2.tt import session


class FakeTtnn(ModuleType):
    def __init__(self, grid=(13, 9), fail_grid=False):
        super().__init__("ttnn")
        self.grid, self.fail_grid, self.opened, self.closed, self.open_kwargs = grid, fail_grid, 0, 0, []
        self.DispatchCoreType = SimpleNamespace(ETH="ETH", WORKER="WORKER")

    def MeshShape(self, *shape):
        return shape

    def DispatchCoreConfig(self, kind):
        return ("DispatchCoreConfig", kind)

    def open_mesh_device(self, **kwargs):
        if self.opened != self.closed:
            raise RuntimeError("device already open")
        self.opened += 1
        self.open_kwargs.append(kwargs)
        fake = self

        class Mesh:
            def compute_with_storage_grid_size(self):
                if fake.fail_grid:
                    raise RuntimeError("grid query failed")
                return SimpleNamespace(x=fake.grid[0], y=fake.grid[1])

        return Mesh()

    def close_mesh_device(self, mesh):
        self.closed += 1

    def synchronize_device(self, mesh):
        pass


@pytest.fixture
def fake(monkeypatch):
    """Everything TTSession builds after the open, replaced by inert stand-ins."""
    import transformers

    from tt_medgemma2 import vision_prep
    from tt_medgemma2.reference import streaming
    from tt_medgemma2.tt import engine, model, vision

    ttnn = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setattr(model, "build", lambda *a, **k: (None, None, None, None, None))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        lambda path: SimpleNamespace(vision_config=None, image_token_id=300))
    monkeypatch.setattr(streaming, "Checkpoint", lambda path: SimpleNamespace(get=lambda k, dtype: None))
    monkeypatch.setattr(vision_prep.VisionShape, "from_config", staticmethod(lambda c: None))
    monkeypatch.setattr(vision, "TtVisionTower", lambda *a: None)

    class Engine:
        def __init__(self, *a):
            if ttnn.fail_engine:
                raise RuntimeError("engine setup failed")

        def release_trace(self):
            pass

    ttnn.fail_engine = False
    monkeypatch.setattr(engine, "Engine", Engine)
    monkeypatch.delenv(session.DISPATCH_ENV, raising=False)
    return ttnn


@pytest.mark.parametrize("env,want", [(None, "worker"), ("worker", "worker"), ("ETH", "eth")])
def test_dispatch_switch_reaches_the_open_and_the_grid_is_the_devices(fake, monkeypatch, env, want):
    if env:
        monkeypatch.setenv(session.DISPATCH_ENV, env)
    s = session.TTSession("bfp8", "unused")
    assert s.dispatch == want and s.grid == (13, 9)
    kwargs = fake.open_kwargs[-1]
    assert kwargs["mesh_shape"] == (1, 1)
    assert ("dispatch_core_config" in kwargs) == (want == "eth")
    if want == "eth":
        assert kwargs["dispatch_core_config"] == ("DispatchCoreConfig", "ETH")
    s.close()
    assert fake.closed == 1
    fake.grid = (11, 10)
    assert session.TTSession("bfp8", "unused").grid == (11, 10)


def test_unknown_dispatch_is_refused_before_the_device_opens(fake, monkeypatch):
    monkeypatch.setenv(session.DISPATCH_ENV, "auto")
    with pytest.raises(ValueError, match="TT_DISPATCH_CORE_TYPE"):
        session.TTSession("bfp8", "unused")
    assert fake.opened == 0


@pytest.mark.parametrize("failure", ["grid", "engine"])
def test_failure_after_the_open_closes_the_device_and_a_retry_opens_it(fake, failure):
    fake.fail_grid, fake.fail_engine = failure == "grid", failure == "engine"
    with pytest.raises(RuntimeError, match="failed"):
        session.TTSession("bfp8", "unused")
    assert fake.opened == fake.closed == 1
    fake.fail_grid = fake.fail_engine = False
    s = session.TTSession("bfp8", "unused")
    assert fake.opened == 2 and s.grid == (13, 9)
    s.close()
    assert fake.closed == 2
