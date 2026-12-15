"""Engine decode lifecycle with a fake ttnn (no device): one trace per request, captured after the request's first
decode step and released when the request ends, so no trace is alive while a prefill, the vision tower or another
request allocates on the device. A failed capture ends and releases its trace."""

import sys
from types import ModuleType

import pytest
import torch

from tt_medgemma2.tt.engine import Engine, Request

VOCAB = 8


class FakeTtnn(ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.calls, self.live, self.capturing, self.fail_capture = [], set(), False, False

    def begin_trace_capture(self, mesh, cq_id):
        self.calls.append("begin")
        self.capturing = True
        self.live.add(len(self.calls))
        return len(self.calls)

    def end_trace_capture(self, mesh, trace, cq_id):
        self.calls.append("end")
        self.capturing = False

    def release_trace(self, mesh, trace):
        self.calls.append("release")
        self.live.discard(trace)

    def execute_trace(self, mesh, trace, cq_id, blocking):
        assert trace in self.live, "replay of a released trace"
        self.calls.append("replay")

    def copy_host_to_device_tensor(self, host, dev):
        dev.value = host.value

    def to_torch(self, t):
        return t.logits()


class Host:
    def __init__(self, value):
        self.value = value

    def to(self, mesh):
        return Host(self.value)


class Out:
    def __init__(self, x):
        self.x = x

    def logits(self):
        return torch.nn.functional.one_hot(torch.tensor((self.x.value + 1) % VOCAB), VOCAB).float()

    def deallocate(self, force):
        pass


@pytest.fixture
def ttnn(monkeypatch):
    fake = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return fake


def engine(ttnn, trace=True):
    e = Engine(mesh=None, model=None, args=type("Args", (), {"vocab_size": VOCAB})(), kv=None, page_table=None,
               image_token_id=0, trace_decode=trace)
    e.host_embeds = lambda ids, features=None: ids
    e.to_device = lambda x: x
    e.prefill = lambda x, rows, mm=None: torch.nn.functional.one_hot(torch.ones(rows, dtype=torch.long), VOCAB).float()
    e._decode_inputs = lambda token, pos: [Host(token), Host(pos)]

    def forward(x, p):
        if ttnn.capturing and ttnn.fail_capture:
            raise RuntimeError("capture failed")
        return Out(x)

    e._decode_forward = forward
    return e


def generate(e, n=5, check=None):
    return e.generate(Request(torch.arange(3)), n, stops=set(), check=check).tokens


def test_each_request_captures_after_its_first_decode_step_and_releases_at_its_end(ttnn):
    e = engine(ttnn)
    assert generate(e) == [1, 2, 3, 4, 5]
    assert ttnn.calls == ["begin", "end", "replay", "replay", "replay", "release"]
    assert not e.traced and not ttnn.live
    assert generate(e) == [1, 2, 3, 4, 5]
    assert ttnn.calls[6:] == ["begin", "end", "replay", "replay", "replay", "release"]


def test_traced_and_eager_generation_agree_and_eager_never_traces(ttnn):
    assert generate(engine(ttnn, trace=False)) == generate(engine(ttnn))
    assert ttnn.calls.count("begin") == 1


def test_a_one_token_request_captures_nothing(ttnn):
    assert generate(engine(ttnn), n=1) == [1]
    assert ttnn.calls == []


def test_a_failing_request_still_releases_its_trace(ttnn):
    e = engine(ttnn)

    def check(name, logits):
        if int(logits.argmax()) == 4:
            raise ValueError("non-finite")

    with pytest.raises(ValueError):
        generate(e, check=check)
    assert ttnn.calls[-1] == "release" and not e.traced and not ttnn.live


def test_a_failed_capture_ends_and_releases_its_trace(ttnn):
    e = engine(ttnn)
    ttnn.fail_capture = True
    with pytest.raises(RuntimeError, match="capture failed"):
        generate(e)
    assert ttnn.calls == ["begin", "end", "release"] and not e.traced and not ttnn.live
    ttnn.fail_capture = False
    assert generate(e) == [1, 2, 3, 4, 5]


class Dev:
    """A device tensor stand-in: host data plus a deallocated flag."""

    def __init__(self, data):
        self.data, self.freed = data, False

    @property
    def shape(self):
        return self.data.shape

    def deallocate(self, force):
        self.freed = True


class FakeModel:
    """Upstream prefill shape: last-token slice to one 32-row tile before lm_head, else lm_head over every row."""

    def __init__(self, ttnn, rows_seen):
        self.ttnn, self.rows_seen, self.layers = ttnn, rows_seen, []

    def _apply_lm_head(self, hidden, is_decode=False, **kwargs):
        self.rows_seen.append(hidden.shape[-2])
        return Dev(hidden.data.repeat_interleave(2, dim=-1))  # "vocab" = 2 x hidden

    def ttnn_prefill_forward(self, x, page_table=None, kv_cache=None, get_last_token=-1):
        self.get_last_token = get_last_token
        h = x
        if get_last_token != -1:
            start = get_last_token // 32 * 32
            h = Dev(x.data[..., start:start + 32, :])
        return self._apply_lm_head(h, is_decode=False)


@pytest.fixture
def prefill_ttnn(ttnn):
    ttnn.to_torch = lambda t: t.data
    ttnn.slice = lambda t, start, end: Dev(t.data[..., start[2]:end[2], :])
    return ttnn


def prefill_engine(ttnn, rows_seen):
    return Engine(mesh=None, model=FakeModel(ttnn, rows_seen), args=type("Args", (), {"vocab_size": 6})(), kv=None,
                  page_table=None, image_token_id=0)


def test_prefill_asks_for_the_last_valid_token_and_returns_its_row(prefill_ttnn):
    rows_seen = []
    e = prefill_engine(prefill_ttnn, rows_seen)
    x = torch.arange(128 * 3, dtype=torch.float).reshape(1, 1, 128, 3)
    out = e.prefill(Dev(x), 70)
    assert e.model.get_last_token == 69 and rows_seen == [32]
    assert torch.equal(out, x[0, 0, 69].repeat_interleave(2)[None])


def test_all_rows_prefill_runs_lm_head_in_chunks_and_keeps_the_valid_rows(prefill_ttnn, monkeypatch):
    from tt_medgemma2.tt import engine as engine_mod

    monkeypatch.setattr(engine_mod, "LM_HEAD_CHUNK", 32)
    rows_seen = []
    e = prefill_engine(prefill_ttnn, rows_seen)
    original = e.model._apply_lm_head
    x = torch.randn(1, 1, 128, 3)
    out = e.prefill(Dev(x), 70, all_rows=True)
    assert e.model.get_last_token == -1 and rows_seen == [32, 32, 32, 32]
    assert torch.equal(out, x[0, 0, :70].repeat_interleave(2, dim=-1))
    assert e.model._apply_lm_head == original


class DecodeModel:
    """Upstream decode shape: logits of the one batch row padded to a 32-row tile."""

    def __init__(self, logits):
        self.logits = logits

    def ttnn_decode_forward(self, x, current_pos, rot_mat_idxs=None, page_table=None, kv_cache=None):
        return self.logits, None


def test_decode_step_keeps_only_the_batch_row_row_major_on_the_device(prefill_ttnn):
    calls = []

    def untilize_with_unpadding(t, output_tensor_end):
        calls.append(output_tensor_end)
        return Dev(t.data[tuple(slice(0, e + 1) for e in output_tensor_end)].clone())

    prefill_ttnn.untilize_with_unpadding = untilize_with_unpadding
    tile = Dev(torch.randn(1, 1, 32, VOCAB))
    e = Engine(mesh=None, model=DecodeModel(tile), args=type("Args", (), {"vocab_size": VOCAB})(), kv=None,
               page_table=None, image_token_id=0)
    out = e._decode_forward(None, None, None)
    assert out.shape == (1, 1, 1, VOCAB) and calls == [(0, 0, 0, VOCAB - 1)]
    assert torch.equal(out.data.reshape(-1), tile.data[0, 0, 0]) and tile.freed
