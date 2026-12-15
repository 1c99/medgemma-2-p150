"""Eager decode logits with an upstream call and with the package override of it (argv[2]: "layer", the decoder layer
call, or "logits", the lm_head application), same model, compared bitwise; plus traced step timing for each."""
import sys, time, json
from pathlib import Path
import torch
sys.path.insert(0, "code/scripts"); sys.path.insert(0, "code")
from run_text_stages import DATA, load_golden
from tt_medgemma2.host_kernels import pin
pin()
import ttnn
from tt_medgemma2.tt.engine import Engine
from tt_medgemma2.tt.model import build, model_dir_for, open_p150
from models.demos.gemma4.tt.layer import Gemma4DecoderLayer
from models.demos.gemma4.tt.model import Gemma4Model
profile = sys.argv[1] if len(sys.argv) > 1 else "bfp8"
target = sys.argv[2] if len(sys.argv) > 2 else "layer"
cls, attr = (Gemma4DecoderLayer, "__call__") if target == "layer" else (Gemma4Model, "_apply_lm_head")
golden, _ = load_golden("medgemma2", "text_question")
prompt = golden["input/input_ids"][0]; p = prompt.shape[0]
mesh = open_p150(200_000_000)
try:
    model, args, kv, pt, _ = build(mesh, model_dir_for("medgemma2"), DATA / "tt_cache" / "medgemma2", profile)
    engine = Engine(mesh, model, args, kv, pt, image_token_id=-1)
    package = getattr(cls, attr)
    seen = {}
    orig_add = ttnn.add
    def run(n=12):
        first = int(engine.prefill(engine.to_device(engine.host_embeds(prompt)), p)[-1].argmax())
        out, tok = [], first
        for s in range(n):
            lg = engine.decode(tok, p + s); out.append(lg.clone()); tok = int(lg.argmax())
        return out
    def timed():
        first = int(engine.prefill(engine.to_device(engine.host_embeds(prompt)), p)[-1].argmax())
        engine.capture_decode(first, p)
        trace = engine._trace[0]
        for _ in range(3): ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        ttnn.synchronize_device(mesh); t = time.perf_counter()
        for _ in range(32): ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh); ms = 1e3 * (time.perf_counter() - t) / 32
        engine.release_trace(); return ms
    def shape_add(a, b, **k):
        seen.setdefault("add", (tuple(a.shape), tuple(b.shape), str(a.memory_config().memory_layout)))
        return orig_add(a, b, **k)
    setattr(cls, attr, package.__wrapped__)
    ttnn.add = shape_add
    up = run(); ttnn.add = orig_add
    up_ms = timed()
    setattr(cls, attr, package)
    pk = run(); pk_ms = timed()
    same = all(torch.equal(a, b) for a, b in zip(up, pk))
    diff = max(float((a - b).abs().max()) for a, b in zip(up, pk))
    print(json.dumps({"profile": profile, "target": target, "bit_identical": same, "max_abs_diff": diff, "upstream_step_ms": round(up_ms, 3),
                      "package_step_ms": round(pk_ms, 3), "shapes": str(seen)}))
finally:
    ttnn.close_mesh_device(mesh)
