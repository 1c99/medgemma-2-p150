# patches

No patch files. This package runs tt-metal `18b718f8cc9c9f15ecec754e28489d1dc915dd81` unpatched. Some functions and
methods of `models/demos/gemma4` modules are replaced in-process when the `tt` backend builds the model (`code/tt_medgemma2/tt/model.py`, `build`):

- `install_overlay`: `substate` in the model, layer, MoE and router modules, so that weights load lazily from the
  shards, and `precision.dtype_to_str`, which gains a cache-file suffix for bfloat4_b.
- The `install` functions of `tt_medgemma2/tt/moe_prefill.py` (expert prefill), `router.py` (router),
  `expert_decode.py` (expert decode), `dense_decode.py` (dense matmuls), `layer_decode.py` (decoder layer in decode)
  and `accurate.py` (the compute settings of the `accurate` profile).
