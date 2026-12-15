# patches

No patch files. This package runs tt-metal `18b718f8cc9c9f15ecec754e28489d1dc915dd81` unpatched. Two attributes of
`models/demos/gemma4` modules are replaced in-process when the `tt` backend builds the model
(`code/tt_medgemma2/tt/model.py`, `install_overlay`): `substate` in the model, layer, MoE and router modules, so that
weights load lazily from the shards, and `precision.dtype_to_str`, which gains a cache-file suffix for bfloat4_b.
