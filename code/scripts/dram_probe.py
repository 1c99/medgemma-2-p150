"""Allocate 256 MiB DRAM buffers on a 1x1 p150 mesh until the allocator refuses, and print how much fit.

Run under the device lock: flock ~/.p150.lock python code/scripts/dram_probe.py
"""

import json

import ttnn

CHUNK_MIB = 256

mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), l1_small_size=24576)
rows = CHUNK_MIB * 1024 * 1024 // 2 // 2048
held, info = [], {}
try:
    while True:
        held.append(ttnn.empty([1, 1, rows, 2048], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG))
except Exception as e:  # the allocator's TT_FATAL is the measurement's end condition
    info["alloc_error"] = str(e).splitlines()[0][:200]
info["allocatable_mib_in_256mib_chunks"] = len(held) * CHUNK_MIB
for t in held:
    ttnn.deallocate(t)
ttnn.close_mesh_device(mesh)
print(json.dumps(info))
