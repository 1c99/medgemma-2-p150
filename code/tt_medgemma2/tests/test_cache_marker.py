import json

from tt_medgemma2.tt.model import cache_dir, cached_key, cached_layers, mark_complete, weights_key


def test_marker_certifies_only_the_same_build_with_every_file_present(tmp_path):
    path = cache_dir(tmp_path, "rev1", "bfp8")
    (path / "layer_0").mkdir(parents=True)
    (path / "layer_0" / "w.tensorbin").write_bytes(b"x")
    assert cached_layers(path, "rev1", "bfp8") == 0
    mark_complete(path, "rev1", "bfp8", layers=8)
    assert cached_layers(path, "rev1", "bfp8") == 8
    assert cached_layers(path, "rev2", "bfp8") == 0
    assert cached_layers(path, "rev1", "bfp4-experts") == 0
    (path / "layer_0" / "w.tensorbin").unlink()
    assert cached_layers(path, "rev1", "bfp8") == 0


def test_cached_key_covers_leading_layers_and_globals_only_once_something_is_cached():
    cached = cached_key(8)
    assert cached("model.language_model.layers.7.experts.down_proj")
    assert not cached("model.language_model.layers.8.experts.down_proj")
    assert cached("model.language_model.norm.weight")
    assert not cached_key(0)("model.language_model.norm.weight")


REV_A, REV_B = "a" * 40, "b" * 40


def _weights(d, config='{"model_type": "gemma4"}', index='{"weight_map": {}}', shards=()):
    d.mkdir(parents=True)
    (d / "config.json").write_text(config)
    if index is not None:
        (d / "model.safetensors.index.json").write_text(index)
    for name, size in shards:
        (d / name).write_bytes(b"\0" * size)
    return d


def test_weights_key_is_the_recorded_revision_of_a_snapshot(tmp_path):
    d = _weights(tmp_path / "gemma4" / REV_A)
    (tmp_path / "gemma4" / "snapshot.json").write_text(json.dumps({"revision": REV_A}))
    assert weights_key(d, "google/gemma-4-26B-A4B-it") == REV_A
    hub = _weights(tmp_path / "models--google--medgemma-2-26B-A4B-it" / "snapshots" / REV_B)
    assert weights_key(hub, "google/medgemma-2-26B-A4B-it") == REV_B


def test_two_local_weight_dirs_with_the_same_basename_never_share_a_cache(tmp_path):
    gemma = _weights(tmp_path / "a" / "weights", config='{"model_type": "gemma4", "x": 1}')
    medgemma = _weights(tmp_path / "b" / "weights", config='{"model_type": "gemma4", "x": 2}')
    assert weights_key(gemma, "google/gemma-4-26B-A4B-it") != weights_key(medgemma, "google/gemma-4-26B-A4B-it")
    same = _weights(tmp_path / "c" / "weights", config='{"model_type": "gemma4", "x": 1}')
    assert weights_key(same, "google/gemma-4-26B-A4B-it") == weights_key(gemma, "google/gemma-4-26B-A4B-it")
    assert weights_key(gemma, "google/gemma-4-26B-A4B-it") != weights_key(gemma, "google/medgemma-2-26B-A4B-it")


def test_local_weights_without_an_index_are_keyed_by_shard_sizes(tmp_path):
    one = _weights(tmp_path / "a" / "w", index=None, shards=[("model.safetensors", 3)])
    two = _weights(tmp_path / "b" / "w", index=None, shards=[("model.safetensors", 4)])
    assert weights_key(one, "src") != weights_key(two, "src")


def test_a_snapshot_json_for_another_revision_is_not_trusted(tmp_path):
    d = _weights(tmp_path / "gemma4" / "weights")
    (tmp_path / "gemma4" / "snapshot.json").write_text(json.dumps({"revision": REV_A}))
    assert weights_key(d, "src") != REV_A
