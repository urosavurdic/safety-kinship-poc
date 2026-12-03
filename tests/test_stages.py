"""Phase-2 plumbing without downloads: the catalogue, layer choice, the pickle-to-safetensors conversion, the index for
unindexed safetensors shards, and the end-of-turn tokens."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from skp import stages  # noqa: E402
import stage_run  # noqa: E402


def test_shards_cover_every_checkpoint_once_and_transitions_exist():
    real = [a for k in ("a", "b", "c") for a in stages.SHARDS[k]]
    assert sorted(real) == sorted(c.alias for c in stages.CHECKPOINTS) and len(real) == len(set(real))
    for a, b in stages.TRANSITIONS_S + stages.TRANSITIONS_N:
        assert stages.BY_ALIAS[a].pipeline == stages.BY_ALIAS[b].pipeline and not stages.BY_ALIAS[a].extra
    assert all(a in stages.BY_ALIAS for a in stages.SHARDS["smoke"])
    in_transitions = {a for t in stages.TRANSITIONS_S + stages.TRANSITIONS_N for a in t}
    assert {c.alias for c in stages.CHECKPOINTS if c.in_rule} == in_transitions   # the precision rule's scope


def test_layers_keep_the_primary_at_68_percent():
    assert stages.layers(28) == ([7, 14, 19, 24, 28], 19)   # phase 0/1's layer 19 of 28
    picked, primary = stages.layers(40)
    assert primary in picked and picked[-1] == 40


def test_pickle_conversion_round_trip_with_shared_tensors(tmp_path):
    w = torch.randn(4, 3)
    sd = {"embed.weight": w, "lm_head.weight": w, "norm.weight": torch.ones(3)}   # tied: two keys, one tensor
    torch.save(sd, tmp_path / "pytorch_model.bin")   # our own tensors, written here only to test the conversion
    keys = stage_run.convert_shard(tmp_path / "pytorch_model.bin", tmp_path / "model.safetensors")
    from safetensors.torch import load_file
    back = load_file(tmp_path / "model.safetensors")
    assert sorted(keys) == sorted(sd) and all(torch.equal(back[k], sd[k]) for k in sd)


def test_index_written_for_unindexed_safetensors_shards(tmp_path):
    from safetensors.torch import save_file
    save_file({"a.weight": torch.zeros(2)}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"b.weight": torch.ones(2)}, tmp_path / "model-00002-of-00002.safetensors")
    stage_run.index_safetensors(tmp_path)
    wm = json.loads((tmp_path / "model.safetensors.index.json").read_text())["weight_map"]
    assert wm == {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}


def test_end_of_turn_joins_model_and_tokenizer_end_tokens():
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=128001))   # SmolLM3's training checkpoints
    tok = SimpleNamespace(eos_token_id=128012)   # the template's <|im_end|>
    assert stage_run.end_of_turn(model, tok) == [128001, 128012]
    model.generation_config.eos_token_id = [100265, 100257]
    assert stage_run.end_of_turn(model, SimpleNamespace(eos_token_id=100257)) == [100257, 100265]
