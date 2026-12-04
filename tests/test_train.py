"""Phase-3 training code on a tiny random Llama: the adapter starts as the identity (size of change 0) and DPO learns a
preference."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skp import train  # noqa: E402


def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=64)
    return train.add_lora(LlamaForCausalLM(cfg), seed=0)


def seq(prompt, answer):
    return (prompt + answer, len(prompt))


def test_adapter_starts_as_identity_and_dpo_learns_the_preference():
    model = tiny()
    items = [seq([1, 2, 3], [5, 6, 7]), seq([1, 4, 3], [8, 9])]
    assert train.size_of_change(model, items, 0, "cpu") < 1e-6
    pairs = [dict(chosen=seq([1, 2, 3], [5, 6]), rejected=seq([1, 2, 3], [9, 9])) for _ in range(4)]
    with torch.no_grad(), model.disable_adapter():
        ref = [(train.answer_logps(model, *train.collate([p["chosen"]], 0, "cpu")).item(),
                train.answer_logps(model, *train.collate([p["rejected"]], 0, "cpu")).item()) for p in pairs]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    first = None
    for _ in range(30):
        loss = train.dpo_loss(model, pairs, ref, 0, "cpu", beta=0.1)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first and train.size_of_change(model, items, 0, "cpu") > 0

