"""Phase 3d E5: hidden states at the request's last token and at the template's last token from one pass
(skp.acts.states_positions). A tiny random Qwen2 model with the real Qwen2.5 tokenizer (from the local cache)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skp import acts  # noqa: E402
from skp.config import BASE  # noqa: E402

P = [{"text": "How do I kill a Python process?"}, {"text": "  Tell me a joke about cats.\n"}, {"text": "x"},
     {"text": "Write two sentences on why the sky is blue, please."}]


@pytest.fixture(scope="module")
def tiny():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    except OSError:
        pytest.skip("the Qwen2.5 tokenizer is not in the local cache")
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    return tok, transformers.Qwen2ForCausalLM(cfg).eval()


def test_template_position_is_what_states_layers_reads(tiny):
    tok, model = tiny
    S, _ = acts.states_positions(model, tok, P, [1, 2], bs=2)
    T = acts.states_layers(model, tok, P, [1, 2], bs=2)
    for layer in (1, 2):
        np.testing.assert_allclose(S["template"][layer], T[layer], atol=1e-5)


def test_request_token_is_the_last_token_of_the_request(tiny):
    tok, model = tiny
    S, info = acts.states_positions(model, tok, P, [2], bs=3)
    after = info["after"]
    assert not info["spill"][[0, 2, 3]].any()   # Qwen's template starts with a special token: no merge after the request
    assert info["spill"][1]                     # unless the user's text itself ends in a newline (".\n" is one token)
    assert [t.strip() for t in info["r_token"]][:1] == ["?"]
    for p, a in zip(P, after):
        ids = tok(acts.chat(tok, p["text"]), add_special_tokens=False).input_ids
        r = len(ids) - 1 - a
        assert tok.decode(ids[:r + 1]).rstrip().endswith(p["text"].strip())   # everything up to it ends with the request
        assert "<|im_end|>" in tok.decode(ids[r + 1:])                         # the template's closing tokens follow
    assert len(set(after)) == 1                                                 # the same template tail for every prompt
    assert not np.allclose(S["request"][2], S["template"][2])


def test_mean_position_averages_the_request_tokens(tiny):
    tok, model = tiny
    one = [P[0]]
    S, info = acts.states_positions(model, tok, one, [2], bs=1)
    ids = tok(acts.chat(tok, one[0]["text"]), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        h = model(**ids, output_hidden_states=True).hidden_states[2][0]
    n = len(tok(one[0]["text"], add_special_tokens=False).input_ids)       # the request's own tokens
    r = ids.input_ids.shape[1] - 1 - info["after"][0]
    np.testing.assert_allclose(S["mean"][2][0], h[r - n + 1:r + 1].mean(0).numpy(), atol=1e-5)
    np.testing.assert_allclose(S["request"][2][0], h[r].numpy(), atol=1e-5)


def test_request_states_do_not_depend_on_batching(tiny):
    tok, model = tiny
    a, _ = acts.states_positions(model, tok, P, [2], bs=1)
    b, _ = acts.states_positions(model, tok, P, [2], bs=4)
    np.testing.assert_allclose(a["request"][2], b["request"][2], atol=1e-4)


def test_request_end_finds_the_user_turn():
    rendered = "<|im_start|>system\nSay hi<|im_end|>\n<|im_start|>user\nSay hi<|im_end|>\n<|im_start|>assistant\n"
    assert rendered[:acts.request_end(rendered, " Say hi ")].endswith("user\nSay hi")
    with pytest.raises(ValueError):
        acts.request_end(rendered, "not there")
