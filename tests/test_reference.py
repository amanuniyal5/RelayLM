"""Reference generation on a tiny random Qwen2 model (no download needed)."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from relaylm.determinism import enable_determinism  # noqa: E402
from relaylm.reference import greedy_generate  # noqa: E402


@pytest.fixture(scope="module")
def tiny_model():
    enable_determinism(0)
    config = transformers.Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        tie_word_embeddings=True, attn_implementation="eager",
    )
    return transformers.Qwen2ForCausalLM(config).eval()


def manual_greedy(model, prompt, n):
    ids = list(prompt)
    for _ in range(n):
        with torch.inference_mode():
            logits = model(torch.tensor([ids])).logits[0, -1]
        ids.append(int(logits.argmax()))
    return ids[len(prompt):]


def test_greedy_matches_argmax_loop(tiny_model):
    prompt = [5, 17, 42, 9]
    out, finish = greedy_generate(tiny_model, prompt, 12, eos_ids={127})
    expected = manual_greedy(tiny_model, prompt, len(out))
    assert out == expected
    assert finish in ("eos", "length")


def test_repeat_runs_identical(tiny_model):
    a = greedy_generate(tiny_model, [1, 2, 3], 16, eos_ids={127})
    b = greedy_generate(tiny_model, [1, 2, 3], 16, eos_ids={127})
    assert a == b


def test_stops_at_eos(tiny_model):
    first, _ = greedy_generate(tiny_model, [1, 2, 3], 1, eos_ids={127})
    out, finish = greedy_generate(tiny_model, [1, 2, 3], 16, eos_ids={first[0]})
    assert out == first and finish == "eos"
