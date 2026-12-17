"""Our layer loop against Hugging Face's eager Qwen2, on a tiny random checkpoint."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from relaylm.determinism import enable_determinism  # noqa: E402
from relaylm.model.generate import greedy_generate as own_generate  # noqa: E402
from relaylm.model.generate import run_chain  # noqa: E402
from relaylm.model.qwen2 import Slot, StageModel  # noqa: E402
from relaylm.model.spec import ModelSpec  # noqa: E402
from relaylm.reference import greedy_generate as hf_generate  # noqa: E402
from tests.tiny_model import TINY_EOS, load_hf, make_tiny_checkpoint  # noqa: E402

PROMPTS = [[5, 17, 42, 9, 77, 3], [1], [99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88]]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    enable_determinism(0)
    return make_tiny_checkpoint(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="module")
def hf(ckpt):
    return load_hf(ckpt)


def chain(ckpt, splits):
    return [StageModel.load(ckpt, a, b, "cpu") for a, b in splits]


def test_spec(ckpt):
    spec = ModelSpec.from_dir(ckpt)
    assert (spec.num_layers, spec.head_dim, spec.num_kv_heads) == (6, 8, 2)
    assert spec.eos_token_ids == (TINY_EOS,)
    assert spec.tie_word_embeddings


@pytest.mark.parametrize("splits", [[(0, 6)], [(0, 2), (2, 4), (4, 6)], [(0, 1), (1, 6)]])
def test_prefill_logits_bit_exact(ckpt, hf, splits):
    stages = chain(ckpt, splits)
    ids = PROMPTS[0]
    with torch.inference_mode():
        ref = hf(torch.tensor([ids]), num_logits_to_keep=1).logits[0, -1]
    slot = Slot("r", 0, len(ids), 0)
    x = torch.tensor(ids)
    for i, stage in enumerate(stages):
        last = i == len(stages) - 1
        kwargs = {"token_ids": x} if i == 0 else {"hidden": x}
        x = stage.forward([slot], return_logits=last, **kwargs)
    assert torch.equal(x[0], ref)


def test_decode_logits_bit_exact(ckpt, hf):
    """A decode step (one new token on top of a cache) matches HF with past_key_values."""
    ids = PROMPTS[2]
    with torch.inference_mode():
        out = hf(torch.tensor([ids]), use_cache=True, num_logits_to_keep=1)
        nxt = int(out.logits[0, -1].argmax())
        ref = hf(torch.tensor([[nxt]]), past_key_values=out.past_key_values,
                 attention_mask=torch.ones(1, len(ids) + 1, dtype=torch.long),
                 position_ids=torch.tensor([[len(ids)]]), use_cache=True,
                 num_logits_to_keep=1).logits[0, -1]
    stages = chain(ckpt, [(0, 3), (3, 6)])
    run_chain(stages, [Slot("r", 0, len(ids), 0)], torch.tensor(ids))
    h = stages[0].forward([Slot("r", 1, 1, len(ids))], token_ids=torch.tensor([nxt]))
    logits = stages[1].forward([Slot("r", 1, 1, len(ids))], hidden=h, return_logits=True)
    assert torch.equal(logits[0], ref)


@pytest.mark.parametrize("splits", [[(0, 6)], [(0, 2), (2, 4), (4, 6)]])
@pytest.mark.parametrize("prompt", PROMPTS, ids=["p6", "p1", "p12"])
def test_greedy_tokens_match_hf_generate(ckpt, hf, splits, prompt):
    stages = chain(ckpt, splits)
    ref = hf_generate(hf, prompt, 24, {TINY_EOS})
    ours = own_generate(stages, prompt, 24, {TINY_EOS})
    assert ours == ref
    assert all(len(s.cache) == 0 for s in stages)  # released afterwards


def test_batched_requests_are_independent(ckpt):
    """Two requests in one micro-batch give the same tokens as running them alone
    (on CPU; on GPU batching may change rounding, which the experiments measure)."""
    stages = chain(ckpt, [(0, 3), (3, 6)])
    a, b = PROMPTS[0], PROMPTS[2]
    alone = [own_generate(stages, p, 8, set())[0] for p in (a, b)]

    outs = {"a": [], "b": []}
    toks = {"a": torch.tensor(a), "b": torch.tensor(b)}
    kv = {"a": 0, "b": 0}
    for step in range(8):
        slots = [Slot(r, step, len(toks[r]), kv[r]) for r in ("a", "b")]
        nxt = run_chain(stages, slots, torch.cat([toks["a"], toks["b"]]))
        for r, t in zip(("a", "b"), nxt.tolist()):
            kv[r] += len(toks[r])
            outs[r].append(t)
            toks[r] = torch.tensor([t])
    assert [outs["a"], outs["b"]] == alone


def test_kv_mismatch_is_rejected(ckpt):
    stage = chain(ckpt, [(0, 6)])[0]
    stage.forward([Slot("r", 0, 3, 0)], token_ids=torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="cache holds 3"):
        stage.forward([Slot("r", 1, 1, 5)], token_ids=torch.tensor([4]))


def test_stage_loads_only_its_tensors(ckpt):
    middle = StageModel.load(ckpt, 2, 4, "cpu")
    assert middle.embed is None and not middle.is_first and not middle.is_last
    assert len(middle.layers) == 2
