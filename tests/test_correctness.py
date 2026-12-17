import pytest

from relaylm.correctness import compare, compare_tokens, summarize


def test_identical():
    d = compare_tokens("p", [1, 2, 3], [1, 2, 3])
    assert d.exact and d.matched == 3


def test_first_divergence_index():
    d = compare_tokens("p", [1, 2, 3, 4], [1, 2, 9, 4])
    assert d.first_divergence == 2 and d.matched == 2


def test_shorter_candidate_is_not_exact():
    d = compare_tokens("p", [1, 2, 3], [1, 2])
    assert not d.exact and d.first_divergence == 2


def test_summary_rate():
    diffs = compare({"a": [1, 2, 3, 4], "b": [5, 6]}, {"a": [1, 2, 0, 0], "b": [5, 6]})
    s = summarize(diffs)
    assert s == {"prompts": 2, "exact_matches": 1, "token_match_rate": 4 / 6}


def test_missing_prompt_is_an_error():
    with pytest.raises(ValueError):
        compare({"a": [1]}, {})
