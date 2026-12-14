"""Tests for the NumPy reference implementation. Run:  pytest python/"""
import numpy as np

import kv_cache_demo as kv


def random_prompt(n=8, seed=1):
    return np.random.default_rng(seed).integers(0, kv.VOCAB, size=n)


def test_cache_gives_identical_tokens():
    prompt = random_prompt()
    no_cache = kv.generate_no_cache(prompt, 12)
    with_cache, _ = kv.generate_with_cache(prompt, 12)
    assert no_cache == with_cache


def test_cached_logits_match_full_forward():
    """The last-position logits must be (numerically) the same both ways."""
    tokens = random_prompt(10)
    full = kv.forward(tokens)[-1]

    caches = [{"k": None, "v": None} for _ in range(kv.N_LAYERS)]
    kv.forward(tokens[:-1], start_pos=0, caches=caches)
    step = kv.forward(tokens[-1:], start_pos=len(tokens) - 1, caches=caches)[-1]
    np.testing.assert_allclose(full, step, rtol=1e-4, atol=1e-5)


def test_cache_shape_grows_one_token_per_step():
    prompt = random_prompt(5)
    n_new = 7
    _, caches = kv.generate_with_cache(prompt, n_new)
    # prompt + every generated token except the last one has been processed
    expected_len = len(prompt) + n_new - 1
    assert len(caches) == kv.N_LAYERS
    for c in caches:
        assert c["k"].shape == (kv.N_HEADS, expected_len, kv.HEAD_DIM)
        assert c["v"].shape == c["k"].shape


def test_cache_bytes_formula():
    prompt = random_prompt(4)
    _, caches = kv.generate_with_cache(prompt, 5)
    tokens = 4 + 5 - 1
    expected = 2 * kv.N_LAYERS * kv.N_HEADS * tokens * kv.HEAD_DIM * 4  # float32
    assert kv.cache_bytes(caches) == expected


def test_cache_stays_float32_in_every_layer():
    _, caches = kv.generate_with_cache(random_prompt(4), 3)
    for c in caches:
        assert c["k"].dtype == np.float32 and c["v"].dtype == np.float32
