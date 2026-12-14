"""
KV cache from scratch: a tiny GPT written in pure NumPy.

It generates text two ways:
  1. WITHOUT a KV cache: every step re-runs the model on the whole sequence.
  2. WITH a KV cache:    every step runs the model on just the newest token
                         and reuses the saved keys/values of earlier tokens.

Then it checks that both give the SAME tokens and compares their speed.
The weights are random (no training needed) because we only care about
correctness and speed, not about producing sensible text.

Run:  python kv_cache_demo.py                 (full benchmark, ~1-2 min on a laptop)
      python kv_cache_demo.py --lengths 32 64 (quick run)
"""
import time
import numpy as np

# ---------------- model size (small enough for a laptop CPU) ----------------
VOCAB = 1000      # number of possible tokens
D_MODEL = 256     # size of each token's vector
N_HEADS = 8       # attention heads
N_LAYERS = 4      # transformer blocks
MAX_LEN = 1024    # longest sequence we support
HEAD_DIM = D_MODEL // N_HEADS

rng = np.random.default_rng(0)


def init(*shape):
    return (rng.standard_normal(shape) * 0.02).astype(np.float32)


# ---------------- random weights ----------------
W = {
    "tok_emb": init(VOCAB, D_MODEL),
    "pos_emb": init(MAX_LEN, D_MODEL),
    "layers": [
        {
            "qkv": init(D_MODEL, 3 * D_MODEL),   # makes query, key, value
            "proj": init(D_MODEL, D_MODEL),      # attention output
            "fc1": init(D_MODEL, 4 * D_MODEL),   # MLP
            "fc2": init(4 * D_MODEL, D_MODEL),
        }
        for _ in range(N_LAYERS)
    ],
    "head": init(D_MODEL, VOCAB),               # turns vectors into token scores
}


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def attention(x, layer, cache=None):
    """
    x:     (T, D) vectors for the NEW tokens we are processing now.
    cache: dict with saved 'k' and 'v' from earlier tokens (or None).
    """
    T = x.shape[0]
    q, k, v = np.split(x @ layer["qkv"], 3, axis=-1)          # each (T, D)

    # split into heads: (heads, T, head_dim)
    q = q.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    k = k.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    v = v.reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)

    # ---- THE KV CACHE ----
    if cache is not None:
        if cache["k"] is not None:
            # glue the old keys/values in front of the new ones
            k = np.concatenate([cache["k"], k], axis=1)
            v = np.concatenate([cache["v"], v], axis=1)
        cache["k"], cache["v"] = k, v                          # save for next step

    L = k.shape[1]                     # total tokens we can look at (old + new)
    # HEAD_DIM ** 0.5 is a plain Python float, so the result stays float32
    # (np.sqrt() would return a float64 scalar and silently upcast everything)
    scores = q @ k.transpose(0, 2, 1) / HEAD_DIM ** 0.5       # (heads, T, L)

    # causal mask: new token i sits at position (L - T + i), and may only
    # look at positions up to and including itself
    allowed = np.tril(np.ones((T, L), dtype=bool), k=L - T)
    scores = np.where(allowed, scores, np.float32(-1e9))

    out = softmax(scores) @ v                                  # (heads, T, hd)
    out = out.transpose(1, 0, 2).reshape(T, D_MODEL)
    return out @ layer["proj"]


def forward(tokens, start_pos=0, caches=None):
    """Run the model on `tokens`, which begin at position `start_pos`."""
    T = len(tokens)
    x = W["tok_emb"][tokens] + W["pos_emb"][start_pos:start_pos + T]
    for i, layer in enumerate(W["layers"]):
        cache = caches[i] if caches is not None else None
        x = x + attention(layer_norm(x), layer, cache)
        x = x + gelu(layer_norm(x) @ layer["fc1"]) @ layer["fc2"]
    return layer_norm(x) @ W["head"]                           # (T, VOCAB)


# ---------------- two ways to generate ----------------
def generate_no_cache(prompt, n_new):
    tokens = list(prompt)
    for _ in range(n_new):
        logits = forward(np.array(tokens))      # whole sequence, every time
        tokens.append(int(logits[-1].argmax()))
    return tokens


def generate_with_cache(prompt, n_new):
    caches = [{"k": None, "v": None} for _ in range(N_LAYERS)]
    tokens = list(prompt)

    # step 1 ("prefill"): process the whole prompt once, filling the cache
    logits = forward(np.array(tokens), start_pos=0, caches=caches)
    tokens.append(int(logits[-1].argmax()))

    # step 2 ("decode"): feed ONLY the newest token each time
    for _ in range(n_new - 1):
        pos = len(tokens) - 1
        logits = forward(np.array([tokens[-1]]), start_pos=pos, caches=caches)
        tokens.append(int(logits[-1].argmax()))
    return tokens, caches


def cache_bytes(caches):
    return sum(c["k"].nbytes + c["v"].nbytes for c in caches)


# ---------------- experiment ----------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark generation with vs without a KV cache.")
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128, 256, 512],
                        help="numbers of new tokens to benchmark (default: 32 64 128 256 512)")
    args = parser.parse_args()

    prompt = rng.integers(0, VOCAB, size=16)

    # 1) correctness: both methods must produce identical tokens
    a = generate_no_cache(prompt, 20)
    b, _ = generate_with_cache(prompt, 20)
    print("Same output with and without cache?", a == b)
    print()

    # 2) speed: generate more and more tokens
    print(f"{'new tokens':>10} | {'no cache (s)':>12} | {'with cache (s)':>14} | "
          f"{'speedup':>7} | {'cache size':>10}")
    print("-" * 66)
    results = []
    for n in args.lengths:
        t0 = time.perf_counter(); generate_no_cache(prompt, n); t_no = time.perf_counter() - t0
        t0 = time.perf_counter(); _, caches = generate_with_cache(prompt, n); t_kv = time.perf_counter() - t0
        mb = cache_bytes(caches) / 1e6
        results.append((n, t_no, t_kv))
        print(f"{n:>10} | {t_no:>12.2f} | {t_kv:>14.2f} | {t_no / t_kv:>6.1f}x | {mb:>7.2f} MB")

    # 3) optional chart
    try:
        import matplotlib.pyplot as plt
        ns, no, kv = zip(*results)
        plt.plot(ns, no, "o-", label="without KV cache")
        plt.plot(ns, kv, "o-", label="with KV cache")
        plt.xlabel("tokens generated"); plt.ylabel("seconds")
        plt.title("Generation time: KV cache vs none"); plt.legend(); plt.grid(alpha=.3)
        plt.savefig("kv_cache_benchmark.png", dpi=120, bbox_inches="tight")
        print("\nSaved chart: kv_cache_benchmark.png")
    except ImportError:
        print("\n(pip install matplotlib to also get a chart)")
