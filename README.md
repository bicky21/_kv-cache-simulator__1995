# KV Cache Simulator

**Learn how the KV cache in large language models works by playing with it.**

Step through text generation one token at a time, see which keys and values are computed and which are reused, turn the cache off to see the wasted work, try eviction policies, and size the cache for real models like Llama 3.

**▶ Live demo:** [https://bicky21.github.io/kv-cache-simulator/](https://bicky21.github.io/_kv-cache-simulator__1995/)

![KV cache simulator screenshot](docs/screenshot.png)

[![CI](https://github.com/bicky21/kv-cache-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/bicky21/kv-cache-simulator/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![No build step](https://img.shields.io/badge/build-none%20needed-brightgreen.svg)

---

## What you can do

| Feature | What it teaches |
|---|---|
| **Step-by-step generation** (next, back, auto play) | Prefill vs decode, and how the cache grows one token at a time |
| **Cache ON / OFF** | Why recomputing old keys and values is wasteful (total work grows as n² without a cache) |
| **Paste any text, even a full page** (up to 2,000 tokens) | See how the gap explodes on long texts, with +10, Run to end and Turbo speed |
| **Eviction policies**: sliding window and attention sinks | How long-context systems cap memory, and what the model loses |
| **Attention view** | The newest token's Query attending to the cached Keys |
| **Live graph** + cost-per-step chart | Total work drawn as you step: a straight line with a cache vs a curve (≈n²/2) without |
| **Memory calculator** with presets (GPT-2, Llama 2 7B, Llama 3 8B/70B) | Real cache sizes; how GQA/MQA and int8/int4 quantization shrink them |
| **Quiz + glossary** | Check your understanding |

New to the topic? Read **[docs/CONCEPTS.md](docs/CONCEPTS.md)**, a beginner's guide in plain language.

## Run it locally

No install or build step. It's plain HTML, CSS and JavaScript.

```bash
git clone https://github.com/bicky21/kv-cache-simulator.git
cd kv-cache-simulator
# Option 1: just open index.html in your browser (double-click works)
# Option 2: serve it
python3 -m http.server 8000   # then open http://localhost:8000
```

**Keyboard:** `→` or `Space` = next token, `←` = back.

## Project structure

```
kv-cache-simulator/
├── index.html              # page layout
├── css/style.css           # styles (light + dark mode)
├── js/
│   ├── core.js             # pure simulation logic (no DOM): tested
│   └── app.js              # UI: reads controls, draws state
├── tests/core.test.js      # unit tests for core.js (Node's built-in test runner)
├── python/
│   ├── kv_cache_demo.py    # tiny GPT in NumPy with a real KV cache + benchmark
│   ├── test_kv_cache_demo.py
│   └── requirements.txt
├── docs/
│   ├── CONCEPTS.md         # beginner's guide to KV caching
│   └── *.png               # screenshots / benchmark chart
└── .github/workflows/      # CI tests + GitHub Pages deploy
```

**Design choices**
- **Logic is separate from UI.** `core.js` holds pure functions with immutable state objects. That makes it easy to test, and "Back" is simply going to the previous state.
- **No framework, no bundler.** Anyone can read the code and open it in a browser.
- **Honest about what's real:** computation counts and the memory formula are exact. The attention weights and K/V bars are illustrative (there's no real model in the browser). The Python demo uses a real one.

## Python reference implementation

`python/kv_cache_demo.py` is a 4-layer GPT written from scratch in NumPy (random weights). It generates text with and without a KV cache, checks that both produce **identical tokens**, and benchmarks them.

```bash
cd python
pip install -r requirements.txt
python kv_cache_demo.py                  # full benchmark (~30 s)
python kv_cache_demo.py --lengths 32 64  # quick run
```

Example results (2-core CPU):

| New tokens | No cache | With cache | Speedup | Cache size |
|---:|---:|---:|---:|---:|
| 32 | 0.20 s | 0.04 s | 5.5× | 0.39 MB |
| 128 | 1.65 s | 0.17 s | 10.0× | 1.17 MB |
| 512 | 25.64 s | 0.64 s | **40.2×** | 4.32 MB |

![Benchmark chart](docs/python-benchmark.png)

The speedup grows with length, and so does the memory. That trade-off is what the rest of the simulator explores.

## Tests

```bash
npm test                    # JavaScript core logic (Node 18+), no dependencies
cd python && pytest         # NumPy reference implementation
```

The tests check, among other things, that the totals match closed-form formulas, that the cache never exceeds its budget, that eviction keeps the right tokens, that memory sizes match known models, and that cached and uncached generation give the same logits. CI runs both suites on every push and pull request.

## Deploy your own copy

1. Fork this repo.
2. Go to **Settings → Pages → Source: GitHub Actions**.
3. Push to `master`. The `pages.yml` workflow publishes the site.

## Ideas for contributions

- Show per-layer caches (multiple layers side by side)
- Animate PagedAttention block allocation
- H2O ("heavy hitter") eviction policy
- Prefix caching shared between two requests
- Speculative decoding with cache rollback

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017): the Transformer
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (Shazeer, 2019): Multi-Query Attention
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) (Ainslie et al., 2023)
- [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023): vLLM
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (Xiao et al., 2023): StreamingLLM
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference](https://arxiv.org/abs/2306.14048) (Zhang et al., 2023)

## License

[MIT](LICENSE) © 2026 Bicky Prasad Yadav
