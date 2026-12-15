# KV Cache Simulator

**Learn how the KV cache in large language models works by playing with it.**

Step through text generation one token at a time, see which keys and values are computed and which are reused, turn the cache off to see the wasted work, try eviction policies, paste a whole page of text, and size the cache for real models like Llama 3.

### ▶ [Open the live simulator](https://bicky21.github.io/_kv-cache-simulator__1995/)

[![CI](https://github.com/bicky21/_kv-cache-simulator__1995/actions/workflows/ci.yml/badge.svg)](https://github.com/bicky21/_kv-cache-simulator__1995/actions/workflows/ci.yml)
[![Deploy](https://github.com/bicky21/_kv-cache-simulator__1995/actions/workflows/pages.yml/badge.svg)](https://bicky21.github.io/_kv-cache-simulator__1995/)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![No build step](https://img.shields.io/badge/build-none%20needed-brightgreen.svg)

[![KV cache simulator](docs/screenshots/simulator.png)](https://bicky21.github.io/_kv-cache-simulator__1995/)

---

## Contents

- [Screenshots](#screenshots)
- [What you can do](#what-you-can-do)
- [Try it with your own model (Ollama)](#try-it-with-your-own-model-ollama)
- [Checked against a real model](#checked-against-a-real-model)
- [Run it locally](#run-it-locally)
- [Project structure](#project-structure)
- [Python reference implementation](#python-reference-implementation)
- [Tests](#tests)
- [Further reading](#further-reading)

## Screenshots

### Turn the cache OFF and see the waste
Without a cache, every step recomputes K and V for **all** tokens: 11 in this one step, and 63 in total vs 11 with the cache.

![Cache off](docs/screenshots/cache-off.png)

### Paste a whole page of text (up to 2,000 tokens)
Long texts switch to a compact, auto-scrolling token view. Use **+10**, **Run to end** or **Turbo** speed.

![Long text](docs/screenshots/long-text.png)

### Live graph: a straight line vs a curve
Total work with a cache grows by 1 per step. Without it, it grows by about n²/2. The dashed lines show where each one is heading.

![Live graph](docs/screenshots/live-graph.png)

### Eviction: attention sinks + sliding window
With a budget of 4, the first tokens ("attention sinks") stay and old middle tokens are evicted. The model can't attend to them anymore.

![Attention sinks eviction](docs/screenshots/eviction-sinks.png)

### Cost per step

![Cost per step chart](docs/screenshots/cost-per-step.png)

### Memory calculator for real models
Presets for GPT-2, Llama 2 7B and Llama 3 8B/70B. See how GQA/MQA and int8/int4 shrink the cache, and whether it fits on an 8, 24 or 80 GB GPU.

![Memory calculator](docs/screenshots/memory-calculator.png)

### The memory problem, and five ways to fix it
16 users chatting with Llama 3 8B need **33.2 GB** on a 24 GB GPU: out of memory, and only 7 users fit.

![Memory problem: out of memory](docs/screenshots/memory-problem-oom.png)

Switch on **quantization, eviction, prefix caching, offloading and PagedAttention**. The memory drops to **17.2 GB**, and up to **116 users** fit. The waterfall shows how much each fix removed, and each card lists its trade-off.

![Memory problem: all fixes on](docs/screenshots/memory-problem-fixed.png)

### Quiz to check your understanding

![Quiz](docs/screenshots/quiz.png)

### Works on phones, in light and dark mode

<img src="docs/screenshots/mobile-dark.png" alt="Mobile, dark mode" width="320">

## What you can do

| Feature | What it teaches |
|---|---|
| **Step-by-step generation** (next, +10, run to end, back, auto play) | Prefill vs decode, and how the cache grows one token at a time |
| **Cache ON / OFF** | Why recomputing old keys and values is wasteful (total work grows as n² without a cache) |
| **Paste any text, even a full page** (up to 2,000 tokens) | How the gap explodes on long texts |
| **Live graph** + cost-per-step chart | Total work drawn as you step: a straight line with a cache vs a curve (≈n²/2) without |
| **Eviction policies**: sliding window and attention sinks | How long-context systems cap memory, and what the model loses |
| **Attention view** | The newest token's Query attending to the cached Keys |
| **Memory calculator** with real model presets | Real cache sizes; how GQA/MQA and quantization shrink them |
| **The memory problem lab**: many users on one GPU | Why servers run out of memory, and how quantization, eviction, prefix caching, offloading and PagedAttention fix it (with their costs) |
| **Connect your local Ollama** | A real model's KV cache size, prefix caching saving real work, and prefill vs decode speed on your hardware |
| **Quiz + glossary** | Check your understanding |

New to the topic? Read **[docs/CONCEPTS.md](docs/CONCEPTS.md)**, a beginner's guide in plain language.

**Keyboard:** `→` or `Space` = next token, `←` = back, `Ctrl + Enter` in the text box = load text.

## Try it with your own model (Ollama)

If you run models locally with [Ollama](https://ollama.com), the simulator can show the KV cache of a **real** model:

1. **Its KV cache size.** It reads layers, heads, KV heads and head size from the model's own settings (`/api/show`) and calculates bytes per token and the full-context size. One click loads it into the memory calculator or the memory problem lab, with its real file size.
2. **Prefix caching test.** It sends the same long prompt twice, the second time with a few words added. Ollama keeps the KV cache from run 1, so run 2 only computes the new tokens, and the page shows how many tokens were reused and how much faster it was.
3. **Prefill vs decode.** It times both on your own hardware: prefill processes the prompt in parallel, while decode makes one token at a time and reads the whole cache for each.

**Setup**
```bash
ollama pull llama3.2:1b      # also try: gemma3:1b, qwen2.5:0.5b
```

*Option A: run the simulator locally (no extra setup).* Ollama already accepts requests from `localhost`:
```bash
git clone https://github.com/bicky21/_kv-cache-simulator__1995.git
cd _kv-cache-simulator__1995
python3 -m http.server 8000      # open http://localhost:8000/#ollama
```

*Option B: use the live site.* First tell Ollama to accept requests from this one site, then restart Ollama:

| OS | Command |
|---|---|
| Linux | `sudo systemctl edit ollama`, add `[Service]` and `Environment="OLLAMA_ORIGINS=https://bicky21.github.io"`, then `sudo systemctl restart ollama` |
| macOS | `launchctl setenv OLLAMA_ORIGINS "https://bicky21.github.io"`, then quit and reopen Ollama |
| Windows | `setx OLLAMA_ORIGINS "https://bicky21.github.io"`, then quit and reopen Ollama from the tray |
| Just once (Linux / macOS) | `OLLAMA_ORIGINS="https://bicky21.github.io" ollama serve` |
| Just once (Windows PowerShell) | `$env:OLLAMA_ORIGINS="https://bicky21.github.io"; ollama serve` |

For "just once", quit the Ollama app first (tray or menu bar), or the command fails with "address already in use".

Then open the [live simulator's Ollama section](https://bicky21.github.io/_kv-cache-simulator__1995/#ollama). If your browser asks to allow access to devices on your local network, click **Allow**.

> **Security tip:** allow only this site's address, not `OLLAMA_ORIGINS="*"`. With `*`, *any* website you visit could use your Ollama.

> **Try the real quantization fix:** set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (about half the KV memory) or `q4_0` (about a quarter) the same way, and restart Ollama.


## Checked against a real model

The simulator's numbers were checked against a real run: **Ollama 0.40.22** with **Llama 3.2 3B Instruct** (Q4_K_M) on an Intel Core i5-1235U laptop, CPU only.

| What | The simulator says | Ollama / llama.cpp log says |
|---|---|---|
| KV cache for a 4,096-token context | 2 × 28 layers × 8 KV heads × 128 head size × 4,096 tokens × 2 bytes = **448 MiB** (469.8 MB) | `llama_kv_cache: size = 448.00 MiB (4096 cells, 28 layers) K (f16): 224.00 MiB, V (f16): 224.00 MiB` |
| Model shape | 28 layers, 24 query heads, 8 KV heads (GQA, 3 query heads per KV head), head size 128 | `n_layer = 28`, `n_head = 24`, `n_head_kv = 8`, `n_gqa = 3`, `n_embd_head_k = 128` |
| Prefill vs decode | Prefill processes the prompt in parallel, so it's faster per token | Prompt: **56.8 tokens/s**; generating: **10.7 tokens/s** (about 5× slower per token) |
| Prefix caching | A repeated prompt start is reused from the KV cache | `cached n_tokens = 15`: 15 of the 16 prompt tokens were reused, and only 1 was computed |

The KV-cache formula matches llama.cpp **exactly**. A test (`tests/core.test.js`) checks this case, so it stays correct.

Also visible in the log: Ollama chose a **4,096-token context** (`default_num_ctx=4096`) even though the model supports 131,072. Reserving the full context would need 14 GiB for the KV cache alone, which is the memory problem this simulator is about.

## Run it locally

No install or build step. It's plain HTML, CSS and JavaScript.

```bash
git clone https://github.com/bicky21/_kv-cache-simulator__1995.git
cd _kv-cache-simulator__1995
# Option 1: just open index.html in your browser (double-click works)
# Option 2: serve it
python3 -m http.server 8000   # then open http://localhost:8000
```

## Project structure

```
_kv-cache-simulator__1995/
├── index.html              # page layout
├── css/style.css           # styles (light + dark mode)
├── js/
│   ├── core.js             # pure simulation logic (no DOM): tested
│   ├── ollama.js           # tiny Ollama client: model shape, prefix caching test, speed test
│   └── app.js              # UI: reads controls, draws state and graphs
├── tests/
│   ├── core.test.js        # unit tests for core.js (Node's built-in test runner)
│   ├── ollama.test.js      # Ollama client vs. a fake Ollama with prefix caching
│   └── fake-ollama.js      # fake Ollama server for tests
├── python/
│   ├── kv_cache_demo.py    # tiny GPT in NumPy with a real KV cache + benchmark
│   ├── test_kv_cache_demo.py
│   └── requirements.txt
├── docs/
│   ├── CONCEPTS.md         # beginner's guide to KV caching
│   ├── screenshots/        # images used in this README
│   └── python-benchmark.png
└── .github/workflows/
    ├── ci.yml              # runs all tests on every push / pull request
    └── pages.yml           # deploys the site to GitHub Pages
```

**Design choices**
- **Logic is separate from UI.** `core.js` holds pure functions with immutable state objects. That makes it easy to test, and "Back" is simply going to the previous state.
- **Fast on long texts.** A full 2,000-token run takes about 0.16 s. Token chips are updated in place instead of being rebuilt, and long charts are grouped into at most 120 bars.
- **No framework, no bundler.** Anyone can read the code and open it in a browser.
- **No stale files after an update.** The deploy workflow stamps the CSS and JS links with the commit id (`style.css?v=abc1234`).
- **Honest about what's real.** Computation counts and the memory formula are exact. The attention weights and K/V bars are illustrative, because there's no real model in the browser. The Python demo uses a real one.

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
npm test                    # 36 JavaScript tests (Node 18+), no dependencies
cd python && pytest         # 5 Python tests
```

Among other things, the tests check:
- totals match closed-form formulas
- the cache never exceeds its budget, and eviction keeps the right tokens
- a 2,000-token run finishes fast
- memory sizes match known models
- each memory fix saves exactly what it should (e.g. prefix caching saves (users − 1) × prefix tokens)
- cached and uncached generation give the same logits
- the Ollama client reads model shapes correctly and shows prefix caching for both new and old Ollama versions

CI runs both suites on every push and pull request.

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
