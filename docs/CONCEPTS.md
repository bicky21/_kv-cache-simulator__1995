# KV Cache: A Beginner's Guide

This guide explains everything the simulator shows, step by step, in plain language. No machine-learning background needed.

## 1. How an LLM writes text

A large language model (LLM) writes **one token at a time**. A token is a small piece of text, often a word or part of a word.

To pick the next token, the model looks back at **every token so far**. This "looking back" is called **attention**.

## 2. Query, Key and Value

Inside attention, every token is turned into three vectors (lists of numbers):

| Vector | Question it answers | Library analogy |
|---|---|---|
| **Query (Q)** | "What am I looking for?" | The question you bring to the library |
| **Key (K)** | "What do I contain?" | The label on each book's spine |
| **Value (V)** | "What information do I pass on?" | What's inside the book |

The new token's Query is compared with every earlier token's Key. Good matches get high attention weights, and the output is a weighted mix of the Values:

```
attention = softmax(Q · Kᵀ / √d) · V
```

## 3. The waste

A token can only look **backward**, never forward. So once a token's K and V are computed, they **never change**.

Without a cache, the model still recomputes the K and V of every earlier token at every step. To write token 500, it redoes work for 499 tokens it has already processed.

| Step | Tokens computed (no cache) | Tokens computed (with cache) |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 2 | 1 |
| 3 | 3 | 1 |
| … | … | … |
| n | n | 1 |
| **Total** | **≈ n²/2** | **n** |

## 4. The KV cache

The fix: **compute each token's K and V once and store them.** That store is the KV cache. Each new step:

1. computes Q, K and V for the **new token only**
2. **adds** its K and V to the cache
3. compares its Q with **all cached Keys**

**Why not cache Queries too?** Only the newest token asks a question. An old token's Query is never used again, but its Key and Value are used at every later step.

## 5. Prefill and decode

| Phase | What happens | Affects |
|---|---|---|
| **Prefill** | The whole prompt is processed at once, in parallel, filling the cache | *Time to first token* (the pause before text appears) |
| **Decode** | One token per step, reusing the cache | *Tokens per second* (how fast text streams) |

## 6. The cost: memory

The cache grows with every token. Its size is:

```
cache bytes = 2 × layers × kv_heads × head_dim × tokens × batch × bytes_per_value
              ↑ one K and one V
```

**Example: Llama 2 7B**, 4,096 tokens, fp16 (2 bytes):
`2 × 32 × 32 × 128 × 4096 × 1 × 2 = 2.15 GB` for a single conversation. Serve 32 users at once and that's ~69 GB, often more than the model weights themselves.

## 7. Ways to make the cache smaller

| Technique | Idea | Trade-off |
|---|---|---|
| **GQA / MQA** | Several query heads share one K,V head (Llama 3 8B: 32 query heads, 8 KV heads → 4× smaller) | Built into the model at training time |
| **Quantization** | Store K and V in int8 or int4 instead of fp16 (2–4× smaller) | Small accuracy loss |
| **Sliding window** | Keep only the last N tokens | The model forgets anything older |
| **Attention sinks** | Keep the first few tokens + a recent window | Much more stable than a plain window, but still forgets the middle |
| **Heavy hitters (H2O)** | Keep the tokens that received the most attention | Needs attention statistics |
| **PagedAttention** | Store the cache in fixed-size blocks, like OS memory pages | More complex memory manager; no fragmentation |
| **Prefix caching** | Share the cache of a common system prompt between requests | Only helps when prompts share a prefix |
| **Offloading** | Move older cache blocks to CPU RAM or disk | Slower when they're needed again |

## 8. Try it in the simulator

1. **See the waste:** run the sentence with the cache ON, then OFF.
2. **Prefill:** press *Next token* once and see the whole prompt processed together.
3. **Eviction:** choose *Sliding window* with budget 4 and watch old tokens drop out.
4. **Attention sinks:** switch to *Attention sinks + window* and notice the first tokens stay.
5. **Memory:** in the calculator, change KV heads 32 → 8, then fp16 → int4.
6. **The memory problem:** 16 users of Llama 3 8B on a 24 GB GPU run out of memory. Switch on quantization, eviction, prefix caching, offloading and PagedAttention one at a time, and watch the GPU bar and the "how the fixes add up" waterfall.
7. **A real model:** if you use Ollama, connect it in *Try it with your own model*. Run the prefix caching test to see a real KV cache being reused, and compare prefill and decode speed on your own computer.

## One-line summary

> The KV cache saves each token's Key and Value so every new token costs one step of work instead of recomputing the whole sequence. It trades memory for speed.
