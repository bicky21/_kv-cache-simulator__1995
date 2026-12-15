// Unit tests for js/core.js. Run with:  npm test   (or: node --test "tests/*.test.js")
const test = require("node:test");
const assert = require("node:assert/strict");
const K = require("../js/core.js");

const words = (n) => Array.from({ length: n }, (_, i) => "w" + i);

test("tokenize splits words and punctuation, and respects the limit", () => {
  assert.deepEqual(K.tokenize("The cat sat."), ["The", "cat", "sat", "."]);
  assert.deepEqual(K.tokenize("don't stop"), ["don't", "stop"]);
  assert.equal(K.MAX_TOKENS, 2000);
  assert.equal(K.tokenize("a ".repeat(3000)).length, K.MAX_TOKENS);
  assert.equal(K.tokenize("a ".repeat(3000), Infinity).length, 3000);
  assert.deepEqual(K.tokenize("   "), []);
});

test("prefill processes the whole prompt in one step", () => {
  const s = K.step(K.createState({ tokens: words(8), promptLength: 3 }));
  assert.equal(s.processed, 3);
  assert.deepEqual([...s.lastNew], [0, 1, 2]);
  assert.equal(s.history[0].phase, "prefill");
  assert.equal(s.totalWith, 3);
  assert.equal(s.totalWithout, 3);
});

test("each decode step computes 1 token with cache and all tokens without", () => {
  let s = K.step(K.createState({ tokens: words(8), promptLength: 3 }));
  s = K.step(s); // token 3
  const h = s.history[1];
  assert.equal(h.phase, "decode");
  assert.equal(h.computedWith, 1);
  assert.equal(h.computedWithout, 4);
  assert.equal(h.reused, 3);
});

test("totals match the closed-form formulas", () => {
  for (const [n, p] of [[16, 3], [10, 1], [24, 5]]) {
    const s = K.runToEnd(K.createState({ tokens: words(n), promptLength: p }));
    // with cache: every token computed exactly once
    assert.equal(s.totalWith, n);
    // without cache: prefill p, then (p+1) + (p+2) + ... + n
    const expected = p + ((n * (n + 1)) / 2 - (p * (p + 1)) / 2);
    assert.equal(s.totalWithout, expected);
    assert.equal(s.history.length, n - p + 1);
  }
});

test("cumulativeSeries gives running totals that end at the final totals", () => {
  const s = K.runToEnd(K.createState({ tokens: words(10), promptLength: 3 }));
  const series = K.cumulativeSeries(s);
  assert.equal(series.length, s.history.length);
  assert.deepEqual(series[0], { with: 3, without: 3 });
  assert.deepEqual(series.at(-1), { with: s.totalWith, without: s.totalWithout });
  for (let i = 1; i < series.length; i++) {
    assert.equal(series[i].with - series[i - 1].with, 1); // straight line
    assert.ok(series[i].without - series[i - 1].without > series[i].with - series[i - 1].with);
  }
  assert.deepEqual(K.cumulativeSeries(K.createState({ tokens: words(3) })), []);
});

test("a full page of text (2,000 tokens) runs fast and correctly", () => {
  const n = K.MAX_TOKENS, p = 10;
  for (const policy of ["none", "window", "sinks"]) {
    const t0 = Date.now();
    const s = K.runToEnd(K.createState({ tokens: words(n), promptLength: p, policy, budget: 64 }));
    const ms = Date.now() - t0;
    assert.ok(ms < 2000, `${policy} took ${ms} ms`);
    assert.equal(s.totalWith, n);
    assert.equal(s.totalWithout, p + (n * (n + 1)) / 2 - (p * (p + 1)) / 2);
    assert.equal(s.cache.length, policy === "none" ? n : 64);
  }
});

test("stepMany advances several steps and stops at the end", () => {
  const s0 = K.createState({ tokens: words(12), promptLength: 2 });
  const s = K.stepMany(s0, 4); // prefill + 3 decode steps
  assert.equal(s.processed, 5);
  assert.equal(s.history.length, 4);
  assert.ok(K.isDone(K.stepMany(s0, Infinity)));
});

test("step on a finished simulation returns the same state", () => {
  const done = K.runToEnd(K.createState({ tokens: words(4) }));
  assert.equal(K.step(done), done);
  assert.ok(K.isDone(done));
});

test("states are immutable, so undo is safe", () => {
  const a = K.createState({ tokens: words(5) });
  const b = K.step(a);
  assert.equal(a.processed, 0);
  assert.notEqual(a, b);
  assert.ok(Object.isFrozen(b) && Object.isFrozen(b.cache));
});

test("eviction: none keeps everything", () => {
  assert.deepEqual(K.applyEviction([0, 1, 2, 3, 4], "none", 2), [0, 1, 2, 3, 4]);
});

test("eviction: sliding window keeps the most recent tokens", () => {
  assert.deepEqual(K.applyEviction([0, 1, 2, 3, 4, 5], "window", 3), [3, 4, 5]);
  assert.deepEqual(K.applyEviction([0, 1], "window", 3), [0, 1]);
});

test("eviction: sinks keeps the first tokens plus a recent window", () => {
  assert.deepEqual(K.applyEviction([0, 1, 2, 3, 4, 5, 6], "sinks", 4), [0, 1, 5, 6]);
});

test("cache never exceeds the budget during a run", () => {
  for (const policy of ["window", "sinks"]) {
    let s = K.createState({ tokens: words(20), promptLength: 3, policy, budget: 5 });
    while (!K.isDone(s)) {
      s = K.step(s);
      assert.ok(s.cache.length <= 5, `${policy}: ${s.cache.length} > 5`);
    }
    if (policy === "sinks") assert.deepEqual(s.cache.slice(0, 2), [0, 1]);
  }
});

test("unknown policy throws", () => {
  assert.throws(() => K.applyEviction([1], "random", 2));
  assert.throws(() => K.createState({ tokens: words(3), policy: "random" }));
  assert.throws(() => K.createState({ tokens: ["one"] }));
});

test("attention weights are a probability distribution", () => {
  const w = K.attentionWeights(9, [0, 3, 5, 9]);
  assert.equal(w.length, 4);
  assert.ok(Math.abs(w.reduce((a, b) => a + b, 0) - 1) < 1e-9);
  assert.ok(w.every((x) => x > 0));
  assert.deepEqual(K.attentionWeights(3, []), []);
});

test("kvCacheBytes matches known model sizes", () => {
  // Llama 2 7B, 4096 tokens, fp16: 2 * 32 * 32 * 128 * 4096 * 2 = 2 GiB
  assert.equal(K.kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 }), 2 * 1024 ** 3);
  // Llama 3 8B (GQA, 8 KV heads) is 4x smaller per token
  const mha = K.kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 1 });
  const gqa = K.kvCacheBytes({ layers: 32, kvHeads: 8, headDim: 128, tokens: 1 });
  assert.equal(mha / gqa, 4);
  assert.throws(() => K.kvCacheBytes({ layers: 0, kvHeads: 8, headDim: 128, tokens: 1 }));
});

test("attentionKind and divisors", () => {
  assert.equal(K.attentionKind(32, 32), "MHA");
  assert.equal(K.attentionKind(32, 8), "GQA");
  assert.equal(K.attentionKind(32, 1), "MQA");
  assert.throws(() => K.attentionKind(32, 5));
  assert.deepEqual(K.divisors(12), [1, 2, 3, 4, 6, 12]);
});

test("formatBytes", () => {
  assert.equal(K.formatBytes(500), "500 B");
  assert.equal(K.formatBytes(2048), "2.0 KB");
  assert.equal(K.formatBytes(7.56e6), "7.6 MB");
  assert.equal(K.formatBytes(2.147e9), "2.15 GB");
});

test("presets have valid head counts", () => {
  for (const [name, m] of Object.entries(K.MODEL_PRESETS)) {
    assert.equal(m.queryHeads % m.kvHeads, 0, name);
  }
});

/* ---------------- memory problem + fixes ---------------- */
const llama8 = { ...K.MODEL_PRESETS["Llama 3 8B"], users: 16, tokens: 6000, gpuGB: 24 };

test("baseline: Llama 3 8B, 16 users on a 24 GB GPU runs out of memory", () => {
  const p = K.memoryPlan(llama8);
  assert.equal(p.bytesPerToken, 2 * 32 * 8 * 128 * 2); // 128 KiB per token
  assert.equal(p.fits, false);
  // every user reserves the full 8,192-token slot but only uses 6,000
  assert.equal(p.wasted, 8192 - 6000);
  assert.equal(p.kvBytes + p.wasteBytes, 16 * 8192 * p.bytesPerToken);
});

test("quantization shrinks the cache by the bytes ratio", () => {
  const fp16 = K.memoryPlan(llama8), int4 = K.memoryPlan({ ...llama8, quant: "int4" });
  assert.equal(fp16.kvBytes / int4.kvBytes, 4);
  assert.throws(() => K.memoryPlan({ ...llama8, quant: "int2" }));
});

test("eviction caps tokens kept per user", () => {
  const p = K.memoryPlan({ ...llama8, eviction: true, window: 2048, paged: true });
  assert.equal(p.stored, 2048);
  assert.equal(p.kvBytes, 16 * 2048 * p.bytesPerToken);
});

test("prefix caching stores the shared prompt once", () => {
  const off = K.memoryPlan({ ...llama8, paged: true });
  const on = K.memoryPlan({ ...llama8, paged: true, prefix: true, prefixTokens: 1000 });
  assert.equal(off.kvBytes - on.kvBytes, (16 - 1) * 1000 * off.bytesPerToken);
});

test("offloading moves old tokens to CPU RAM", () => {
  const p = K.memoryPlan({ ...llama8, offload: true, gpuRecent: 1024, paged: true });
  assert.equal(p.onGpu, 1024);
  assert.equal(p.onCpu, 6000 - 1024);
  assert.equal(p.cpuBytes, 16 * (6000 - 1024) * p.bytesPerToken);
});

test("PagedAttention cuts reserved-but-unused memory to half a block per user", () => {
  const p = K.memoryPlan({ ...llama8, paged: true, blockSize: 16 });
  assert.equal(p.wasted, 8);
  assert.ok(p.maxUsers > K.memoryPlan(llama8).maxUsers);
});

test("all five fixes together turn out-of-memory into many more users", () => {
  const base = K.memoryPlan(llama8);
  const all = K.memoryPlan({ ...llama8, quant: "int8", eviction: true, window: 4096,
    prefix: true, prefixTokens: 1000, offload: true, gpuRecent: 2048, paged: true });
  assert.equal(all.fits, true);
  assert.ok(all.maxUsers >= base.maxUsers * 5, `${base.maxUsers} -> ${all.maxUsers}`);
  // weights bigger than the GPU: nobody fits
  assert.equal(K.memoryPlan({ ...K.MODEL_PRESETS["Llama 3 70B"], users: 1, tokens: 100, gpuGB: 80 }).maxUsers, 0);
});

test("memoryPlan uses the real weight file size when given", () => {
  const base = { ...K.MODEL_PRESETS["Llama 3 8B"], users: 1, tokens: 1000, gpuGB: 24 };
  assert.equal(K.memoryPlan(base).weights, 8.03e9 * 2);                        // fp16 assumption
  assert.equal(K.memoryPlan({ ...base, weightBytes: 4.9e9 }).weights, 4.9e9);  // e.g. a Q4 file
});

test("matches llama.cpp: Llama 3.2 3B, 4,096-token context = 448 MiB of fp16 KV cache", () => {
  // From a real Ollama 0.40.22 log:
  //   llama_kv_cache: size = 448.00 MiB (4096 cells, 28 layers) K (f16): 224.00 MiB, V (f16): 224.00 MiB
  const bytes = K.kvCacheBytes({ layers: 28, kvHeads: 8, headDim: 128, tokens: 4096 });
  assert.equal(bytes, 448 * 1024 * 1024);
  assert.equal(K.attentionKind(24, 8), "GQA");
});
