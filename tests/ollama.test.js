// Tests for js/ollama.js against a fake Ollama. Run with:  npm test
const test = require("node:test");
const assert = require("node:assert/strict");
const O = require("../js/ollama.js");
const K = require("../js/core.js");
const { MODEL, SHOW, fakeFetch } = require("./fake-ollama.js");

const LONG = "Every morning the old fisherman pushed his wooden boat into the cold sea. ".repeat(12);

test("originCommands include a PowerShell command for Windows", () => {
  const c = O.originCommands("https://bicky21.github.io");
  assert.match(c.windows, /\$env:OLLAMA_ORIGINS="https:\/\/bicky21\.github\.io"; ollama serve/);
  assert.match(c.once, /\$env:OLLAMA_ORIGINS=/);
  assert.match(c.once, /OLLAMA_ORIGINS="https:\/\/bicky21\.github\.io" ollama serve/);
});

test("normalizeUrl and originCommands", () => {
  assert.equal(O.normalizeUrl(""), "http://localhost:11434");
  assert.equal(O.normalizeUrl("localhost:11434/"), "http://localhost:11434");
  assert.match(O.originCommands("https://bicky21.github.io").windows, /setx OLLAMA_ORIGINS "https:\/\/bicky21\.github\.io"/);
  assert.match(O.originCommands("null").once, /OLLAMA_ORIGINS="\*"/);
});

test("parseModelInfo reads the KV-cache shape (Llama-style)", () => {
  const c = O.parseModelInfo(SHOW, 1.3e9);
  assert.deepEqual(
    { layers: c.layers, queryHeads: c.queryHeads, kvHeads: c.kvHeads, headDim: c.headDim, ctx: c.contextLength },
    { layers: 16, queryHeads: 32, kvHeads: 8, headDim: 64, ctx: 131072 });
  assert.equal(K.attentionKind(c.queryHeads, c.kvHeads), "GQA");
  // matches the published Llama 3.2 1B shape: 32 KiB of fp16 KV cache per token
  assert.equal(K.kvCacheBytes({ ...c, tokens: 1 }), 2 * 16 * 8 * 64 * 2);
});

test("parseModelInfo uses key_length when given, and handles per-layer lists", () => {
  const c = O.parseModelInfo({ model_info: {
    "general.architecture": "gemma3", "gemma3.block_count": 34, "gemma3.attention.head_count": 8,
    "gemma3.attention.head_count_kv": [4, 4, 4], "gemma3.attention.key_length": 256, "gemma3.embedding_length": 2560,
    "gemma3.context_length": 131072, "gemma3.attention.sliding_window": 1024 } });
  assert.equal(c.headDim, 256);
  assert.equal(c.kvHeads, 4);
  assert.equal(c.slidingWindow, 1024);
  assert.equal(O.parseModelInfo({ model_info: {} }), null);
});

test("timings handles new (cached count) and old Ollama reports", () => {
  const nu = O.timings({ prompt_eval_count: 100, prompt_eval_cached_count: 90, prompt_eval_duration: 5e6, eval_count: 4, eval_duration: 8e7 });
  assert.deepEqual([nu.promptTokens, nu.cachedTokens, nu.computedTokens, nu.promptMs, nu.decodeMs], [100, 90, 10, 5, 80]);
  const old = O.timings({ prompt_eval_count: 10, prompt_eval_duration: 5e6 });
  assert.deepEqual([old.cachedTokens, old.computedTokens], [null, 10]);
});

test("connects, lists models and reads the config", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  assert.equal(await c.version(), "0.0.0-fake");
  assert.deepEqual((await c.listModels()).map((m) => m.name), [MODEL]);
  assert.equal((await c.modelConfig(MODEL)).layers, 16);
});

for (const reportCached of [true, false]) {
  test(`prefix caching: the second run computes only the new tokens (${reportCached ? "new" : "old"} Ollama)`, async () => {
    const fetch = fakeFetch({ reportCached });
    const c = O.createClient({ fetch });
    const { cold, warm } = await c.cacheExperiment(MODEL, LONG);
    const full = fetch.engine.tokens(LONG).length;
    // first run computes everything (except the shared <bos> start token)
    assert.ok(cold.computedTokens >= full - 1, `cold computed ${cold.computedTokens} of ${full}`);
    assert.ok(warm.computedTokens <= 6, `warm computed ${warm.computedTokens}`); // only the new words
    assert.ok(warm.promptMs * 10 < cold.promptMs, "warm prompt is >10x faster");
  });
}

test("speedTest: prefill is much faster per token than decode", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  const s = await c.speedTest(MODEL, LONG, 20);
  assert.equal(s.decodeTokens, 20);
  assert.ok(s.prefillTps > s.decodeTps * 5, `${s.prefillTps} vs ${s.decodeTps}`);
});

test("errors are readable", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  await assert.rejects(c.modelConfig("missing:7b"), /HTTP 404: model 'missing:7b' not found/);
});
