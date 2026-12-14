/**
 * KV Cache Simulator: core logic.
 *
 * Pure functions only (no DOM), so they can be unit-tested with Node
 * (`node --test tests/`) and reused by the browser UI in js/app.js.
 *
 * Works in two environments:
 *   - Browser: exposes a global `KVCore` object (plain <script> tag, so the
 *     page also works when opened straight from disk with file://).
 *   - Node:    `const KVCore = require("./js/core.js")`.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.KVCore = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Longest text the simulator accepts (about 3-4 pages of prose). */
  const MAX_TOKENS = 2000;
  /** Eviction policies the simulator understands. */
  const POLICIES = ["none", "window", "sinks"];
  /** How many "attention sink" tokens the sinks policy always keeps. */
  const SINK_TOKENS = 2;

  const range = (start, end) => Array.from({ length: end - start }, (_, i) => start + i);
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  /**
   * Very small word-level tokenizer for teaching purposes.
   * Real LLMs use sub-word tokenizers (BPE); words are easier to follow.
   * @param {string} text
   * @param {number} [limit=MAX_TOKENS] max tokens to return (Infinity for all)
   * @returns {string[]}
   */
  function tokenize(text, limit = MAX_TOKENS) {
    const parts = String(text).match(/[\p{L}\p{N}'’-]+|[^\s\p{L}\p{N}]/gu) || [];
    return parts.slice(0, limit);
  }

  /**
   * Decide which token ids stay in the cache once it is over budget.
   * @param {number[]} ids     token ids in the cache, oldest first
   * @param {"none"|"window"|"sinks"} policy
   * @param {number} budget    max tokens the cache may hold
   * @returns {number[]} kept ids, oldest first
   */
  function applyEviction(ids, policy, budget) {
    if (!POLICIES.includes(policy)) throw new Error(`Unknown eviction policy: ${policy}`);
    if (policy === "none" || ids.length <= budget) return ids.slice();
    if (policy === "window") return ids.slice(-budget);
    // "sinks": keep the first few tokens forever + a recent window (StreamingLLM)
    const sinks = Math.min(SINK_TOKENS, budget - 1);
    return ids.slice(0, sinks).concat(ids.slice(-(budget - sinks)));
  }

  /**
   * Create a fresh simulation. State objects are frozen; `step` returns a new
   * one, which makes undo trivial (keep the old states in an array).
   */
  function createState({ tokens, promptLength = 3, policy = "none", budget = 6 } = {}) {
    if (!Array.isArray(tokens) || tokens.length < 2) {
      throw new Error("A simulation needs at least 2 tokens.");
    }
    if (!POLICIES.includes(policy)) throw new Error(`Unknown eviction policy: ${policy}`);
    return Object.freeze({
      tokens: Object.freeze(tokens.slice()),
      promptLength: clamp(Math.floor(promptLength), 1, tokens.length - 1),
      policy,
      budget: Math.max(2, Math.floor(budget)),
      processed: 0,               // how many tokens have gone through the model
      cache: Object.freeze([]),   // token ids whose K,V are stored
      lastNew: Object.freeze([]), // ids processed in the latest step
      evicted: Object.freeze([]), // ids evicted in the latest step
      history: Object.freeze([]), // one entry per step
      totalWith: 0,               // K,V computations so far WITH a cache
      totalWithout: 0,            // ... and WITHOUT a cache
    });
  }

  const isDone = (s) => s.processed >= s.tokens.length;

  /**
   * Advance one step.
   *  - First step = PREFILL: the whole prompt goes through at once.
   *  - Later steps = DECODE: one new token each.
   * Costs count "tokens whose K and V had to be computed this step".
   */
  function step(s) {
    if (isDone(s)) return s;

    const prefill = s.processed === 0;
    const newIds = prefill ? range(0, s.promptLength) : [s.processed];
    const processed = s.processed + newIds.length;

    // With a cache: compute only the new tokens.
    const costWith = newIds.length;
    // Without a cache: recompute every token seen so far.
    const costWithout = processed;

    const candidate = s.cache.concat(newIds);
    const cache = applyEviction(candidate, s.policy, s.budget);
    // Sets keep each step fast even with thousands of cached tokens
    const kept = new Set(cache);
    const evicted = candidate.filter((id) => !kept.has(id));
    const fresh = new Set(newIds);

    const entry = Object.freeze({
      phase: prefill ? "prefill" : "decode",
      tokenIndex: processed - 1,
      computedWith: costWith,
      computedWithout: costWithout,
      reused: cache.reduce((n, id) => n + (fresh.has(id) ? 0 : 1), 0),
      cacheSize: cache.length,
    });

    return Object.freeze({
      ...s,
      processed,
      cache: Object.freeze(cache),
      lastNew: Object.freeze(newIds),
      evicted: Object.freeze(evicted),
      history: Object.freeze(s.history.concat(entry)),
      totalWith: s.totalWith + costWith,
      totalWithout: s.totalWithout + costWithout,
    });
  }

  /**
   * Running totals after each step, for the live graph.
   * @returns {{with:number, without:number}[]} one point per step
   */
  function cumulativeSeries(s) {
    let w = 0, o = 0;
    return s.history.map((h) => {
      w += h.computedWith;
      o += h.computedWithout;
      return { with: w, without: o };
    });
  }

  /** Run a whole simulation to the end (handy for tests and charts). */
  function runToEnd(s) {
    while (!isDone(s)) s = step(s);
    return s;
  }

  /** Advance up to `count` steps (stops early at the end). */
  function stepMany(s, count) {
    for (let i = 0; i < count && !isDone(s); i++) s = step(s);
    return s;
  }

  /** Deterministic pseudo-random number in [0, 1) from two integers. */
  function hash01(a, b) {
    const x = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
    return x - Math.floor(x);
  }

  /**
   * ILLUSTRATIVE attention weights from one query token to a list of keys.
   * Not a real model: a mix of noise, a recency bias and a strong first
   * token ("attention sink"), the patterns real models tend to show.
   * @returns {number[]} weights that sum to 1 (same order as keyIds)
   */
  function attentionWeights(queryIndex, keyIds) {
    if (keyIds.length === 0) return [];
    const scores = keyIds.map(
      (j) => hash01(queryIndex, j) * 1.2 + 2 / (queryIndex - j + 1) + (j === 0 ? 1.3 : 0)
    );
    const max = Math.max(...scores);
    const exps = scores.map((v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  /** Small fake K or V vector (values in 0..1) so the UI has something to draw. */
  function fakeVector(tokenId, salt, dims = 4) {
    return range(0, dims).map((d) => hash01(tokenId + salt, d));
  }

  /**
   * KV cache size in bytes.
   *   2 (K and V) × layers × kvHeads × headDim × tokens × batch × bytesPerValue
   */
  function kvCacheBytes({ layers, kvHeads, headDim, tokens, batch = 1, bytesPerValue = 2 }) {
    const vals = { layers, kvHeads, headDim, tokens, batch, bytesPerValue };
    for (const [k, v] of Object.entries(vals)) {
      if (!(typeof v === "number" && v > 0 && Number.isFinite(v))) {
        throw new Error(`${k} must be a positive number`);
      }
    }
    return 2 * layers * kvHeads * headDim * tokens * batch * bytesPerValue;
  }

  /** Name the attention variant from the head counts. */
  function attentionKind(queryHeads, kvHeads) {
    if (queryHeads % kvHeads !== 0) throw new Error("queryHeads must be divisible by kvHeads");
    if (kvHeads === queryHeads) return "MHA";
    if (kvHeads === 1) return "MQA";
    return "GQA";
  }

  /** Valid KV-head counts for a given number of query heads. */
  function divisors(n) {
    return range(1, n + 1).filter((d) => n % d === 0);
  }

  /** Human-readable size using decimal units (1 GB = 10^9 bytes). */
  function formatBytes(bytes) {
    if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
    if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
    if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`;
    return `${bytes} B`;
  }

  /** Published configs of well-known models (from their config.json files). */
  const MODEL_PRESETS = Object.freeze({
    "GPT-2 small": { layers: 12, queryHeads: 12, kvHeads: 12, headDim: 64, tokens: 1024 },
    "Llama 2 7B": { layers: 32, queryHeads: 32, kvHeads: 32, headDim: 128, tokens: 4096 },
    "Llama 3 8B": { layers: 32, queryHeads: 32, kvHeads: 8, headDim: 128, tokens: 8192 },
    "Llama 3 70B": { layers: 80, queryHeads: 64, kvHeads: 8, headDim: 128, tokens: 32768 },
  });

  return Object.freeze({
    MAX_TOKENS, POLICIES, SINK_TOKENS, MODEL_PRESETS,
    tokenize, applyEviction, createState, step, stepMany, isDone, runToEnd, cumulativeSeries,
    attentionWeights, fakeVector, kvCacheBytes, attentionKind, divisors, formatBytes,
  });
});
