/**
 * KV Cache Simulator: tiny Ollama client.
 *
 * Lets the page measure the KV cache of a model running on your own
 * computer with Ollama:
 *  - modelConfig(): reads layers / heads / KV heads / head size from
 *    /api/show, so the real KV-cache size can be calculated
 *  - cacheExperiment(): sends the same long prompt twice. The second
 *    time, Ollama reuses the KV cache it built the first time (prefix
 *    caching), so it only computes the few new tokens
 *  - speedTest(): prefill speed (whole prompt at once) vs decode speed
 *    (one token at a time)
 *
 * Ollama reports times in nanoseconds; this client converts them to ms.
 * `fetch` is injected so tests can use a fake Ollama.
 * Browser: global `KVOllama`.  Node: require("./js/ollama.js").
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.KVOllama = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DEFAULT_URL = "http://localhost:11434";
  const RESET_PROMPT = "\u0007\u0007"; // starts with characters real text never starts with

  function normalizeUrl(url) {
    let u = String(url || "").trim() || DEFAULT_URL;
    if (!/^https?:\/\//i.test(u)) u = "http://" + u;
    return u.replace(/\/+$/, "");
  }

  /** Shell commands that let a website's origin call Ollama, per OS. */
  function originCommands(origin) {
    const o = origin && origin !== "null" ? origin : "*";
    return {
      linux: `sudo systemctl edit ollama\n# add these two lines, then save:\n[Service]\nEnvironment="OLLAMA_ORIGINS=${o}"\n\nsudo systemctl restart ollama`,
      mac: `launchctl setenv OLLAMA_ORIGINS "${o}"\n# then quit Ollama from the menu bar and open it again`,
      windows: `# PowerShell (permanent):
setx OLLAMA_ORIGINS "${o}"
# then quit Ollama from the system tray and open it again

# Or just this once: quit Ollama from the tray first, then
$env:OLLAMA_ORIGINS="${o}"; ollama serve`,
      once: `# First quit the Ollama app if it is running, then:

# Linux / macOS (Terminal)
OLLAMA_ORIGINS="${o}" ollama serve

# Windows (PowerShell)
$env:OLLAMA_ORIGINS="${o}"; ollama serve`,
    };
  }

  /** A number, or the largest of a per-layer list (some models vary by layer). */
  const num = (v) => (Array.isArray(v) ? Math.max(...v.filter((n) => typeof n === "number")) : v);

  /**
   * Turn /api/show's model_info into the numbers the KV-cache formula needs.
   * Returns null when the model doesn't report them (e.g. embedding models).
   */
  function parseModelInfo(show, fileSize = 0) {
    const info = (show && show.model_info) || {};
    const arch = info["general.architecture"];
    if (!arch) return null;
    const get = (k) => num(info[`${arch}.${k}`]);
    const layers = get("block_count");
    const queryHeads = get("attention.head_count");
    const kvHeads = get("attention.head_count_kv") || queryHeads;
    const embedding = get("embedding_length");
    const headDim = get("attention.key_length") || (embedding && queryHeads ? embedding / queryHeads : undefined);
    if (![layers, queryHeads, kvHeads, headDim].every((v) => typeof v === "number" && v > 0)) return null;
    return {
      arch,
      layers, queryHeads, kvHeads, headDim,
      contextLength: get("context_length") || 4096,
      slidingWindow: get("attention.sliding_window") || 0,
      params: info["general.parameter_count"] || 0,
      fileSize,
      quantization: (show.details && show.details.quantization_level) || "",
    };
  }

  /** Normalize one /api/generate result (times in ms). */
  function timings(r) {
    const total = r.prompt_eval_count || 0;
    const cached = typeof r.prompt_eval_cached_count === "number" ? r.prompt_eval_cached_count : null;
    // Newer Ollama: prompt_eval_count = all prompt tokens, plus a separate cached count.
    // Older Ollama: prompt_eval_count already leaves out cached tokens.
    const computed = cached !== null && total >= cached ? total - cached : total;
    return {
      promptTokens: total,
      cachedTokens: cached,
      computedTokens: computed,
      promptMs: (r.prompt_eval_duration || 0) / 1e6,
      decodeTokens: r.eval_count || 0,
      decodeMs: (r.eval_duration || 0) / 1e6,
      loadMs: (r.load_duration || 0) / 1e6,
    };
  }

  function createClient({ baseUrl = DEFAULT_URL, fetch: fetchFn, timeoutMs = 300000 } = {}) {
    const f = fetchFn || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    if (!f) throw new Error("No fetch available");
    const base = normalizeUrl(baseUrl);

    async function call(path, body) {
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
      try {
        const res = await f(base + path, body === undefined ? { signal: ctrl && ctrl.signal } : {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body), signal: ctrl && ctrl.signal,
        });
        if (!res.ok) {
          let msg = `HTTP ${res.status}`;
          try { const j = await res.json(); if (j && j.error) msg += `: ${j.error}`; } catch (e) { /* not JSON */ }
          const err = new Error(msg);
          err.status = res.status;
          throw err;
        }
        return await res.json();
      } finally {
        if (timer) clearTimeout(timer);
      }
    }

    const generate = async (model, prompt, numPredict = 1) => timings(await call("/api/generate", {
      model, prompt, raw: true, stream: false, options: { num_predict: numPredict, temperature: 0 },
    }));

    return {
      baseUrl: base,
      async version() { return (await call("/api/version")).version || "unknown"; },

      async listModels() {
        const r = await call("/api/tags");
        return (r.models || []).slice().sort((a, b) => (a.size || 0) - (b.size || 0))
          .map((m) => ({ name: m.name || m.model, size: m.size || 0 }));
      },

      /** The model's real shape (layers, heads...) for the KV-cache formula. */
      async modelConfig(model, fileSize = 0) {
        return parseModelInfo(await call("/api/show", { model }), fileSize);
      },

      generate,

      /**
       * Prefix caching, for real: run a long prompt once (cold cache), then
       * the same prompt plus a few words (warm cache). Ollama reuses the KV
       * cache of the shared start, so the second run computes far fewer tokens.
       */
      async cacheExperiment(model, text, extra = " What happened next?") {
        await generate(model, RESET_PROMPT); // make sure nothing useful is cached
        const cold = await generate(model, text);
        const warm = await generate(model, text + extra);
        return { cold, warm };
      },

      /** Prefill (whole prompt in parallel) vs decode (one token at a time). */
      async speedTest(model, text, decodeTokens = 48) {
        await generate(model, RESET_PROMPT);
        const r = await generate(model, text, decodeTokens);
        return {
          ...r,
          prefillTps: r.promptMs > 0 ? r.computedTokens / (r.promptMs / 1000) : 0,
          decodeTps: r.decodeMs > 0 ? r.decodeTokens / (r.decodeMs / 1000) : 0,
        };
      },
    };
  }

  return Object.freeze({ DEFAULT_URL, RESET_PROMPT, normalizeUrl, originCommands, parseModelInfo, timings, createClient });
});
