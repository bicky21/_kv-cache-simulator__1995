/**
 * A fake Ollama for tests (no dependencies). It behaves like the real one
 * where it matters for this project:
 *  - /api/version, /api/tags, /api/show (with model_info), /api/generate
 *  - PREFIX CACHING: tokens shared with the start of the previous prompt
 *    are read from the cache (reported as prompt_eval_cached_count, like
 *    newer Ollama versions) and cost no prompt time
 *  - prefill is fast per token (parallel), decode is slow per token
 *  - CORS like Ollama: localhost origins allowed, others need allowedOrigins
 * Tokens here are simply words and punctuation: good enough for tests.
 */
const http = require("http");

const MODEL = "fake-llama:1b";
const SHOW = {
  details: { family: "llama", parameter_size: "1.2B", quantization_level: "Q8_0" },
  model_info: {
    "general.architecture": "llama",
    "general.parameter_count": 1235814400,
    "llama.block_count": 16,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "llama.embedding_length": 2048,
    "llama.context_length": 131072,
  },
};
const PREFILL_NS = 2e6;  // 2 ms per uncached prompt token
const DECODE_NS = 25e6;  // 25 ms per generated token

function makeEngine({ reportCached = true } = {}) {
  let last = [];
  const tok = (s) => ["<bos>", ...(String(s).match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu) || [])];
  return {
    tokens: tok,
    generate({ prompt, options = {} }) {
      const t = tok(prompt);
      let shared = 0;
      while (shared < t.length && shared < last.length && t[shared] === last[shared]) shared++;
      shared = Math.min(shared, t.length - 1); // the last token is always recomputed
      last = t;
      const n = Math.max(1, options.num_predict || 1);
      const computed = t.length - shared;
      return {
        done: true, response: "x".repeat(n),
        prompt_eval_count: reportCached ? t.length : computed,
        ...(reportCached ? { prompt_eval_cached_count: shared } : {}),
        prompt_eval_duration: computed * PREFILL_NS,
        eval_count: n, eval_duration: n * DECODE_NS, load_duration: 0,
      };
    },
  };
}

function route(engine, method, path, body) {
  if (path === "/api/version") return [200, { version: "0.0.0-fake" }];
  if (path === "/api/tags") return [200, { models: [{ name: MODEL, size: 1.3e9 }] }];
  if (path === "/api/show") return body.model === MODEL ? [200, SHOW] : [404, { error: `model '${body.model}' not found` }];
  if (path === "/api/generate") return body.model === MODEL ? [200, engine.generate(body)] : [404, { error: `model '${body.model}' not found` }];
  return [404, { error: "not found" }];
}

/** fetch() replacement for unit tests. */
function fakeFetch(opts) {
  const engine = makeEngine(opts);
  const fn = async (url, o = {}) => {
    const [status, obj] = route(engine, o.method || "GET", new URL(url).pathname, o.body ? JSON.parse(o.body) : {});
    return { ok: status < 400, status, json: async () => obj };
  };
  fn.engine = engine;
  return fn;
}

/** Real HTTP server for browser tests. */
function startServer({ port = 11434, allowedOrigins = [] } = {}) {
  const engine = makeEngine();
  const ok = (o) => !o || /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(o) || allowedOrigins.includes(o);
  const server = http.createServer((req, res) => {
    const origin = req.headers.origin;
    if (origin && !ok(origin)) { res.writeHead(403); res.end(); return; }
    if (origin) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Access-Control-Allow-Headers", "Content-Type");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    }
    if (req.method === "OPTIONS") { res.writeHead(204); res.end(); return; }
    let data = "";
    req.on("data", (c) => (data += c));
    req.on("end", () => {
      const [status, obj] = route(engine, req.method, req.url, data ? JSON.parse(data) : {});
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(JSON.stringify(obj));
    });
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve(server)));
}

module.exports = { MODEL, SHOW, makeEngine, fakeFetch, startServer };

if (require.main === module) {
  startServer({ port: +(process.argv[2] || 11434) }).then(() => console.log("fake Ollama running"));
}
