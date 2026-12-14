/**
 * KV Cache Simulator: browser UI.
 * All simulation logic lives in js/core.js (global `KVCore`); this file only
 * reads controls, keeps the list of states (for undo) and draws them.
 */
(function () {
  "use strict";
  const K = window.KVCore;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  /* ------------------------------------------------------------------ */
  /* Simulator                                                           */
  /* ------------------------------------------------------------------ */
  const ui = { useCache: true, timer: null, states: [] };
  const current = () => ui.states[ui.states.length - 1];

  function newSimulation() {
    stopPlay();
    const tokens = K.tokenize($("sentence").value);
    if (tokens.length < 2) {
      $("promptMsg").textContent = "Please type a sentence with at least 2 words.";
      return false;
    }
    const plen = Math.min(+$("plen").value, tokens.length - 1);
    ui.states = [K.createState({ tokens, promptLength: plen, policy: $("pol").value, budget: +$("bud").value })];
    ui.full = K.runToEnd(ui.states[0]); // the whole run, for the graph's "where it's heading" lines
    const cut = K.tokenize($("sentence").value, Infinity).length > tokens.length;
    $("promptMsg").textContent =
      `${tokens.length} tokens loaded. The first ${plen} are the prompt; the model "generates" the rest.` +
      (cut ? ` (Only the first ${K.MAX_TOKENS} tokens are used.)` : "");
    render();
    return true;
  }

  function next() {
    const s = current();
    if (K.isDone(s)) { stopPlay(); return; }
    ui.states.push(K.step(s));
    render();
  }
  function back() {
    stopPlay();
    if (ui.states.length > 1) { ui.states.pop(); render(); }
  }
  function stopPlay() {
    clearInterval(ui.timer);
    ui.timer = null;
    $("play").textContent = "Auto play";
    $("play").classList.remove("on");
  }
  function togglePlay() {
    if (ui.timer) { stopPlay(); return; }
    if (K.isDone(current())) ui.states = [ui.states[0]];
    $("play").textContent = "Pause";
    $("play").classList.add("on");
    next();
    ui.timer = setInterval(next, +$("speed").value);
  }

  function tokenRow(s) {
    return s.tokens.map((w, i) => {
      let cls, label;
      if (i >= s.processed) { cls = "fut"; label = "not yet"; }
      else if (!ui.useCache) { cls = "now"; label = "recomputed"; }
      else if (s.lastNew.includes(i)) { cls = "now"; label = "K,V computed"; }
      else if (s.cache.includes(i)) { cls = "cached"; label = "from cache"; }
      else { cls = "gone"; label = "evicted"; }
      const tag = i < s.promptLength ? "prompt" : "#" + i;
      return `<div class="tk ${cls}"><b>${esc(w)}</b><i>${tag}</i><i>${label}</i></div>`;
    }).join("");
  }

  function cacheColumns(s) {
    // Without a cache the model attends to every token (all recomputed).
    const visible = ui.useCache ? s.cache.slice() : Array.from({ length: s.processed }, (_, i) => i);
    const weights = K.attentionWeights(s.processed - 1, visible);
    const maxW = Math.max(...weights, 1e-9);
    const vec = (id, salt) => K.fakeVector(id, salt).map((v) => `<span style="height:${15 + v * 85}%"></span>`).join("");
    return visible.map((id, k) => {
      const isNew = ui.useCache ? s.lastNew.includes(id) : true;
      return `<div class="col${isNew ? " new" : ""}">
        <div class="att" title="${Math.round(weights[k] * 100)}% attention"><small>${Math.round(weights[k] * 100)}%</small><span style="height:${(weights[k] / maxW) * 52}px"></span></div>
        <b title="${esc(s.tokens[id])}">${esc(s.tokens[id])}</b>
        <div class="vec" title="Key vector">${vec(id, 1)}</div>
        <div class="vec" title="Value vector">${vec(id, 7)}</div>
        <em>K / V</em></div>`;
    }).join("");
  }

  function explanation(s) {
    const last = s.history[s.history.length - 1];
    const q = (i) => `“${esc(s.tokens[i])}”`;
    if (!last) {
      const prompt = s.tokens.slice(0, s.promptLength).map(esc).join(" ");
      return `Ready. The prompt is “${prompt}”. Press <b>Next token</b> (or the → key) to run the <b>prefill</b>.`;
    }
    let t;
    if (last.phase === "prefill") {
      t = `<b>Prefill.</b> All ${s.promptLength} prompt tokens go through the model together, in one parallel pass. Their K and V are computed once and ${ui.useCache ? "saved in the cache" : "used, then thrown away"}.`;
    } else {
      const n = s.history.length - 1;
      t = ui.useCache
        ? `<b>Decode step ${n}:</b> new token ${q(last.tokenIndex)}. Only its K and V are computed (1). Its Query is compared with the ${s.cache.length} cached Keys to decide what to pay attention to.`
        : `<b>Decode step ${n}:</b> new token ${q(last.tokenIndex)}. With no cache, the model recomputes K and V for all ${s.processed} tokens, even though ${s.processed - 1} of them haven't changed.`;
    }
    if (ui.useCache && s.evicted.length) {
      t += ` <b>Evicted:</b> ${s.evicted.map(q).join(", ")}, to stay within the budget of ${s.budget}. The model can't attend to ${s.evicted.length > 1 ? "them" : "it"} anymore.`;
    }
    if (K.isDone(s)) {
      const pct = Math.round((1 - s.totalWith / s.totalWithout) * 100);
      t += ` <b>Done.</b> The cache saved ${pct}% of the K,V work. Change a setting and press Reset to compare.`;
    }
    return t;
  }

  /** Live line graph: running totals with vs without cache, plus the full-run projection. */
  function drawGraph(s) {
    const svg = $("live");
    const W = svg.clientWidth || 600, H = 280, L = 44, R = 64, T = 16, B = 30;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const full = K.cumulativeSeries(ui.full);
    const cur = K.cumulativeSeries(s);
    const n = full.length;
    const ymax = full[n - 1].without;
    const x = (i) => L + (n > 1 ? i / (n - 1) : 0) * (W - L - R);
    const y = (v) => T + (1 - v / ymax) * (H - T - B);
    const path = (pts, key) => pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p[key]).toFixed(1)}`).join("");

    let g = "";
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const v = Math.round(ymax * f);
      g += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>` +
        `<text class="tx" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    }
    const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor((W - L - R) / 36))));
    full.forEach((_, i) => {
      if (i % every === 0 || i === n - 1) {
        g += `<text class="tx" x="${x(i)}" y="${H - 8}" text-anchor="middle">${i === 0 ? "pre" : i}</text>`;
      }
    });
    g += `<text class="tx" x="${W - R + 10}" y="${H - 8}">step</text>`;
    g += `<path class="ghost" d="${path(full, "without")}"/><path class="ghost" d="${path(full, "with")}"/>`;

    if (cur.length) {
      g += `<path class="lo" d="${path(cur, "without")}"/>` +
        `<path class="lwo" d="${path(cur, "with")}"/><path class="lw" d="${path(cur, "with")}"/>`;
      const i = cur.length - 1, p = cur[i];
      const yo = y(p.without), yw = y(p.with);
      const gap = Math.abs(yw - yo) < 16 ? 16 : 0; // keep the two labels apart
      g += `<circle class="po" cx="${x(i)}" cy="${yo}" r="5"/>` +
        `<text class="tv" x="${x(i) + 9}" y="${yo + 4 - gap / 2}">${p.without}</text>` +
        `<circle class="pw" cx="${x(i)}" cy="${yw}" r="5"/>` +
        `<text class="tv" x="${x(i) + 9}" y="${yw + 4 + gap / 2}">${p.with}</text>`;
    }
    svg.innerHTML = g;

    const last = cur[cur.length - 1];
    $("liveNote").innerHTML = !last
      ? `The dashed lines show where this sentence will end up: <b>${full[n - 1].with}</b> computations with the cache vs <b>${ymax}</b> without. Press <b>Next token</b> to draw the real lines.`
      : `After ${cur.length === 1 ? "prefill" : `decode step ${cur.length - 1}`}: without a cache the model has done <b>${(last.without / last.with).toFixed(1)}×</b> more work (${last.without} vs ${last.with}). ` +
        `The yellow line (with cache) rises by 1 per step, a straight line. The other line (no cache) rises more every step, a curve of about n²/2.`;
  }

  function render() {
    const s = current();
    drawGraph(s);
    const last = s.history[s.history.length - 1];

    $("toks").innerHTML = tokenRow(s);
    $("cTitle").textContent = ui.useCache ? "The KV cache" : "No cache: rebuilt every step";
    $("cSub").textContent = !last
      ? "Empty. Nothing has been processed yet."
      : ui.useCache
        ? "Each column is one token. Yellow = added this step, grey = reused."
        : `Nothing is stored. All ${s.processed} tokens' K and V were just computed again, then thrown away.`;
    $("cols").innerHTML = s.processed ? cacheColumns(s) : "";
    $("say").innerHTML = explanation(s);

    // stats
    $("sNow").textContent = last ? (ui.useCache ? last.computedWith : last.computedWithout) : 0;
    $("sRead").textContent = last && ui.useCache ? `${last.reused} read from cache` : "0 read from cache";
    $("tW").textContent = s.totalWith;
    $("tO").textContent = s.totalWithout;
    $("bW").style.width = (s.totalWithout ? (s.totalWith / s.totalWithout) * 100 : 0) + "%";
    $("bO").style.width = (s.totalWithout ? 100 : 0) + "%";
    $("saved").textContent = s.totalWithout
      ? `The cache saved ${s.totalWithout - s.totalWith} computations (${Math.round((1 - s.totalWith / s.totalWithout) * 100)}%).`
      : "";
    $("slots").textContent = ui.useCache ? s.cache.length : 0;

    // history chart
    const maxCost = Math.max(1, ...s.history.map((h) => h.computedWithout));
    $("hist").innerHTML = s.history.map((h) =>
      `<div class="hc" title="${esc(s.tokens[h.tokenIndex])}: ${h.computedWith} with cache, ${h.computedWithout} without">` +
      `<span class="w" style="height:${(h.computedWith / maxCost) * 100}%"></span>` +
      `<span style="height:${(h.computedWithout / maxCost) * 100}%"></span></div>`).join("");
    $("hx").innerHTML = s.history.map((h, i) => `<span>${i === 0 ? "pre" : i}</span>`).join("");

    // controls state
    $("back").disabled = ui.states.length < 2;
    $("step").disabled = K.isDone(s);
    const noBudget = !ui.useCache || $("pol").value === "none";
    $("bud").disabled = noBudget;
    $("budL").style.opacity = noBudget ? 0.45 : 1;
  }

  function setMode(on) {
    ui.useCache = on;
    $("mOn").classList.toggle("on", on);
    $("mOff").classList.toggle("on", !on);
    $("mOn").setAttribute("aria-pressed", on);
    $("mOff").setAttribute("aria-pressed", !on);
    $("pol").disabled = !on;
    render();
  }

  $("promptForm").addEventListener("submit", (e) => { e.preventDefault(); newSimulation(); });
  $("step").addEventListener("click", () => { stopPlay(); next(); });
  $("back").addEventListener("click", back);
  $("play").addEventListener("click", togglePlay);
  $("reset").addEventListener("click", newSimulation);
  $("speed").addEventListener("change", () => { if (ui.timer) { stopPlay(); togglePlay(); } });
  $("mOn").addEventListener("click", () => setMode(true));
  $("mOff").addEventListener("click", () => setMode(false));
  $("pol").addEventListener("change", newSimulation);
  $("bud").addEventListener("change", newSimulation);
  $("plen").addEventListener("change", newSimulation);
  document.addEventListener("keydown", (e) => {
    if (/INPUT|SELECT|TEXTAREA|BUTTON|SUMMARY/.test(e.target.tagName)) return;
    if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); stopPlay(); next(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); back(); }
  });

  newSimulation();
  const graphResize = new ResizeObserver(() => drawGraph(current()));
  graphResize.observe($("live"));

  /* ------------------------------------------------------------------ */
  /* Memory calculator                                                   */
  /* ------------------------------------------------------------------ */
  const FIELDS = [
    { key: "layers", label: "Layers", min: 1, max: 128, step: 1 },
    { key: "queryHeads", label: "Query heads", min: 1, max: 128, step: 1 },
    { key: "headDim", label: "Head size", min: 32, max: 256, step: 32 },
    { key: "tokens", label: "Context (tokens)", min: 256, max: 131072, step: 256 },
    { key: "batch", label: "Batch (users)", min: 1, max: 64, step: 1 },
  ];
  let M = { ...K.MODEL_PRESETS["Llama 3 8B"], batch: 1 };

  $("presets").innerHTML = Object.keys(K.MODEL_PRESETS).map((name) => `<button type="button" data-p="${esc(name)}">${esc(name)}</button>`).join("");
  $("fields").innerHTML = FIELDS.map((f) =>
    `<label class="f"><span>${f.label}</span><input type="range" id="r_${f.key}" min="${f.min}" max="${f.max}" step="${f.step}"><output id="o_${f.key}"></output></label>`).join("");

  function calc() {
    const divs = K.divisors(M.queryHeads);
    if (!divs.includes(M.kvHeads)) M.kvHeads = divs.filter((d) => d <= M.kvHeads).pop() || 1;
    FIELDS.forEach((f) => { $("r_" + f.key).value = M[f.key]; $("o_" + f.key).textContent = M[f.key].toLocaleString(); });
    $("kvh").innerHTML = divs.map((d) => `<option${d === M.kvHeads ? " selected" : ""}>${d}</option>`).join("");

    const bytesPerValue = +$("dt").value;
    const total = K.kvCacheBytes({ ...M, bytesPerValue });
    const perToken = K.kvCacheBytes({ ...M, tokens: 1, batch: 1, bytesPerValue });
    const kind = K.attentionKind(M.queryHeads, M.kvHeads);
    $("kind").textContent = kind;
    $("gb").textContent = K.formatBytes(total);
    const kindText = kind === "MHA" ? "MHA: every head has its own K,V"
      : kind === "MQA" ? "MQA: all heads share one K,V"
      : `GQA: ${M.queryHeads / M.kvHeads} query heads share each K,V`;
    $("per").textContent = `${K.formatBytes(perToken)} per token · ${kindText}`;
    $("fx").textContent = `2 (K and V) × ${M.layers} layers × ${M.kvHeads} KV heads × ${M.headDim} head size × ` +
      `${M.tokens.toLocaleString()} tokens × ${M.batch} batch × ${bytesPerValue} bytes = ${K.formatBytes(total)}`;
    $("gpu").innerHTML = [8, 24, 80].map((g) => {
      const pct = (total / (g * 1e9)) * 100;
      return `<div><span>${g} GB GPU</span><div class="bar${pct <= 100 ? " w" : ""}"><span style="width:${Math.min(pct, 100)}%"></span></div>` +
        `<span>${pct > 100 ? "won't fit" : (pct < 1 ? "<1%" : Math.round(pct) + "%")}</span></div>`;
    }).join("");
  }
  FIELDS.forEach((f) => $("r_" + f.key).addEventListener("input", (e) => { M[f.key] = +e.target.value; calc(); }));
  $("kvh").addEventListener("change", (e) => { M.kvHeads = +e.target.value; calc(); });
  $("dt").addEventListener("change", calc);
  $("presets").addEventListener("click", (e) => {
    const p = e.target.dataset && e.target.dataset.p;
    if (p) { M = { ...K.MODEL_PRESETS[p], batch: M.batch }; calc(); }
  });
  calc();

  /* ------------------------------------------------------------------ */
  /* Quiz                                                                */
  /* ------------------------------------------------------------------ */
  const QUIZ = [
    { q: "What does the KV cache store?",
      a: ["Keys and Values of earlier tokens", "The model's weights", "The Queries of earlier tokens", "The final output text"], c: 0,
      why: "It stores each processed token's Key and Value vectors, for every layer." },
    { q: "Why don't we cache the Queries too?",
      a: ["A token's Query is only needed in the step that token is processed", "Queries are too big", "Queries change every step", "Caching them is against the rules"], c: 0,
      why: "Only the newest token asks the question. Old Queries are never used again, but old Keys and Values are." },
    { q: "With the cache ON, how many tokens' K,V are computed in each decode step?",
      a: ["1", "All tokens so far", "The prompt length", "Zero"], c: 0,
      why: "Just the new token. Everything else is read from the cache." },
    { q: "Which change shrinks the cache WITHOUT throwing tokens away?",
      a: ["Grouped-query attention (fewer KV heads)", "A longer context", "A bigger batch", "Adding layers"], c: 0,
      why: "GQA lets several query heads share one K,V head. Quantization (int8 or int4) also works." },
    { q: "What's the downside of a sliding-window cache?",
      a: ["The model can't attend to tokens that dropped out", "It uses more memory", "It makes every step recompute everything", "It changes the prompt"], c: 0,
      why: "Evicted tokens are gone, so facts from early in the text can be forgotten. Attention sinks help keep the model stable." },
  ];
  // Shuffle answers deterministically so the right one isn't always first.
  const order = (n, seed) => Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.sin(seed * 7 + a * 3) - Math.sin(seed * 7 + b * 3));
  let score = 0, answered = 0;
  $("quiz").innerHTML = QUIZ.map((item, qi) =>
    `<li><p>${item.q}</p><div class="opts">${order(item.a.length, qi + 1).map((ai) =>
      `<button type="button" data-q="${qi}" data-a="${ai}">${item.a[ai]}</button>`).join("")}</div><div class="why" id="why${qi}"></div></li>`).join("");
  $("quiz").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const qi = +b.dataset.q, ai = +b.dataset.a, item = QUIZ[qi];
    const group = b.parentElement;
    if (group.dataset.done) return;
    group.dataset.done = "1";
    answered++;
    if (ai === item.c) score++;
    group.querySelectorAll("button").forEach((x) => {
      x.disabled = true;
      if (+x.dataset.a === item.c) x.classList.add("right");
      else if (x === b) x.classList.add("wrong");
    });
    $("why" + qi).textContent = (ai === item.c ? "Correct. " : "Not quite. ") + item.why;
    $("score").textContent = `Score: ${score} / ${answered}` + (answered === QUIZ.length ? (score === QUIZ.length ? ". Perfect!" : ". Reload the page to try again.") : "");
  });

  /* ------------------------------------------------------------------ */
  /* Glossary                                                            */
  /* ------------------------------------------------------------------ */
  const GLOSSARY = [
    ["Token", "A piece of text the model reads or writes, often a word or part of a word."],
    ["Attention", "How a token decides which earlier tokens matter: score = softmax(Q · Kᵀ / √d), then a weighted mix of the Values."],
    ["Query (Q)", "The new token's question: “what am I looking for?”"],
    ["Key (K)", "Each token's label: “what do I contain?” Queries are compared against Keys."],
    ["Value (V)", "The information a token passes on when it gets attention."],
    ["Prefill", "The first pass, which processes the whole prompt in parallel and fills the cache. It decides time-to-first-token."],
    ["Decode", "Every later step: one new token, reusing the cache. It decides tokens per second."],
    ["Eviction", "Removing entries when the cache is over budget. Saves memory but loses information."],
    ["Attention sink", "The first few tokens get lots of attention in most models. Keeping them makes window eviction much more stable (StreamingLLM, 2023)."],
    ["MHA / GQA / MQA", "Multi-head, grouped-query and multi-query attention: how many K,V heads are stored per layer. Fewer K,V heads means a smaller cache."],
    ["Quantization", "Storing numbers with fewer bits (int8, int4) to shrink memory, at a small cost in accuracy."],
    ["PagedAttention", "vLLM's trick of storing the cache in fixed-size blocks like OS memory pages, so memory isn't wasted and prefixes can be shared."],
  ];
  $("gloss").innerHTML = GLOSSARY.map(([t, d]) => `<details><summary>${t}</summary><p class="small">${d}</p></details>`).join("");
})();
