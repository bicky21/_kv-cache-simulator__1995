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
  const ui = { useCache: true, timer: null, states: [], compact: false };
  const COMPACT_AT = 40;   // above this many tokens, use small token chips
  const MAX_COLS = 40;     // cache columns drawn at most (newest ones)
  const MAX_BARS = 120;    // bars in the cost-per-step chart
  const fmt = (n) => n.toLocaleString();
  const pct = (w) => (w >= 0.1 ? Math.round(w * 100) + "%" : w >= 0.01 ? (w * 100).toFixed(1) + "%" : "<1%");

  const SAMPLE = "Every morning, just as the first golden rays of sunlight began to spread across the horizon, the old fisherman would slowly make his way towards the shore. With his weathered hands gripping the sides of his small wooden boat, he carefully pushed it into the cold, restless sea. The salty ocean breeze brushed against his wrinkled face, while the gentle sound of waves breaking along the shore filled the quiet morning air. Although his body was tired from years of hard work and his fishing boat had grown old, his determination remained strong. He sailed farther into the deep blue waters, carrying his fishing nets, a little food, and a heart full of hope. Every day, he wished that the sea would be generous enough to reward his efforts with a big catch, allowing him to earn enough money to support his family and make a living. Despite the unpredictable weather and the countless difficult days he had experienced, he never gave up, believing that every new sunrise brought another opportunity for a better tomorrow.";
  const current = () => ui.states[ui.states.length - 1];

  function newSimulation() {
    stopPlay();
    const tokens = K.tokenize($("sentence").value);
    if (tokens.length < 2) {
      $("promptMsg").textContent = "Please type some text with at least 2 words.";
      return false;
    }
    const plen = Math.min(+$("plen").value, tokens.length - 1);
    ui.compact = tokens.length > COMPACT_AT;
    delete $("toks").dataset.compact; // new text: rebuild the token chips
    ui.states = [K.createState({ tokens, promptLength: plen, policy: $("pol").value, budget: +$("bud").value })];
    ui.full = K.runToEnd(ui.states[0]); // the whole run, for the graph's "where it's heading" lines
    const cut = K.tokenize($("sentence").value, Infinity).length > tokens.length;
    $("promptMsg").textContent =
      `${tokens.length.toLocaleString()} tokens loaded. The first ${plen} are the prompt; the model "generates" the rest` +
      (tokens.length > 60 ? `. Tip: use +10, Run to end or Turbo speed.` : ".") +
      (cut ? ` Only the first ${K.MAX_TOKENS.toLocaleString()} tokens are used.` : "");
    render();
    return true;
  }

  function next() {
    const s = current();
    if (K.isDone(s)) { stopPlay(); return; }
    ui.states.push(K.step(s));
    render();
  }
  /** Advance several steps at once, keeping every state so Back still works. */
  function jump(count) {
    stopPlay();
    let s = current();
    for (let i = 0; i < count && !K.isDone(s); i++) { s = K.step(s); ui.states.push(s); }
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

  /** CSS class + label for every token in state s. */
  function tokenStates(s) {
    const fresh = new Set(s.lastNew), cached = new Set(s.cache);
    return s.tokens.map((w, i) => {
      let cls, label;
      if (i >= s.processed) { cls = "fut"; label = "not yet"; }
      else if (!ui.useCache) { cls = "now"; label = "recomputed"; }
      else if (fresh.has(i)) { cls = "now"; label = "K,V computed"; }
      else if (cached.has(i)) { cls = "cached"; label = "from cache"; }
      else { cls = "gone"; label = "evicted"; }
      if (i === s.processed - 1) cls += " cur";
      return { cls, label, tag: i < s.promptLength ? "prompt" : "#" + i };
    });
  }

  function drawTokens(s) {
    const box = $("toks");
    const st = tokenStates(s);
    if (!ui.compact) {
      box.innerHTML = s.tokens.map((w, i) =>
        `<div class="tk ${st[i].cls}"><b>${esc(w)}</b><i>${st[i].tag}</i><i>${st[i].label}</i></div>`).join("");
      return;
    }
    // Long text: build the chips once, then only update their classes (much faster).
    if (box.children.length !== s.tokens.length || !box.dataset.compact) {
      box.innerHTML = s.tokens.map((w) => `<div class="tk"><b>${esc(w)}</b></div>`).join("");
      box.dataset.compact = "1";
    }
    const kids = box.children;
    for (let i = 0; i < st.length; i++) {
      const c = "tk " + st[i].cls;
      if (kids[i].className !== c) {
        kids[i].className = c;
        kids[i].title = `#${i} ${st[i].tag === "prompt" ? "(prompt) " : ""}· ${st[i].label}`;
      }
    }
  }

  function cacheColumns(s) {
    // Without a cache the model attends to every token (all recomputed).
    const all = ui.useCache ? s.cache.slice() : Array.from({ length: s.processed }, (_, i) => i);
    const allWeights = K.attentionWeights(s.processed - 1, all);
    // Long texts: draw only the newest MAX_COLS columns (attention still spans all of them)
    const from = Math.max(0, all.length - MAX_COLS);
    const visible = all.slice(from), weights = allWeights.slice(from);
    $("colsNote").textContent = from
      ? `Showing the newest ${MAX_COLS} of ${all.length.toLocaleString()} ${ui.useCache ? "cached" : "recomputed"} tokens. Attention % is over all ${all.length.toLocaleString()}.`
      : "";
    const fresh = new Set(s.lastNew);
    const maxW = weights.reduce((a, b) => Math.max(a, b), 1e-9);
    const vec = (id, salt) => K.fakeVector(id, salt).map((v) => `<span style="height:${15 + v * 85}%"></span>`).join("");
    return visible.map((id, k) => {
      const isNew = ui.useCache ? fresh.has(id) : true;
      return `<div class="col${isNew ? " new" : ""}">
        <div class="att" title="${pct(weights[k])} attention"><small>${pct(weights[k])}</small><span style="height:${(weights[k] / maxW) * 52}px"></span></div>
        <b title="${esc(s.tokens[id])}">${esc(s.tokens[id])}</b>
        <div class="vec" title="Key vector">${vec(id, 1)}</div>
        <div class="vec" title="Value vector">${vec(id, 7)}</div>
        <em>K / V</em></div>`;
    }).join("");
  }

  function explanation(s) {
    const last = s.history[s.history.length - 1];
    const q = (i) => `“${esc(s.tokens[i])}”`;
    const list = (ids) => ids.slice(0, 5).map(q).join(", ") + (ids.length > 5 ? ` and ${ids.length - 5} more` : "");
    if (!last) {
      const prompt = s.tokens.slice(0, Math.min(s.promptLength, 30)).map(esc).join(" ") + (s.promptLength > 30 ? " …" : "");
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
      t += ` <b>Evicted:</b> ${list(s.evicted)}, to stay within the budget of ${s.budget}. The model can't attend to ${s.evicted.length > 1 ? "them" : "it"} anymore.`;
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
    const W = svg.clientWidth || 600, H = 280, L = 56, R = 64, T = 16, B = 30;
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
        `<text class="tx" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`;
    }
    const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor((W - L - R) / 36))));
    full.forEach((_, i) => {
      // label every Nth step, plus the last one (skip a label that would crowd it)
      if ((i % every === 0 && n - 1 - i >= every * 0.6) || i === n - 1) {
        g += `<text class="tx" x="${x(i)}" y="${H - 8}" text-anchor="middle">${i === 0 ? "pre" : i}</text>`;
      }
    });
    g += `<text class="tx" x="${W - R + 22}" y="${H - 8}">step</text>`;
    g += `<path class="ghost" d="${path(full, "without")}"/><path class="ghost" d="${path(full, "with")}"/>`;

    if (cur.length) {
      g += `<path class="lo" d="${path(cur, "without")}"/>` +
        `<path class="lwo" d="${path(cur, "with")}"/><path class="lw" d="${path(cur, "with")}"/>`;
      const i = cur.length - 1, p = cur[i];
      const yo = y(p.without), yw = y(p.with);
      const gap = Math.abs(yw - yo) < 16 ? 16 : 0; // keep the two labels apart
      g += `<circle class="po" cx="${x(i)}" cy="${yo}" r="5"/>` +
        `<text class="tv" x="${x(i) + 9}" y="${yo + 4 - gap / 2}">${fmt(p.without)}</text>` +
        `<circle class="pw" cx="${x(i)}" cy="${yw}" r="5"/>` +
        `<text class="tv" x="${x(i) + 9}" y="${yw + 4 + gap / 2}">${fmt(p.with)}</text>`;
    }
    svg.innerHTML = g;

    const last = cur[cur.length - 1];
    $("liveNote").innerHTML = !last
      ? `The dashed lines show where this sentence will end up: <b>${fmt(full[n - 1].with)}</b> computations with the cache vs <b>${fmt(ymax)}</b> without. Press <b>Next token</b> to draw the real lines.`
      : `After ${cur.length === 1 ? "prefill" : `decode step ${cur.length - 1}`}: without a cache the model has done <b>${(last.without / last.with).toFixed(1)}×</b> more work (${fmt(last.without)} vs ${fmt(last.with)}). ` +
        `The yellow line (with cache) rises by 1 per step, a straight line. The other line (no cache) rises more every step, a curve of about n²/2.`;
  }

  function render() {
    const s = current();
    drawGraph(s);
    const last = s.history[s.history.length - 1];

    const toks = $("toks");
    toks.classList.toggle("compact", ui.compact);
    if (!ui.compact) delete toks.dataset.compact;
    drawTokens(s);
    // keep the newest token in view inside the scrollable token box
    const cur = toks.querySelector(".cur");
    if (ui.compact && cur) toks.scrollTop = Math.max(0, cur.offsetTop - toks.clientHeight / 2);
    $("toksNote").textContent = ui.compact
      ? `${fmt(s.processed)} of ${fmt(s.tokens.length)} tokens processed. Outlined = newest. Hover a token for details.`
      : "";
    $("cTitle").textContent = ui.useCache ? "The KV cache" : "No cache: rebuilt every step";
    $("cSub").textContent = !last
      ? "Empty. Nothing has been processed yet."
      : ui.useCache
        ? "Each column is one token. Yellow = added this step, grey = reused."
        : `Nothing is stored. All ${fmt(s.processed)} tokens' K and V were just computed again, then thrown away.`;
    $("cols").innerHTML = s.processed ? cacheColumns(s) : "";
    $("cols").scrollLeft = $("cols").scrollWidth; // keep the newest (yellow) column in view
    $("say").innerHTML = explanation(s);

    // stats
    $("sNow").textContent = fmt(last ? (ui.useCache ? last.computedWith : last.computedWithout) : 0);
    $("sRead").textContent = last && ui.useCache ? `${fmt(last.reused)} read from cache` : "0 read from cache";
    $("tW").textContent = fmt(s.totalWith);
    $("tO").textContent = fmt(s.totalWithout);
    $("bW").style.width = (s.totalWithout ? (s.totalWith / s.totalWithout) * 100 : 0) + "%";
    $("bO").style.width = (s.totalWithout ? 100 : 0) + "%";
    $("saved").textContent = s.totalWithout
      ? `The cache saved ${fmt(s.totalWithout - s.totalWith)} computations (${Math.round((1 - s.totalWith / s.totalWithout) * 100)}%).`
      : "";
    $("slots").textContent = fmt(ui.useCache ? s.cache.length : 0);

    // history chart
    // Long runs: group steps into at most MAX_BARS bars (each bar shows its last step)
    const steps = s.history.length;
    const per = Math.max(1, Math.ceil(steps / MAX_BARS));
    const bars = [];
    for (let a = 0; a < steps; a += per) {
      const b = Math.min(steps, a + per) - 1;
      bars.push({ a, b, h: s.history[b] });
    }
    const maxCost = bars.reduce((m, x) => Math.max(m, x.h.computedWithout), 1);
    $("hist").classList.toggle("dense", bars.length > 60);
    $("hist").innerHTML = bars.map(({ a, b, h }) =>
      `<div class="hc" title="${a === b ? `Step ${a}` : `Steps ${a}–${b}`}: ${fmt(h.computedWith)} with cache, ${fmt(h.computedWithout)} without">` +
      `<span class="w" style="height:${(h.computedWith / maxCost) * 100}%"></span>` +
      `<span style="height:${(h.computedWithout / maxCost) * 100}%"></span></div>`).join("");
    const every = Math.ceil(bars.length / 12); // at most ~12 labels
    $("hx").innerHTML = bars.map(({ a }, i) =>
      `<span>${i % every === 0 ? (a === 0 ? "pre" : a) : ""}</span>`).join("");

    // controls state
    $("back").disabled = ui.states.length < 2;
    $("step").disabled = $("step10").disabled = $("toEnd").disabled = K.isDone(s);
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
  $("step10").addEventListener("click", () => jump(10));
  $("toEnd").addEventListener("click", () => jump(Infinity));
  $("sample").addEventListener("click", () => {
    $("sentence").value = SAMPLE;
    $("plen").value = "10";
    newSimulation();
  });
  $("sentence").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); newSimulation(); }
  });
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
    { key: "headDim", label: "Head size", min: 32, max: 512, step: 32 },
    { key: "tokens", label: "Context (tokens)", min: 256, max: 131072, step: 256 },
    { key: "batch", label: "Batch (users)", min: 1, max: 64, step: 1 },
  ];
  // Built-in presets, plus a model loaded from Ollama (see the Ollama section)
  const MODELS = { ...K.MODEL_PRESETS };
  let M = { ...MODELS["Llama 3 8B"], batch: 1 };

  function renderPresets() {
    $("presets").innerHTML = Object.keys(MODELS).map((name) => `<button type="button" data-p="${esc(name)}">${esc(name)}</button>`).join("");
  }
  renderPresets();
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
    if (p) { M = { ...MODELS[p], batch: M.batch }; calc(); }
  });
  calc();

  /* ------------------------------------------------------------------ */
  /* Memory problem lab                                                  */
  /* ------------------------------------------------------------------ */
  const FIXES = [
    { key: "quant", name: "Quantization",
      how: "Store each K and V number in 8 or 4 bits instead of 16.",
      cost: "Cost: a small drop in accuracy (more with int4).",
      opt: { key: "quantVal", label: "Format", choices: [["int8", "int8 (½ size)"], ["int4", "int4 (¼ size)"]] } },
    { key: "eviction", name: "Eviction",
      how: "Keep only the first few tokens plus the most recent ones (attention sinks + window). Drop the rest.",
      cost: "Cost: the model forgets the middle of long chats.",
      opt: { key: "window", label: "Keep", choices: [[1024, "1,024 tokens"], [2048, "2,048 tokens"], [4096, "4,096 tokens"]] } },
    { key: "prefix", name: "Prefix caching",
      how: "Every chat starts with the same system prompt, so store its K,V once instead of once per user.",
      cost: "Cost: only helps when requests share the same opening text.",
      opt: { key: "prefixTokens", label: "Shared prompt", choices: [[500, "500 tokens"], [1000, "1,000 tokens"], [2000, "2,000 tokens"]] } },
    { key: "offload", name: "Offloading",
      how: "Keep only the newest tokens on the GPU and move older K,V to CPU RAM.",
      cost: "Cost: slower whenever old tokens have to be copied back.",
      opt: { key: "gpuRecent", label: "On GPU", choices: [[512, "newest 512"], [1024, "newest 1,024"], [2048, "newest 2,048"]] } },
    { key: "paged", name: "PagedAttention",
      how: "Hand out memory in small 16-token blocks as each chat grows, like OS memory pages, instead of reserving the maximum length for every user up front.",
      cost: "Cost: a more complex memory manager and attention kernel.", opt: null },
  ];
  const mp = { model: "Llama 3 8B", gpu: 24, users: 16, tokens: 6000,
    quant: false, quantVal: "int8", eviction: false, window: 2048,
    prefix: false, prefixTokens: 1000, offload: false, gpuRecent: 1024, paged: false };
  const GB = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : K.formatBytes(Math.round(b)));

  function renderModelOptions() {
    $("mpModel").innerHTML = Object.keys(MODELS).map((n) =>
      `<option${n === mp.model ? " selected" : ""}>${esc(n)}</option>`).join("");
  }
  renderModelOptions();
  $("fixes").innerHTML = FIXES.map((f) =>
    `<div class="fix" id="fx_${f.key}"><div class="top">` +
    `<label><input type="checkbox" data-fix="${f.key}">${f.name}</label>` +
    (f.opt ? `<select data-opt="${f.opt.key}" aria-label="${f.name}: ${f.opt.label}">${f.opt.choices.map(([v, t]) =>
      `<option value="${v}"${String(v) === String(mp[f.opt.key]) ? " selected" : ""}>${t}</option>`).join("")}</select>` : "") +
    `</div><p>${f.how}</p><p class="cost">${f.cost}</p></div>`).join("");

  function planFor(state) {
    const m = MODELS[state.model];
    return K.memoryPlan({
      ...m, users: state.users, tokens: state.tokens, gpuGB: state.gpu,
      quant: state.quant ? state.quantVal : "fp16",
      eviction: state.eviction, window: +state.window,
      prefix: state.prefix, prefixTokens: +state.prefixTokens,
      offload: state.offload, gpuRecent: +state.gpuRecent, paged: state.paged,
    });
  }

  function renderMemory() {
    const m = MODELS[mp.model];
    const tk = $("mpTokens");
    tk.max = m.maxContext;
    if (mp.tokens > m.maxContext) mp.tokens = m.maxContext;
    tk.value = mp.tokens;
    $("mpUsers").value = mp.users;
    $("mpUsersO").textContent = mp.users;
    $("mpTokensO").textContent = fmt(mp.tokens);
    FIXES.forEach((f) => {
      $("fx_" + f.key).classList.toggle("on", mp[f.key]);
      $("fx_" + f.key).querySelector("input").checked = mp[f.key];
    });

    const p = planFor(mp);
    const base = planFor({ ...mp, quant: false, eviction: false, prefix: false, offload: false, paged: false });
    const users = (n) => (n === Infinity ? "any number of" : fmt(n));

    $("mpVerdict").innerHTML = p.maxUsers === 0
      ? `Out of memory: the model weights alone (${GB(p.weights)}) don't fit on a ${mp.gpu} GB GPU.<small>Choose a bigger GPU. KV-cache fixes can't help here.</small>`
      : p.fits
        ? `Fits: ${GB(p.total)} of ${mp.gpu} GB used.<small>Up to <b>${users(p.maxUsers)}</b> users could chat at once (without fixes: ${users(base.maxUsers)}).</small>`
        : `Out of memory: needs ${GB(p.total)}, the GPU has ${mp.gpu} GB.<small>Only ${users(p.maxUsers)} of your ${mp.users} users fit. Switch on some fixes.</small>`;

    // stacked bar: weights | shared prefix | per-user cache | reserved but unused, plus the GPU limit line
    const scale = Math.max(p.total, p.capacity);
    const w = (b) => (b / scale) * 100;
    const userKv = p.kvBytes - p.sharedBytes;
    const capPct = w(p.capacity);
    $("mpBar").innerHTML =
      `<span class="wt" style="width:${w(p.weights)}%" title="Model weights ${GB(p.weights)}"></span>` +
      `<span class="sh" style="width:${w(p.sharedBytes)}%" title="Shared prefix ${GB(p.sharedBytes)}"></span>` +
      `<span class="kv" style="width:${w(userKv)}%" title="KV cache ${GB(userKv)}"></span>` +
      `<span class="ws" style="width:${w(p.wasteBytes)}%" title="Reserved but unused ${GB(p.wasteBytes)}"></span>` +
      (p.total > p.capacity ? `<span class="over" style="left:${capPct}%;width:${100 - capPct}%"></span>` : "") +
      `<span class="cap" style="left:calc(${capPct}% - 1.5px)" title="GPU limit ${mp.gpu} GB"></span>`;
    $("mpLegend").innerHTML =
      `<span><i style="background:var(--ink)"></i>Model weights</span>` +
      (p.sharedBytes ? `<span><i style="background:var(--mute)"></i>Shared prefix</span>` : "") +
      `<span><i style="background:var(--y)"></i>KV cache</span>` +
      (p.wasteBytes ? `<span><i style="background:repeating-linear-gradient(45deg,var(--y) 0 3px,transparent 3px 6px)"></i>Reserved but unused</span>` : "") +
      `<span><i style="border-style:dashed;border-width:0 0 0 3px"></i>GPU limit (${mp.gpu} GB)</span>` +
      (p.total > p.capacity ? `<span><i style="background:repeating-linear-gradient(-45deg,rgba(128,128,128,.55) 0 2px,transparent 2px 5px)"></i>Over the limit</span>` : "");

    const mini = $("mpMini");
    mini.classList.toggle("oom", !p.fits);
    mini.innerHTML = p.fits
      ? `<b>Now:</b> ${GB(p.total)} of ${mp.gpu} GB · up to <b>${users(p.maxUsers)}</b> users fit`
      : `<b>Now:</b> out of memory (${GB(p.total)} needed, ${mp.gpu} GB available) · ${users(p.maxUsers)} users fit`;

    const rows = [
      [MODELS[mp.model].weightBytes ? `Model weights (your file${MODELS[mp.model].quantization ? ", " + esc(MODELS[mp.model].quantization) : ""})` : "Model weights (fp16)", GB(p.weights)],
      [`KV cache: ${mp.users} users × ${fmt(p.onGpu)} tokens`, GB(userKv)],
      ...(p.sharedBytes ? [[`Shared prefix: ${fmt(p.shared)} tokens, stored once`, GB(p.sharedBytes)]] : []),
      ...(p.wasteBytes ? [[`Reserved but unused: ${fmt(p.wasted)} tokens per user`, GB(p.wasteBytes)]] : []),
      ["<b>Total on GPU</b>", `<b>${GB(p.total)}</b>`],
      ...(p.cpuBytes ? [[`Offloaded to CPU RAM: ${fmt(p.onCpu)} tokens per user`, GB(p.cpuBytes)]] : []),
      [`KV cache per token (${mp.quant ? mp.quantVal : "fp16"})`, K.formatBytes(p.bytesPerToken)],
    ];
    $("mpNums").innerHTML = rows.map(([a, b]) => `<div><span>${a}</span><span>${b}</span></div>`).join("");

    // Waterfall: start with no fixes, then add the active ones one at a time (fixed order),
    // so each row shows what that fix removes on top of the ones before it.
    const ORDER = ["paged", "prefix", "eviction", "offload", "quant"];
    const active = ORDER.filter((k) => mp[k]);
    let acc = { ...mp, quant: false, eviction: false, prefix: false, offload: false, paged: false };
    let prev = base.total;
    const steps = active.map((k) => {
      acc = { ...acc, [k]: true };
      const t = planFor(acc).total;
      const row = { f: FIXES.find((f) => f.key === k), saved: prev - t, after: t };
      prev = t;
      return row;
    });
    const pctOf = (b) => (b / base.total) * 100;
    $("mpSaves").innerHTML = steps.length
      ? `<div class="save"><span>No fixes</span><div class="bar"><span style="width:100%"></span></div><span>${GB(base.total)}</span></div>` +
        steps.map(({ f, saved, after }) =>
          `<div class="save"><span>+ ${f.name}</span><div class="bar w"><span style="width:${pctOf(after)}%"></span></div><span>−${GB(Math.max(0, saved))}</span></div>`).join("") +
        `<p class="mute">Fixes are added in this order. Each row shows the memory left (bar) and how much that fix removed on top of the ones above it. Result: <b>${GB(base.total)} → ${GB(p.total)}</b>.</p>`
      : `<p class="mute">Nothing yet. Switch on a fix on the left.</p>`;
  }

  $("mpModel").addEventListener("change", (e) => { mp.model = e.target.value; renderMemory(); });
  $("mpGpu").addEventListener("change", (e) => { mp.gpu = +e.target.value; renderMemory(); });
  $("mpUsers").addEventListener("input", (e) => { mp.users = +e.target.value; renderMemory(); });
  $("mpTokens").addEventListener("input", (e) => { mp.tokens = +e.target.value; renderMemory(); });
  $("fixes").addEventListener("change", (e) => {
    const t = e.target;
    if (t.dataset.fix) mp[t.dataset.fix] = t.checked;
    if (t.dataset.opt) {
      mp[t.dataset.opt] = t.value;
      const fix = t.closest(".fix").id.slice(3);
      mp[fix] = true; // picking an option turns its fix on
    }
    renderMemory();
  });
  $("mpAll").addEventListener("click", () => { FIXES.forEach((f) => (mp[f.key] = true)); renderMemory(); });
  $("mpNone").addEventListener("click", () => { FIXES.forEach((f) => (mp[f.key] = false)); renderMemory(); });
  renderMemory();

  /* ------------------------------------------------------------------ */
  /* Ollama: a real model's KV cache                                     */
  /* ------------------------------------------------------------------ */
  const OL = window.KVOllama;
  const LIVE_SITE = "https://bicky21.github.io/_kv-cache-simulator__1995/#ollama";
  const origin = location.origin;
  const isLocalPage = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
  const isFilePage = location.protocol === "file:";
  const inClaude = /claude/i.test(location.hostname);
  const TEST_TEXT = (SAMPLE + " ").repeat(3).trim(); // a long prompt, so caching is easy to see
  let olClient = null, olModels = [];

  if (inClaude) {
    $("olInClaude").hidden = false;
    $("olInClaude").innerHTML = `Pages inside Claude can't reach your computer, so connecting won't work here. ` +
      `Open the <a href="${LIVE_SITE}">live simulator</a> to use this section.`;
  }

  const OS_TABS = [["linux", "Linux"], ["mac", "macOS"], ["windows", "Windows"], ["once", "Just this once"]];
  let olOs = /Win/i.test(navigator.platform) ? "windows" : /Mac/i.test(navigator.platform) ? "mac" : "linux";
  const olCmds = OL.originCommands(isFilePage ? "*" : origin);
  if (isLocalPage) {
    $("olOriginNote").innerHTML = `You opened this page from <b>${esc(origin)}</b>, which Ollama allows by default. <b>Skip this step.</b>`;
    $("olCmdBox").hidden = true;
  } else if (isFilePage) {
    $("olOriginNote").innerHTML = `Easiest: serve this folder with <code>python3 -m http.server 8000</code> and open <code>http://localhost:8000</code>, which Ollama allows by default. Or allow all pages (less safe):`;
  } else {
    $("olOriginNote").innerHTML = `Tell Ollama to accept requests from <b>${esc(origin)}</b> (only this site, not every website):`;
  }
  function renderOsTabs() {
    $("olTabs").innerHTML = OS_TABS.map(([k, label]) =>
      `<button type="button" role="tab" data-os="${k}" class="${k === olOs ? "on" : ""}" aria-selected="${k === olOs}">${label}</button>`).join("");
    $("olCmd").textContent = olCmds[olOs];
  }
  renderOsTabs();
  $("olTabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-os]");
    if (b) { olOs = b.dataset.os; renderOsTabs(); }
  });
  $("olCopy").addEventListener("click", () => {
    const done = (ok) => { $("olCopy").textContent = ok ? "Copied" : "Select and copy it"; setTimeout(() => ($("olCopy").textContent = "Copy"), 1600); };
    try { navigator.clipboard.writeText($("olCmd").textContent).then(() => done(true), () => done(false)); } catch (e) { done(false); }
  });

  function olError(err) {
    const url = esc(OL.normalizeUrl($("olUrl").value));
    if (err && err.status === 403) return `Ollama refused this page (HTTP 403). Do step 3 so it accepts <b>${esc(origin)}</b>, then restart Ollama.`;
    if (err && err.status) return `Ollama answered with an error: ${esc(err.message)}`;
    return `Couldn't reach Ollama at <b>${url}</b>. Check that:<ul>` +
      `<li>Ollama is running: open <a href="${url}" target="_blank" rel="noopener">${url}</a> in a new tab. It should say "Ollama is running".</li>` +
      (isLocalPage ? "" : `<li>this page is allowed (step 3), and you restarted Ollama afterwards.</li>`) +
      (inClaude ? `<li>you're using the <a href="${LIVE_SITE}">live simulator</a>, not the copy inside Claude.</li>` : "") + `</ul>`;
  }

  async function olConnect() {
    $("olConnect").disabled = true;
    $("olStatus").textContent = "Connecting…";
    $("olReady").hidden = true;
    try {
      olClient = OL.createClient({ baseUrl: $("olUrl").value });
      const [version, models] = await Promise.all([olClient.version(), olClient.listModels()]);
      olModels = models;
      if (!models.length) {
        $("olStatus").innerHTML = `Connected to Ollama ${esc(version)}, but no models are installed yet. Run <code>ollama pull llama3.2:1b</code>, then connect again.`;
        return;
      }
      $("olStatus").innerHTML = `<b>Connected</b> to Ollama ${esc(version)} with ${models.length} model${models.length > 1 ? "s" : ""}.`;
      $("olModel").innerHTML = models.map((m) =>
        `<option value="${esc(m.name)}">${esc(m.name)}${m.size ? ` (${(m.size / 1e9).toFixed(1)} GB)` : ""}</option>`).join("");
      $("olReady").hidden = false;
    } catch (err) {
      $("olStatus").innerHTML = olError(err);
    } finally {
      $("olConnect").disabled = false;
    }
  }

  async function olRun(label, work) {
    const btns = ["olShape", "olCache", "olSpeed", "olConnect", "olModel"];
    btns.forEach((id) => ($(id).disabled = true));
    $("olOut").innerHTML = `<p class="mute">${label}… The first run also loads the model, which can take a while.</p>`;
    try { await work($("olModel").value); }
    catch (err) { $("olOut").innerHTML = `<p>${olError(err)}</p>`; }
    finally { btns.forEach((id) => ($(id).disabled = false)); }
  }

  // 1. The model's real KV-cache shape and size
  async function olShape(model) {
    const size = (olModels.find((m) => m.name === model) || {}).size || 0;
    const c = await olClient.modelConfig(model, size);
    if (!c) {
      $("olOut").innerHTML = `<p>${esc(model)} doesn't report its attention layout (it may be an embedding or non-transformer model). Try another model.</p>`;
      return;
    }
    const perToken = K.kvCacheBytes({ layers: c.layers, kvHeads: c.kvHeads, headDim: c.headDim, tokens: 1 });
    const kind = c.queryHeads % c.kvHeads === 0 ? K.attentionKind(c.queryHeads, c.kvHeads) : "GQA";
    const name = `${model} (Ollama)`;
    MODELS[name] = {
      layers: c.layers, queryHeads: c.queryHeads, kvHeads: c.kvHeads, headDim: c.headDim,
      tokens: Math.min(c.contextLength, 131072), maxContext: Math.min(c.contextLength, 131072),
      params: c.params || size / 2 || 1e9, weightBytes: size, quantization: c.quantization,
    };
    renderPresets();
    renderModelOptions();
    const at = (n) => K.formatBytes(perToken * n);
    $("olOut").innerHTML = `<div class="olcard">
      <div class="small mute">${esc(model)}'s KV cache (fp16)</div>
      <div class="big">${K.formatBytes(perToken)} per token</div>
      <div class="rows">
        <div><span>Layers</span><b>${c.layers}</b></div>
        <div><span>Query heads / KV heads</span><b>${c.queryHeads} / ${c.kvHeads} (${kind})</b></div>
        <div><span>Head size</span><b>${c.headDim}</b></div>
        <div><span>4,096-token chat</span><b>${at(4096)}</b></div>
        <div><span>Full ${fmt(c.contextLength)}-token context</span><b>${at(c.contextLength)}</b></div>
        <div><span>Model file (weights)</span><b>${size ? K.formatBytes(size) : "unknown"}${c.quantization ? `, ${esc(c.quantization)}` : ""}</b></div>
      </div>
      ${c.slidingWindow ? `<p class="small mute">This model also uses a ${fmt(c.slidingWindow)}-token sliding window in some layers, so its real cache can be smaller than this formula says.</p>` : ""}
      <p class="small mute">Ollama usually runs models with a shorter context than the maximum (its <code>num_ctx</code> setting), so it reserves less than the full-context number.</p>
      <div class="prow"><button type="button" data-use="calc">Use in the memory calculator</button><button type="button" data-use="lab">Use in the memory problem lab</button></div>
    </div>`;
    $("olOut").querySelector(".prow").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-use]");
      if (!b) return;
      if (b.dataset.use === "calc") {
        M = { ...MODELS[name], batch: M.batch };
        calc();
        $("presets").scrollIntoView({ behavior: "smooth", block: "center" });
      } else {
        mp.model = name;
        renderModelOptions();
        renderMemory();
        $("memory-problem").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  }

  // 2. Prefix caching, for real
  async function olCache(model) {
    const { cold, warm } = await olClient.cacheExperiment(model, TEST_TEXT);
    const maxMs = Math.max(cold.promptMs, warm.promptMs, 0.001);
    const reused = warm.cachedTokens !== null ? warm.cachedTokens : Math.max(0, warm.promptTokens - warm.computedTokens);
    const speed = warm.promptMs > 0 ? cold.promptMs / warm.promptMs : 0;
    const run = (label, r) => `<div class="run"><span>${label}</span><div class="bar w"><span style="width:${(r.promptMs / maxMs) * 100}%"></span></div><span>${fmt(Math.round(r.promptMs))} ms</span></div>`;
    $("olOut").innerHTML = `<div class="olcard">
      <div class="small mute">Same long prompt twice (${fmt(cold.promptTokens)} tokens), the second time with a few words added</div>
      <div class="big">${speed >= 1.5 ? `Run 2 read its prompt ${speed.toFixed(speed < 10 ? 1 : 0)}× faster` : "Prompt time: run 1 vs run 2"}</div>
      <div class="runs">${run("Run 1 (cold)", cold)}${run("Run 2 (warm)", warm)}</div>
      <div class="rows">
        <div><span>Run 1: tokens computed</span><b>${fmt(cold.computedTokens)}</b></div>
        <div><span>Run 2: tokens computed</span><b>${fmt(warm.computedTokens)}</b></div>
        <div><span>Run 2: tokens reused from the KV cache</span><b>${fmt(reused)}</b></div>
      </div>
      <p class="small">${warm.computedTokens < cold.computedTokens / 2
        ? "Ollama kept the KV cache from run 1. Because run 2 starts with the same text, it reused those keys and values and only computed the new words. That's <b>prefix caching</b>."
        : "Ollama didn't reuse much this time. It may have unloaded the model between requests, or be serving several requests at once. Try again."}</p>
    </div>`;
  }

  // 3. Prefill vs decode
  async function olSpeed(model) {
    const s = await olClient.speedTest(model, TEST_TEXT, 48);
    const max = Math.max(s.prefillTps, s.decodeTps, 1);
    const row = (label, v) => `<div class="run"><span>${label}</span><div class="bar w"><span style="width:${(v / max) * 100}%"></span></div><span>${fmt(Math.round(v))} tok/s</span></div>`;
    const ratio = s.decodeTps > 0 ? s.prefillTps / s.decodeTps : 0;
    $("olOut").innerHTML = `<div class="olcard">
      <div class="small mute">${esc(model)} on your hardware</div>
      <div class="big">Prefill was ${ratio >= 1 ? ratio.toFixed(ratio < 10 ? 1 : 0) + "×" : "not"} faster per token</div>
      <div class="runs">${row("Prefill", s.prefillTps)}${row("Decode", s.decodeTps)}</div>
      <div class="rows">
        <div><span>Prefill: ${fmt(s.computedTokens)} prompt tokens</span><b>${fmt(Math.round(s.promptMs))} ms</b></div>
        <div><span>Decode: ${fmt(s.decodeTokens)} new tokens</span><b>${fmt(Math.round(s.decodeMs))} ms</b></div>
      </div>
      <p class="small"><b>Prefill</b> processes the whole prompt at once, in parallel, and fills the KV cache. <b>Decode</b> makes one token at a time, and each new token reads the entire KV cache, so it's much slower per token. Without the cache, every decode step would also redo the whole prompt.</p>
    </div>`;
  }

  $("olConnect").addEventListener("click", olConnect);
  $("olUrl").addEventListener("keydown", (e) => { if (e.key === "Enter") olConnect(); });
  $("olShape").addEventListener("click", () => olRun("Reading the model's settings", olShape));
  $("olCache").addEventListener("click", () => olRun("Running the prompt twice", olCache));
  $("olSpeed").addEventListener("click", () => olRun("Timing prefill and decode", olSpeed));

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
    { q: "What problem does PagedAttention mainly solve?",
      a: ["Memory reserved for each chat but never used", "Slow attention math", "The model forgetting old tokens", "Model weights that are too big"], c: 0,
      why: "Without it, each chat reserves space for the maximum length up front, and most of that space sits empty. Paging hands out small blocks only as they're needed." },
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
