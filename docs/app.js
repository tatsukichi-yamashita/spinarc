/* Spinarc v1.0 — Trilingual Real-World Workplace Playground (100% Client-Side C++17 WebAssembly SIMD128) */
(function () {
  "use strict";

  const DATA = window.SPINARC_PAGES_DATA;
  const UI = DATA.UI_STRINGS;
  const SCENARIOS = DATA.SCENARIOS;
  const SNIPPETS = DATA.CODE_SNIPPETS;

  // Bit flags from spinarc.h
  const FLAG_OUT_OF_SCOPE = 1 << 2;
  const FLAG_LOW_CONFIDENCE = 1 << 3;
  const FLAG_WARMUP = 1 << 4;
  const FLAG_NEGATION = 1 << 6;
  const FLAG_ARGS_UNRESOLVED = 1 << 7;

  const state = {
    lang: detectInitialLang(),
    scenarioIdx: 0,
    presetIdx: 0,
    codeLang: "python",
    wasm: null,
    tableHandle: 0,
    routerHandle: 0,
    keyToId: new Map(),
    idToTool: new Map(),
    shadowOn: true,
    gateMode: 2,
    taughtRecords: [],
    lastNpcBucket: "",
    lastNpcQuery: "",
    npcStreak: 0,
    npcPool: [],
    npcPoolIdx: 0
  };

  function hashText(s) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h >>> 0;
  }

  function detectInitialLang() {
    try {
      const params = new URLSearchParams(window.location.search);
      const ql = params.get("lang");
      if (ql && UI[ql]) return ql;
      const saved = window.localStorage.getItem("spinarc_lang");
      if (saved && UI[saved]) return saved;
    } catch (_) {}
    const nav = (navigator.language || "ja").toLowerCase();
    if (nav.startsWith("zh")) return "zh";
    if (nav.startsWith("en")) return "en";
    return "ja";
  }

  function $(id) {
    return document.getElementById(id);
  }

  function allocUtf8(M, str) {
    const len = M.lengthBytesUTF8(str) + 1;
    const ptr = M._malloc(len);
    M.stringToUTF8(str, ptr, len);
    return ptr;
  }

  function callJson(fn, args) {
    const M = state.wasm;
    const ptrs = [];
    const raw = args.map((a) => {
      if (typeof a === "string") {
        const p = allocUtf8(M, a);
        ptrs.push(p);
        return p;
      }
      return a;
    });
    try {
      const outPtr = fn(...raw);
      return JSON.parse(M.UTF8ToString(outPtr));
    } finally {
      for (const p of ptrs) M._free(p);
    }
  }

  async function fetchTableBytes() {
    // 1. Prefer gzipped .spnx.gz (6.73 MiB) decompressed natively in browser via DecompressionStream('gzip')
    if (typeof DecompressionStream !== "undefined") {
      try {
        const res = await fetch("./artifacts/spinarc_v1_4teacher_fusion.spnx.gz");
        if (res.ok && res.body) {
          const ds = new DecompressionStream("gzip");
          const buf = await new Response(res.body.pipeThrough(ds)).arrayBuffer();
          return new Uint8Array(buf);
        }
      } catch (_) {}
    }
    // 2. Fallback to raw .spnx (supports running http.server from repo root without running `make pages`)
    for (const url of ["./artifacts/spinarc_v1_4teacher_fusion.spnx", "../artifacts/spinarc_v1_4teacher_fusion.spnx"]) {
      try {
        const res = await fetch(url);
        if (res.ok) return new Uint8Array(await res.arrayBuffer());
      } catch (_) {}
    }
    throw new Error("Could not load spinarc_v1_4teacher_fusion.spnx(.gz)");
  }

  function rebuildScenarioRouter(keepCustomRecords) {
    if (!state.wasm || !state.tableHandle) return;
    const M = state.wasm;
    if (state.routerHandle) {
      M._spn_wasm_router_destroy(state.routerHandle);
      state.routerHandle = 0;
    }

    const sc = SCENARIOS[state.scenarioIdx];
    const lang = state.lang;
    if (!keepCustomRecords) {
      state.shadowOn = Boolean(sc.defaultShadow);
      state.gateMode = sc.defaultGate ?? 2;
      state.taughtRecords = [];
      $("cert-banner").classList.add("hidden");
    }

    const r = M._spn_wasm_router_create(state.tableHandle, 0.05, 0.0, 20, 4, state.gateMode);
    state.routerHandle = r;

    const lines = sc.tools.map((t) => {
      const cleanDesc = t.desc[lang].replace(/[\t\r\n]+/g, " ");
      return `${t.key}\t${t.flags}\t${t.converseOf}\t0\t${cleanDesc}`;
    });
    const reg = callJson(M._spn_wasm_router_register_batch_json, [r, lines.join("\n")]);
    state.keyToId.clear();
    state.idToTool.clear();
    reg.tools.forEach((item, idx) => {
      state.keyToId.set(item.key, item.id);
      state.idToTool.set(item.id, sc.tools[idx]);
    });

    for (const t of sc.tools) {
      const tid = state.keyToId.get(t.key);
      for (const ex of t.examples[lang]) {
        callJson(M._spn_wasm_router_learn_json, [r, tid, ex, 1]);
      }
    }

    M._spn_wasm_router_set_lexical_shadow(r, state.shadowOn ? 1 : 0, 0.0);
    callJson(M._spn_wasm_router_compact_json, [r, 1e-4, 1]);
    M._spn_wasm_router_seed_risk_audit(r, 39, 0.96, 1, 0.55);

    syncControlsUI();
    renderTeachDropdown();
    renderLedger();
  }

  function applyStaticStrings() {
    const t = UI[state.lang];
    document.documentElement.lang = t.htmlLang;
    document.title = t.pageTitle;

    $("brand-badge").textContent = t.brandBadge;
    $("nav-scenarios").textContent = t.navScenarios;
    $("nav-demo").textContent = t.navDemo;
    $("nav-code").textContent = t.navCode;

    $("hero-eyebrow").textContent = t.heroEyebrow;
    $("hero-title").textContent = t.heroTitle;
    $("hero-lead").textContent = t.heroLead;

    $("kpi-engine-lbl").textContent = t.kpiEngineLbl;
    $("kpi-model-lbl").textContent = t.kpiModelLbl;
    $("kpi-latency-lbl").textContent = t.kpiLatencyLbl;
    $("kpi-privacy-lbl").textContent = t.kpiPrivacyLbl;
    $("kpi-privacy-val").textContent = t.kpiPrivacyVal;
    if (state.wasm) {
      const ver = state.wasm.UTF8ToString(state.wasm._spn_wasm_version());
      $("kpi-engine-val").textContent = `${t.readyEngine} (${ver})`;
    } else {
      $("kpi-engine-val").textContent = t.loadingModel;
    }

    $("scenario-heading").textContent = t.scenarioHeading;
    $("scenario-sub").textContent = t.scenarioSub;
    $("presets-label").textContent = t.presetsLabel;
    $("shadow-toggle-lbl").textContent = t.shadowToggleLbl;
    $("gate-lbl").textContent = t.gateLbl;
    $("opt-gate-energy").textContent = t.gateEnergy;
    $("opt-gate-proto").textContent = t.gateProto;
    $("opt-gate-bonf").textContent = t.gateBonf;

    $("query-input").placeholder = t.inputPlaceholder;
    $("route-btn").textContent = t.routeBtn;
    $("decision-card-title").textContent = t.decisionCardTitle;
    $("guards-heading").textContent = t.guardsHeading;
    $("all-tools-heading").textContent = t.allToolsHeading;
    $("clauses-heading").textContent = t.clausesHeading;
    $("clauses-desc").textContent = t.clausesDesc;
    $("clauses-union-lbl").textContent = t.clausesUnionLbl;
    $("npc-dialog-heading").textContent = t.npcDialogHeading;
    $("npc-hook-lbl").textContent = t.npcEngineHookLbl;

    $("ops-card-title").textContent = t.opsCardTitle;
    $("ops-card-desc").textContent = t.opsCardDesc;
    $("reset-scenario-btn").textContent = t.resetScenarioBtn;
    $("sample-teach-btn").textContent = t.sampleTeachBtn;
    $("teach-input").placeholder = t.teachPlaceholder;
    $("teach-btn").textContent = t.teachBtn;
    $("learned-list-heading").textContent = t.learnedListHeading;

    $("code-section-title").textContent = t.codeSectionTitle;
    $("code-section-sub").textContent = t.codeSectionSub;
    $("code-tab-py").textContent = t.pythonTab;
    $("code-tab-cpp").textContent = t.cppTab;

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === state.lang);
    });

    renderCodeSnippet();
  }

  function syncControlsUI() {
    const t = UI[state.lang];
    const sb = $("shadow-toggle-btn");
    sb.classList.toggle("active", state.shadowOn);
    sb.setAttribute("aria-pressed", state.shadowOn ? "true" : "false");
    sb.textContent = state.shadowOn ? t.shadowOn : t.shadowOff;
    $("gate-select").value = String(state.gateMode);
  }

  function renderScenarioTabs() {
    const wrap = $("scenario-tabs");
    wrap.innerHTML = "";
    SCENARIOS.forEach((sc, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.className = "scenario-tab" + (idx === state.scenarioIdx ? " active" : "");
      btn.setAttribute("aria-selected", idx === state.scenarioIdx ? "true" : "false");

      const top = document.createElement("span");
      top.className = "st-top";
      top.textContent = `${sc.icon} ${sc.badge[state.lang]}`;

      const title = document.createElement("span");
      title.className = "st-title";
      title.textContent = sc.title[state.lang];

      btn.appendChild(top);
      btn.appendChild(title);
      btn.addEventListener("click", () => {
        state.scenarioIdx = idx;
        state.presetIdx = 0;
        renderScenarioTabs();
        renderScenarioBannerAndPresets();
        rebuildScenarioRouter(false);
        selectPreset(0);
      });
      wrap.appendChild(btn);
    });
  }

  function renderScenarioBannerAndPresets() {
    const sc = SCENARIOS[state.scenarioIdx];
    $("ws-icon").textContent = sc.icon;
    $("ws-title").textContent = sc.title[state.lang];
    $("ws-summary").textContent = sc.summary[state.lang];

    const chipsWrap = $("preset-chips");
    chipsWrap.innerHTML = "";
    const presets = sc.presets[state.lang];
    presets.forEach((p, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "preset-chip" + (idx === state.presetIdx ? " active" : "");
      chip.textContent = p.tag;
      chip.title = p.text;
      chip.addEventListener("click", () => selectPreset(idx));
      chipsWrap.appendChild(chip);
    });
  }

  function selectPreset(idx) {
    const sc = SCENARIOS[state.scenarioIdx];
    const presets = sc.presets[state.lang];
    if (!presets[idx]) idx = 0;
    state.presetIdx = idx;
    $("query-input").value = presets[idx].text;
    document.querySelectorAll(".preset-chip").forEach((c, i) => {
      c.classList.toggle("active", i === idx);
    });
    runLiveRoute();
  }

  function renderTeachDropdown() {
    const sc = SCENARIOS[state.scenarioIdx];
    const sel = $("teach-tool-select");
    sel.innerHTML = "";
    sc.tools.forEach((tool) => {
      const opt = document.createElement("option");
      opt.value = tool.key;
      opt.textContent = `${tool.label[state.lang]} (${tool.key})`;
      sel.appendChild(opt);
    });
    if (sc.sampleTeach && sc.sampleTeach.toolKey) {
      sel.value = sc.sampleTeach.toolKey;
    }
  }

  function renderLedger() {
    const t = UI[state.lang];
    const wrap = $("learned-list");
    wrap.innerHTML = "";
    if (state.taughtRecords.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-ledger";
      empty.textContent = t.noLearnedYet;
      wrap.appendChild(empty);
      return;
    }
    state.taughtRecords.forEach((rec) => {
      const row = document.createElement("div");
      row.className = "ledger-item";

      const top = document.createElement("div");
      top.className = "ledger-top";

      const toolObj = SCENARIOS[state.scenarioIdx].tools.find((x) => x.key === rec.toolKey);
      const toolLabel = toolObj ? toolObj.label[state.lang] : rec.toolKey;

      const meta = document.createElement("span");
      meta.className = "ledger-meta";
      meta.textContent = `#${rec.exampleId} → ${toolLabel} (${rec.elapsedUs} µs)`;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "unlearn-btn";
      btn.textContent = t.unlearnBtn;
      btn.addEventListener("click", () => handleUnlearn(rec.exampleId));

      top.appendChild(meta);
      top.appendChild(btn);

      const txt = document.createElement("div");
      txt.className = "ledger-text";
      txt.textContent = `“${rec.text}”`;

      row.appendChild(top);
      row.appendChild(txt);
      wrap.appendChild(row);
    });
  }

  function runLiveRoute() {
    if (!state.wasm || !state.routerHandle) return;
    const text = $("query-input").value.trim();
    if (!text) return;

    const dec = callJson(state.wasm._spn_wasm_router_route_json, [state.routerHandle, text]);
    if (!dec.ok) return;

    const t = UI[state.lang];
    const usStr = `${dec.routeUs.toFixed(1)} µs`;
    $("kpi-latency-val").textContent = usStr;
    $("route-us-pill").textContent = usStr;

    // 1. Action Banner
    const banner = $("action-banner");
    banner.classList.remove("action-direct", "action-shortlist", "action-abstain");
    $("action-badge").textContent = dec.action;

    if (dec.action === "DIRECT") {
      banner.classList.add("action-direct");
      $("action-title").textContent = t.actionDirectTitle;
      $("action-desc").textContent = t.actionDirectDesc;
      $("savings-pill").textContent = `${t.tokenSavedLabel}: ${t.llmBypassValue}`;
    } else if (dec.action === "SHORTLIST") {
      banner.classList.add("action-shortlist");
      $("action-title").textContent = t.actionShortlistTitle;
      $("action-desc").textContent = t.actionShortlistDesc;
      const kept = dec.shortlist.length;
      const tot = dec.totalTools || 1;
      const pct = Math.max(0, Math.round(((tot - kept) / tot) * 100));
      $("savings-pill").textContent = `${t.tokenSavedLabel}: ${tot} → ${kept} (-${pct}%)`;
    } else {
      banner.classList.add("action-abstain");
      $("action-title").textContent = t.actionAbstainTitle;
      $("action-desc").textContent = t.actionAbstainDesc;
      $("savings-pill").textContent = `${t.tokenSavedLabel}: ${t.llmBypassValue}`;
    }

    // 2. Active Safety Guards
    const guardsWrap = $("guards-list");
    guardsWrap.innerHTML = "";
    const pushGuard = (label, cls) => {
      const sp = document.createElement("span");
      sp.className = "guard-pill" + (cls ? ` ${cls}` : "");
      sp.textContent = label;
      guardsWrap.appendChild(sp);
    };

    if (dec.action === "DIRECT") {
      pushGuard(t.guardDirectOk, "ok");
    } else {
      if (dec.flags & FLAG_OUT_OF_SCOPE) pushGuard(t.guardOutOfScope, "warn");
      if (dec.flags & FLAG_NEGATION) pushGuard(t.guardNegation, "warn");
      if (dec.flags & FLAG_ARGS_UNRESOLVED) {
        const topId = dec.shortlist[0] ? dec.shortlist[0].id : -1;
        const topMeta = state.idToTool.get(topId);
        if (topMeta && ((topMeta.flags & 1) || topMeta.converseOf >= 0)) {
          pushGuard(t.guardSameTypeArgs, "warn");
        }
        pushGuard(t.guardRequiresArgs, "");
      }
      if ((dec.flags & FLAG_LOW_CONFIDENCE) && !(dec.flags & (FLAG_ARGS_UNRESOLVED | FLAG_NEGATION | FLAG_OUT_OF_SCOPE))) {
        pushGuard(t.guardLowConf, "");
      }
      if (dec.flags & FLAG_WARMUP) pushGuard(t.guardWarmup, "");
    }

    // 2b. Live Game NPC Dialogue Bubble & C++ Engine Dispatch (when scenario has npcMeta)
    const sc = SCENARIOS[state.scenarioIdx];
    const npcBox = $("npc-box");
    if (sc.npcMeta) {
      npcBox.classList.remove("hidden");
      $("npc-speaker-pill").textContent = `🗣️ ${sc.npcMeta.speaker[state.lang]}`;
      let pool = [];
      let hook = "";
      let bucketKey = "ABSTAIN";
      if (dec.action === "ABSTAIN") {
        pool = sc.npcMeta.abstainReplies ? sc.npcMeta.abstainReplies[state.lang] : [sc.npcMeta.abstainReply[state.lang]];
        hook = sc.npcMeta.abstainHook;
      } else {
        const topId = dec.shortlist[0] ? dec.shortlist[0].id : (dec.ranked[0] ? dec.ranked[0].id : -1);
        const topTool = state.idToTool.get(topId);
        bucketKey = topTool ? topTool.key : "NONE";
        pool = (topTool && topTool.npcReplies)
          ? topTool.npcReplies[state.lang]
          : ((topTool && topTool.npcReply) ? [topTool.npcReply[state.lang]] : []);
        hook = (topTool && topTool.engineHook) ? topTool.engineHook : "";
      }
      if (bucketKey === state.lastNpcBucket && text !== state.lastNpcQuery) {
        state.npcStreak += 1;
      } else if (bucketKey !== state.lastNpcBucket) {
        state.npcStreak = 0;
      }
      state.lastNpcBucket = bucketKey;
      state.lastNpcQuery = text;
      state.npcPool = pool || [];
      //Escalating intents (bargain_haggle / taunt_hostile) start at index 0 -> 1 -> 2 on consecutive utterances;
      //other intents pick deterministically by text hash + streak so varied phrasings naturally surface varied lines.
      const isEscalating = bucketKey === "bargain_haggle" || bucketKey === "taunt_hostile";
      const baseIdx = isEscalating ? 0 : (state.npcPool.length > 0 ? hashText(text) % state.npcPool.length : 0);
      state.npcPoolIdx = state.npcPool.length > 0 ? (baseIdx + state.npcStreak) % state.npcPool.length : 0;
      updateNpcBubbleLine();
      $("npc-hook-code").textContent = hook;
    } else {
      npcBox.classList.add("hidden");
    }

    // 3. Multi-Clause Box (shown automatically whenever 2+ sub-clauses are detected)
    const cbox = $("clauses-box");
    if (dec.clauses && dec.clauses.spans && dec.clauses.spans.length >= 2 && !dec.clauses.abstained) {
      cbox.classList.remove("hidden");
      const spansWrap = $("clauses-spans");
      spansWrap.innerHTML = "";
      dec.clauses.spans.forEach((spText, idx) => {
        const d = document.createElement("div");
        d.className = "clause-span-item";
        d.textContent = `#${idx + 1}: “${spText}”`;
        spansWrap.appendChild(d);
      });
      const toolsWrap = $("clauses-tools");
      toolsWrap.innerHTML = "";
      dec.clauses.tools.forEach((ct) => {
        const meta = state.idToTool.get(ct.id);
        const pill = document.createElement("span");
        pill.className = "clause-tool-pill";
        pill.textContent = `${meta ? meta.label[state.lang] : ct.key} (${(ct.maxProb * 100).toFixed(1)}%)`;
        toolsWrap.appendChild(pill);
      });
    } else {
      cbox.classList.add("hidden");
    }

    // 4. Full Catalog Score Bars
    const barsWrap = $("tool-bars");
    barsWrap.innerHTML = "";
    dec.ranked.forEach((item) => {
      const meta = state.idToTool.get(item.id);
      const humanName = meta ? meta.label[state.lang] : item.key;
      const pct = Math.min(100, Math.max(0, item.prob * 100));
      const isDirectTop = dec.action === "DIRECT" && dec.shortlist[0] && dec.shortlist[0].id === item.id;

      const row = document.createElement("div");
      row.className = "tool-row " + (item.selected ? "selected" : "pruned");

      const top = document.createElement("div");
      top.className = "tool-row-top";

      const left = document.createElement("div");
      left.className = "tool-title-wrap";
      const nm = document.createElement("span");
      nm.className = "tool-human-name";
      nm.textContent = humanName;
      const kc = document.createElement("code");
      kc.className = "tool-key-code";
      kc.textContent = item.key;
      left.appendChild(nm);
      left.appendChild(kc);

      const right = document.createElement("div");
      right.className = "tool-score-wrap";
      const stTag = document.createElement("span");
      stTag.className = "tool-status-tag " + (item.selected ? "tag-kept" : "tag-pruned");
      stTag.textContent = isDirectTop ? t.directTag : (item.selected ? t.selectedTag : t.prunedTag);
      const pr = document.createElement("span");
      pr.className = "tool-prob";
      pr.textContent = `${pct.toFixed(1)}%`;
      right.appendChild(stTag);
      right.appendChild(pr);

      top.appendChild(left);
      top.appendChild(right);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = `${Math.max(pct, 1.2).toFixed(1)}%`;
      track.appendChild(fill);

      row.appendChild(top);
      row.appendChild(track);
      barsWrap.appendChild(row);
    });

    // 5. Compact Telemetry Footer
    $("telemetry-footer").textContent = t.telemetryRow
      .replace("{hits}", String(dec.hits))
      .replace("{features}", String(dec.features))
      .replace("{energy}", dec.energy.toFixed(3))
      .replace("{emin}", dec.policy.energyMin.toFixed(3))
      .replace("{radius}", dec.radius.toFixed(3));
  }

  function handleTeach() {
    if (!state.wasm || !state.routerHandle) return;
    const text = $("teach-input").value.trim();
    const toolKey = $("teach-tool-select").value;
    if (!text || !state.keyToId.has(toolKey)) return;

    const tid = state.keyToId.get(toolKey);
    const res = callJson(state.wasm._spn_wasm_router_learn_json, [state.routerHandle, tid, text, 0]);
    if (!res.ok) return;
    state.wasm._spn_wasm_router_calibrate(state.routerHandle);

    state.taughtRecords.unshift({
      exampleId: res.exampleId,
      toolKey,
      text,
      elapsedUs: res.elapsedUs.toFixed(1)
    });
    $("teach-input").value = "";

    const cb = $("cert-banner");
    cb.classList.remove("hidden");
    cb.textContent = `${UI[state.lang].certBannerPrefix} learn(#${res.exampleId}) in ${res.elapsedUs.toFixed(1)} µs · active examples = ${res.totalExamples}`;

    renderLedger();
    $("query-input").value = text;
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
    runLiveRoute();
  }

  function handleUnlearn(exampleId) {
    if (!state.wasm || !state.routerHandle) return;
    const res = callJson(state.wasm._spn_wasm_router_unlearn_json, [state.routerHandle, exampleId]);
    if (!res.ok) return;

    state.taughtRecords = state.taughtRecords.filter((r) => r.exampleId !== exampleId);
    const cb = $("cert-banner");
    cb.classList.remove("hidden");
    cb.textContent = `${UI[state.lang].certBannerPrefix} unlearn(#${exampleId}) + compact() in ${res.elapsedUs.toFixed(1)} µs · |W - W*| ≤ ${Number(res.certificate).toExponential(2)}`;

    renderLedger();
    runLiveRoute();
  }

  function updateNpcBubbleLine() {
    const t = UI[state.lang];
    const n = state.npcPool.length;
    if (n === 0) {
      $("npc-line").textContent = "";
      $("npc-reroll-btn").textContent = t.npcNextLineBtn;
      return;
    }
    const idx = ((state.npcPoolIdx % n) + n) % n;
    $("npc-line").textContent = state.npcPool[idx];
    $("npc-reroll-btn").textContent = `${t.npcNextLineBtn} (${idx + 1}/${n})`;
  }

  function renderCodeSnippet() {
    $("code-view").textContent = SNIPPETS[state.codeLang][state.lang];
    document.querySelectorAll(".code-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.codelang === state.codeLang);
    });
  }

  function bindEvents() {
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextLang = btn.dataset.lang;
        if (!UI[nextLang] || nextLang === state.lang) return;
        state.lang = nextLang;
        try {
          window.localStorage.setItem("spinarc_lang", nextLang);
        } catch (_) {}
        applyStaticStrings();
        renderScenarioTabs();
        renderScenarioBannerAndPresets();
        rebuildScenarioRouter(false);
        selectPreset(state.presetIdx);
      });
    });

    $("shadow-toggle-btn").addEventListener("click", () => {
      if (!state.wasm || !state.routerHandle) return;
      state.shadowOn = !state.shadowOn;
      state.wasm._spn_wasm_router_set_lexical_shadow(state.routerHandle, state.shadowOn ? 1 : 0, 0.0);
      syncControlsUI();
      runLiveRoute();
    });

    $("gate-select").addEventListener("change", (e) => {
      if (!state.wasm || !state.routerHandle) return;
      state.gateMode = Number(e.target.value);
      state.wasm._spn_wasm_router_set_scope_gate(state.routerHandle, state.gateMode, 1);
      runLiveRoute();
    });

    $("route-btn").addEventListener("click", () => {
      // Clicking Route again on the same query cycles to the next NPC voice line when in Game NPC mode
      const curText = $("query-input").value.trim();
      if (SCENARIOS[state.scenarioIdx].npcMeta && curText && curText === state.lastNpcQuery && state.npcPool.length > 1) {
        state.npcPoolIdx = (state.npcPoolIdx + 1) % state.npcPool.length;
        updateNpcBubbleLine();
        return;
      }
      runLiveRoute();
    });
    $("npc-reroll-btn").addEventListener("click", () => {
      if (state.npcPool.length > 0) {
        state.npcPoolIdx = (state.npcPoolIdx + 1) % state.npcPool.length;
        updateNpcBubbleLine();
      }
    });
    $("query-input").addEventListener("input", () => {
      document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
      runLiveRoute();
    });
    $("query-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") runLiveRoute();
    });

    $("sample-teach-btn").addEventListener("click", () => {
      const sc = SCENARIOS[state.scenarioIdx];
      if (!sc.sampleTeach) return;
      $("teach-tool-select").value = sc.sampleTeach.toolKey;
      $("teach-input").value = sc.sampleTeach.text[state.lang];
      $("teach-input").focus();
    });

    $("teach-btn").addEventListener("click", handleTeach);
    $("teach-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") handleTeach();
    });

    $("reset-scenario-btn").addEventListener("click", () => {
      rebuildScenarioRouter(false);
      selectPreset(state.presetIdx);
    });

    document.querySelectorAll(".code-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.codeLang = tab.dataset.codelang;
        renderCodeSnippet();
      });
    });
  }

  async function boot() {
    applyStaticStrings();
    renderScenarioTabs();
    renderScenarioBannerAndPresets();
    bindEvents();

    try {
      const [M, spnxBytes] = await Promise.all([window.SpinarcWasm(), fetchTableBytes()]);
      state.wasm = M;
      const ptr = M._malloc(spnxBytes.length);
      M.HEAPU8.set(spnxBytes, ptr);
      state.tableHandle = M._spn_wasm_table_from_bytes(ptr, spnxBytes.length, 0, 0);
      M._free(ptr);

      applyStaticStrings();
      rebuildScenarioRouter(false);
      selectPreset(0);
    } catch (err) {
      $("kpi-engine-val").textContent = `Load error: ${err.message}`;
      console.error(err);
    }
  }

  boot();
})();
