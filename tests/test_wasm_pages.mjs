// End-to-end verification of Spinarc GitHub Pages WASM SIMD128 runtime & all 75 JA/EN/ZH real-world presets.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const require = createRequire(import.meta.url);

const SpinarcWasm = require(path.join(ROOT, "docs/wasm/spinarc.js"));
const { UI_STRINGS, SCENARIOS, CODE_SNIPPETS } = require(path.join(ROOT, "docs/data/scenarios.js"));

function allocUtf8(M, str) {
  const len = M.lengthBytesUTF8(str) + 1;
  const ptr = M._malloc(len);
  M.stringToUTF8(str, ptr, len);
  return ptr;
}

function callJson(M, fn, argsWithStrings) {
  const ptrs = [];
  const rawArgs = argsWithStrings.map((a) => {
    if (typeof a === "string") {
      const p = allocUtf8(M, a);
      ptrs.push(p);
      return p;
    }
    return a;
  });
  try {
    const outPtr = fn(...rawArgs);
    return JSON.parse(M.UTF8ToString(outPtr));
  } finally {
    for (const p of ptrs) M._free(p);
  }
}

function buildScenarioRouter(M, tableHandle, scenario, lang) {
  // alpha=0.05, audit_rate=0.0 (deterministic demo), min_outcomes=20, min_direct_shots=4
  const r = M._spn_wasm_router_create(tableHandle, 0.05, 0.0, 20, 4, scenario.defaultGate || 0);
  assert.ok(r !== 0, "router_create failed");

  const lines = scenario.tools.map((t) => {
    const cleanDesc = t.desc[lang].replace(/[\t\r\n]+/g, " ");
    return `${t.key}\t${t.flags}\t${t.converseOf}\t0\t${cleanDesc}`;
  });
  const reg = callJson(M, M._spn_wasm_router_register_batch_json, [r, lines.join("\n")]);
  assert.equal(reg.ok, true, `register_batch failed: ${JSON.stringify(reg)}`);

  const keyToId = new Map();
  for (const item of reg.tools) keyToId.set(item.key, item.id);

  for (const t of scenario.tools) {
    const tid = keyToId.get(t.key);
    for (const ex of t.examples[lang]) {
      const lr = callJson(M, M._spn_wasm_router_learn_json, [r, tid, ex, 1]);
      assert.equal(lr.ok, true, `append failed: ${JSON.stringify(lr)}`);
    }
  }
  if (scenario.defaultShadow) {
    assert.equal(M._spn_wasm_router_set_lexical_shadow(r, 1, 0.0), 0);
  }
  const cmp = callJson(M, M._spn_wasm_router_compact_json, [r, 1e-4, 1]);
  assert.equal(cmp.ok, true);
  // Warm up RiskController with 39 audited high-confidence successes + 1 borderline error at 0.55 -> direct_above = 0.55
  assert.equal(M._spn_wasm_router_seed_risk_audit(r, 39, 0.96, 1, 0.55), 0);
  return { r, keyToId, cmp };
}

async function main() {
  // 0. Static DOM ID integrity check between docs/app.js and docs/index.html
  const htmlSrc = fs.readFileSync(path.join(ROOT, "docs/index.html"), "utf8");
  const appSrc = fs.readFileSync(path.join(ROOT, "docs/app.js"), "utf8");
  const htmlIds = new Set([...htmlSrc.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  for (const m of appSrc.matchAll(/\$\("([^"]+)"\)/g)) {
    assert.ok(htmlIds.has(m[1]), `docs/app.js references missing DOM id="${m[1]}" in docs/index.html`);
  }
  assert.ok(fs.existsSync(path.join(ROOT, "docs/.nojekyll")), "docs/.nojekyll missing");
  assert.ok(fs.existsSync(path.join(ROOT, "docs/styles.css")), "docs/styles.css missing");
  assert.ok(fs.existsSync(path.join(ROOT, "docs/favicon.svg")), "docs/favicon.svg missing");
  assert.ok(fs.existsSync(path.join(ROOT, "docs/og-card.png")), "docs/og-card.png missing");
  assert.ok(htmlSrc.includes('property="og:image" content="https://tatsukichi-yamashita.github.io/spinarc/og-card.png"'), "Missing og:image tag");
  assert.ok(htmlSrc.includes('name="twitter:card" content="summary_large_image"'), "Missing twitter:card summary_large_image");

  for (const lang of ["ja", "en", "zh"]) {
    assert.ok(UI_STRINGS[lang], `Missing UI_STRINGS.${lang}`);
    assert.ok(CODE_SNIPPETS.python[lang], `Missing python snippet for ${lang}`);
    assert.ok(CODE_SNIPPETS.cpp[lang], `Missing cpp snippet for ${lang}`);
  }
  assert.equal(SCENARIOS.length, 6);
  const npcSc = SCENARIOS.find((s) => s.id === "game_npc");
  assert.ok(npcSc && npcSc.npcMeta, "game_npc scenario with npcMeta missing");
  assert.equal(npcSc.tools.length, 18, "Expected 18 orthogonal Game NPC intents");
  let totalNpcLines = 0;
  for (const lang of ["ja", "en", "zh"]) {
    assert.ok(npcSc.npcMeta.speaker[lang] && Array.isArray(npcSc.npcMeta.abstainReplies[lang]));
    assert.equal(npcSc.npcMeta.abstainReplies[lang].length, 6);
    totalNpcLines += npcSc.npcMeta.abstainReplies[lang].length;
    for (const t of npcSc.tools) {
      assert.ok(Array.isArray(t.npcReplies[lang]) && t.npcReplies[lang].length === 6 && t.engineHook,
        `Missing 6 npcReplies/engineHook on ${t.key}/${lang}`);
      totalNpcLines += t.npcReplies[lang].length;
    }
  }
  assert.equal(totalNpcLines, 342, "Expected 342 trilingual voiced NPC lines");

  const M = await SpinarcWasm();
  const ver = M.UTF8ToString(M._spn_wasm_version());
  assert.ok(ver.startsWith("1.0.0-wasm"), `Unexpected version: ${ver}`);

  const spnxBytes = fs.readFileSync(path.join(ROOT, "artifacts/spinarc_v1_4teacher_fusion.spnx"));
  const basePtr = M._malloc(spnxBytes.length);
  M.HEAPU8.set(spnxBytes, basePtr);
  const tableHandle = M._spn_wasm_table_from_bytes(basePtr, spnxBytes.length, 0, 0);
  M._free(basePtr);
  assert.ok(tableHandle !== 0, "table_from_bytes failed");

  const tInfo = JSON.parse(M.UTF8ToString(M._spn_wasm_table_info_json(tableHandle)));
  assert.equal(tInfo.ok, true);
  assert.equal(tInfo.dim, 256);
  assert.equal(tInfo.rows, 60000);

  const failures = [];
  let totalChecked = 0;

  for (const sc of SCENARIOS) {
    for (const lang of ["ja", "en", "zh"]) {
      const { r, keyToId } = buildScenarioRouter(M, tableHandle, sc, lang);
      for (const p of sc.presets[lang]) {
        totalChecked++;
        const dec = callJson(M, M._spn_wasm_router_route_json, [r, p.text]);
        const topKey = dec.shortlist[0] ? dec.shortlist[0].key : (dec.ranked[0] ? dec.ranked[0].key : "NONE");
        if (p.expectAction && dec.action !== p.expectAction) {
          failures.push(`${sc.id}/${lang} [${p.tag}]: action=${dec.action} (expected ${p.expectAction}) top=${topKey} p1=${dec.p1} E=${dec.energy}/${dec.policy.energyMin} flags=${dec.flags}`);
        }
        if (p.expectTop && topKey !== p.expectTop) {
          failures.push(`${sc.id}/${lang} [${p.tag}]: top=${topKey} (expected ${p.expectTop}) action=${dec.action} p1=${dec.p1}`);
        }
        if (p.expectFlag && (dec.flags & p.expectFlag) === 0) {
          failures.push(`${sc.id}/${lang} [${p.tag}]: flags=${dec.flags} missing expected bit ${p.expectFlag}`);
        }
        if (p.shadowDemo) {
          M._spn_wasm_router_set_lexical_shadow(r, 0, 0.0);
          const offDec = callJson(M, M._spn_wasm_router_route_json, [r, p.text]);
          M._spn_wasm_router_set_lexical_shadow(r, 1, 0.0);
          const offProb = offDec.ranked.find((x) => x.key === p.expectTop)?.prob ?? 0;
          const onProb = dec.ranked.find((x) => x.key === p.expectTop)?.prob ?? 0;
          if (!(offProb < 0.52 && dec.ranked[0]?.key === p.expectTop && onProb - offProb > 0.10)) {
            failures.push(`${sc.id}/${lang} [${p.tag}] shadow contrast unexpected: off=${offProb} -> on=${onProb}`);
          }
        }
        if (p.expectClauses) {
          const clKeys = dec.clauses.tools.map((x) => x.key);
          for (const want of p.expectClauses) {
            if (!clKeys.includes(want)) {
              failures.push(`${sc.id}/${lang} [${p.tag}]: clauses=${JSON.stringify(clKeys)} missing ${want} (spans=${JSON.stringify(dec.clauses.spans)})`);
            }
          }
        }
      }

      // Also verify live 1-shot learn + unlearn round-trip on sampleTeach!
      const targetId = keyToId.get(sc.sampleTeach.toolKey);
      const teachText = sc.sampleTeach.text[lang];
      const lr = callJson(M, M._spn_wasm_router_learn_json, [r, targetId, teachText, 0]);
      assert.equal(lr.ok, true);
      M._spn_wasm_router_calibrate(r);
      const afterTeach = callJson(M, M._spn_wasm_router_route_json, [r, teachText]);
      if (!afterTeach.ranked[0] || afterTeach.ranked[0].key !== sc.sampleTeach.toolKey) {
        failures.push(`${sc.id}/${lang} [sampleTeach]: ranked[0]=${afterTeach.ranked[0]?.key} expected ${sc.sampleTeach.toolKey}`);
      }
      const ul = callJson(M, M._spn_wasm_router_unlearn_json, [r, lr.exampleId]);
      assert.equal(ul.ok, true);
      assert.ok(ul.certificate < 1e-2, `certificate too large: ${ul.certificate}`);

      M._spn_wasm_router_destroy(r);
    }
  }

  // Extra Stress Test: 36 rough / sloppy / unseen casual gamer inputs across JA, EN, and ZH on the 18-intent Game NPC!
  const sloppyCases = {
    ja: [
      ["おっさんちーっす、元気？", "greet_smalltalk"],
      ["ゴミ装備とか魔物の素材を売って金にしたい", "sell_junk_loot"],
      ["この大剣に雷属性つけてもっと強く鍛えてくれ", "upgrade_enchant_gear"],
      ["ボッタクリだろ、もっと安くまけろよ！", "bargain_haggle"],
      ["なんか金稼げるおいしい仕事ないの？", "accept_bounty_quest"],
      ["すぐ死ぬんだけどどうすりゃ強くなれる？", "build_combat_advice"],
      ["腹減ったし眠い、酒場か宿屋どこ？", "town_directions_inn"],
      ["親父の頬の傷って昔の戦いのやつ？", "npc_backstory"],
      ["さすが名工、最高の剣だ！サンキューな！", "praise_thanks"],
      ["ムカつくジジイだな、ぶっ飛ばすぞコラ", "taunt_hostile"],
      ["ITEM_RX704 って拾ったんだけど鑑定して", "appraise_rx704"],
      ["ReactのuseEffectの無限ループバグを直して", "ABSTAIN"]
    ],
    en: [
      ["yo old timer how ya holding up", "greet_smalltalk"],
      ["take this junk monster loot off my hands for coin", "sell_junk_loot"],
      ["put a fire enchantment on my sword and upgrade it", "upgrade_enchant_gear"],
      ["highway robbery man cut me a cheaper deal", "bargain_haggle"],
      ["got any quests or bounties to make quick gold", "accept_bounty_quest"],
      ["i keep getting wrecked how do i get stronger", "build_combat_advice"],
      ["starving and tired where is the tavern or inn", "town_directions_inn"],
      ["how did you get that jaw scar back in the knights", "npc_backstory"],
      ["awesome craftsmanship thanks a ton mate", "praise_thanks"],
      ["hand over your gold old man or i smash this place", "taunt_hostile"],
      ["can you appraise loot relic ITEM_RX704 for me", "appraise_rx704"],
      ["debug my Kubernetes YAML ingress TLS certificate", "ABSTAIN"]
    ],
    zh: [
      ["嗨老爷子，今天精神头不错啊", "greet_smalltalk"],
      ["收破烂不？把背包里打怪掉的废铁材料卖了换钱", "sell_junk_loot"],
      ["帮我给这把剑附魔雷电属性再精炼强化一下", "upgrade_enchant_gear"],
      ["太黑太贵啦，便宜点给我打个折抹个零头呗", "bargain_haggle"],
      ["最近有啥能赚赏金的委托任务可以接", "accept_bounty_quest"],
      ["老是打不过暴毙，怎么配装才能变强啊", "build_combat_advice"],
      ["又累又饿，镇上的酒馆和休息的旅店往哪走", "town_directions_inn"],
      ["大叔你脸上那道伤疤是以前当骑士留下的吗", "npc_backstory"],
      ["手艺真绝了，多谢大叔帮忙，回头见！", "praise_thanks"],
      ["少废话臭老头，把店里武器交出来不然砸了你的店", "taunt_hostile"],
      ["刚捡到一件 ITEM_RX704 帮我鉴定看看", "appraise_rx704"],
      ["帮我调试一下React前端组件的TypeScript报错", "ABSTAIN"]
    ]
  };
  for (const lang of ["ja", "en", "zh"]) {
    const { r } = buildScenarioRouter(M, tableHandle, npcSc, lang);
    for (const [q, want] of sloppyCases[lang]) {
      totalChecked++;
      const dec = callJson(M, M._spn_wasm_router_route_json, [r, q]);
      if (want === "ABSTAIN") {
        if (dec.action !== "ABSTAIN") {
          failures.push(`sloppy/${lang} [${q}]: action=${dec.action} (expected ABSTAIN) top=${dec.ranked[0]?.key} E=${dec.energy}/${dec.policy.energyMin}`);
        }
      } else {
        const top = dec.shortlist[0] ? dec.shortlist[0].key : dec.ranked[0]?.key;
        if (dec.action === "ABSTAIN" || top !== want) {
          failures.push(`sloppy/${lang} [${q}]: action=${dec.action} top=${top} (expected ${want}) p1=${dec.p1} E=${dec.energy}/${dec.policy.energyMin}`);
        }
      }
    }
    M._spn_wasm_router_destroy(r);
  }

  M._spn_wasm_table_destroy(tableHandle);

  if (failures.length > 0) {
    console.error(`FAILED (${failures.length} / ${totalChecked}):\n` + failures.join("\n"));
    process.exit(1);
  }
  console.log(`PASSED: ${ver} | ${totalChecked} presets + ${SCENARIOS.length * 3} live 1-shot learn/unlearn flows across JA/EN/ZH!`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
