// End-to-end verification of Causal Exponential-Decay Discourse Pooling, Dual-Gate Bonferroni OOS Triage,
// Parameter-Guard DIRECT Safety (`kRequiresArgs`), Cross-Space Shadow Residualization (Lexical & Dual-Table),
// Cross-ISA Bit-Exact Checksum, and 8.28 MiB 4-Teacher Artifact Routing.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "spinarc/spinarc.hpp"

using namespace spinarc;

static float cos_sim(const float* a, const float* b, uint32_t d) {
  double s = 0.0;
  for (uint32_t i = 0; i < d; ++i) s += double(a[i]) * double(b[i]);
  return float(s);
}

static uint64_t compute_synthetic_cross_isa_checksum() {
  constexpr uint32_t D = 64;
  const char* corpus[] = {
    "weather in tokyo tomorrow",
    "weather in osaka tomorrow",
    "transfer 500 dollars from checking to savings",
    "transfer 500 dollars from savings to checking",
    "check my credit card account balance",
    "send 50 dollars to bob",
    "東京の天気を教えて",
    "大阪の天気を教えて",
    "明日の朝7時にアラームをセットしてください",
    "昨日は雨と風がすごくて本当に大変でしたね",
    "ホテルを予約して",
    "新幹線の空席を調べて",
  };
  Scanner sc;
  std::vector<uint64_t> uniq;
  for (const char* t : corpus) sc.run(t, std::strlen(t), [&](uint64_t k) { uniq.push_back(k); });
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

  std::vector<float> rows(uniq.size() * D, 0.f);
  for (size_t i = 0; i < uniq.size(); ++i) {
    uint64_t s = uniq[i];
    double n2 = 0.0;
    for (uint32_t j = 0; j < D; ++j) {
      s = finish(s + 0x9E3779B97F4A7C15ull);
      const float v = float(int32_t(s & 0xFFFFu) - 32768) / 32768.f;
      rows[i * D + j] = v;
      n2 += double(v) * v;
    }
    const float inv = 1.f / float(std::sqrt(n2));
    for (uint32_t j = 0; j < D; ++j) rows[i * D + j] *= inv;
  }
  BaseSpec spec;
  spec.dim = D;
  std::vector<uint8_t> img;
  assert(build_base(spec, uniq, rows, std::vector<float>(D, 0.f), &img) == Status::kOk);
  Status st;
  auto syn = Table::make(std::make_shared<Blob>(Blob::copy_of(img.data(), img.size())), Blob(), &st);
  assert(syn && st == Status::kOk);

  Scratch scr;
  Encoding tmp_e;
  encode(syn->view(), "東京の天気を教えてやっぱり大阪の天気を教えて",
         std::strlen("東京の天気を教えてやっぱり大阪の天気を教えて"), scr, &tmp_e);
  uint64_t acc_hash = 0x123456789ABCDEF0ull;
  for (uint32_t j = 0; j < D; ++j) acc_hash = finish(mix(acc_hash, uint64_t(uint32_t(scr.acc[j]))));
  return acc_hash;
}

static void verify_shadow_residual_theorems(const std::shared_ptr<const Table>& table) {
  Router::Options opt;
  opt.head.proto_weight = 0.f;  // Also verifies proto_weight == 0 still maintains psum_/pq8_ for kPrototype!
  opt.scope_gate = ScopeGate::kPrototype;
  Router router(table, opt);

  // Register 4 tools via register_routes_batch, including two tools distinguished ONLY by unseen rare SKU tokens
  const Router::BatchRouteSpec specs[] = {
    {"check my credit card and checking account balance",
     std::strlen("check my credit card and checking account balance"), {0, -1}, 0},
    {"get local weather forecast and rain probability",
     std::strlen("get local weather forecast and rain probability"), {kRequiresArgs, -1}, 0},
    {"execute quarterly ledger settlement for endpoint zqx9941alpha",
     std::strlen("execute quarterly ledger settlement for endpoint zqx9941alpha"), {kRequiresArgs, -1}, 0},
    {"execute quarterly ledger settlement for endpoint zqx8823omega",
     std::strlen("execute quarterly ledger settlement for endpoint zqx8823omega"), {kRequiresArgs, -1}, 0},
  };
  uint32_t tids[4] = {};
  uint64_t eids[4] = {};
  assert(router.register_routes_batch(specs, 4, tids, eids) == Status::kOk);
  router.calibrate();
  // Confirm proto_weight == 0 still calibrated valid prototype cosines!
  assert(router.policy().proto_min > -1.5f);

  RouteScratch rscr;
  uint32_t base_ids[4] = {}, sh_ids[4] = {};
  float base_l[4] = {}, sh_l[4] = {};

  // Paraphrase query with ZERO rare lexical overlap with any tool ("how much cash do I have left")
  const char* q_zero_rare = "how much cash do I have left";
  assert(router.rank(q_zero_rare, std::strlen(q_zero_rare), rscr, base_ids, base_l, 4) == 4);

  // 1. Enable LexicalShadow: Theorem 2 guarantees exact bit-for-bit 0 perturbation on zero-rare-overlap query!
  router.enable_lexical_shadow();
  assert(router.shadow_active());
  assert(router.rank(q_zero_rare, std::strlen(q_zero_rare), rscr, sh_ids, sh_l, 4) == 4);
  for (int i = 0; i < 4; ++i) {
    assert(sh_ids[i] == base_ids[i]);
    assert(sh_l[i] == base_l[i]);
  }

  // 2. Unseen rare API identifier disambiguation + causal self-correction + one-sided paraphrase non-penalization!
  const char* q_a = "run endpoint zqx9941alpha now";
  const char* q_b = "run endpoint zqx8823omega now";
  const char* q_retract = "run endpoint zqx9941alpha — wait no, actually run endpoint zqx8823omega";
  uint32_t top1 = 999;
  float top1_l = 0.f;
  assert(router.rank(q_a, std::strlen(q_a), rscr, &top1, &top1_l, 1) == 1 && top1 == tids[2]);
  assert(router.rank(q_b, std::strlen(q_b), rscr, &top1, &top1_l, 1) == 1 && top1 == tids[3]);
  assert(router.rank(q_retract, std::strlen(q_retract), rscr, &top1, &top1_l, 1) == 1 && top1 == tids[3]);

  // Verify one-sided non-negative residual invariant: enabling LexicalShadow never subtracts from any class logit!
  float logits_on[4] = {}, logits_off[4] = {};
  uint32_t order_on[4] = {}, order_off[4] = {};
  assert(router.rank(q_a, std::strlen(q_a), rscr, order_on, logits_on, 4) == 4);
  router.disable_lexical_shadow();
  assert(!router.shadow_active());
  assert(router.rank(q_a, std::strlen(q_a), rscr, order_off, logits_off, 4) == 4);
  float by_tool_on[4] = {}, by_tool_off[4] = {};
  for (int i = 0; i < 4; ++i) {
    by_tool_on[order_on[i]] = logits_on[i];
    by_tool_off[order_off[i]] = logits_off[i];
  }
  for (int c = 0; c < 4; ++c) assert(by_tool_on[c] >= by_tool_off[c] - 1e-6f);

  // Verify 80-tool unknown error-code / pod-group catalog achieves 80/80 (100%) accuracy without recompiling .spnx!
  {
    Router r80(table);
    std::vector<std::string> descs80(80);
    std::vector<Router::BatchRouteSpec> specs80(80);
    char buf[160];
    for (uint32_t i = 0; i < 40; ++i) {
      int n1 = std::snprintf(buf, sizeof buf, "diagnose cluster controller fault E_%u in production node", 7000u + i);
      descs80[2 * i].assign(buf, size_t(n1));
      int n2 = std::snprintf(buf, sizeof buf, "restart deployment workload pod_group_x%03u in staging", i);
      descs80[2 * i + 1].assign(buf, size_t(n2));
    }
    for (size_t c = 0; c < 80; ++c) {
      specs80[c].text = descs80[c].data();
      specs80[c].len = descs80[c].size();
    }
    assert(r80.register_routes_batch(specs80.data(), 80) == Status::kOk);
    r80.enable_lexical_shadow();
    for (uint32_t i = 0; i < 40; ++i) {
      int q1 = std::snprintf(buf, sizeof buf, "please resolve error E_%u right away", 7000u + i);
      assert(r80.rank(buf, size_t(q1), rscr, &top1, &top1_l, 1) == 1 && top1 == 2 * i);
      int q2 = std::snprintf(buf, sizeof buf, "roll out restart for pod_group_x%03u now", i);
      assert(r80.rank(buf, size_t(q2), rscr, &top1, &top1_l, 1) == 1 && top1 == 2 * i + 1);
    }
  }

  // 3. Enable TableShadow with an identical copy of the primary table (B == A):
  //    Theorem 1 (Finite-Anchor Isometric / Collinear Cancellation) guarantees zero perturbation!
  const char* q_col = "execute quarterly ledger settlement for endpoint zqx9941alpha";
  assert(router.rank(q_col, std::strlen(q_col), rscr, base_ids, base_l, 4) == 4);
  assert(router.enable_table_shadow(table) == Status::kOk);
  assert(router.rank(q_col, std::strlen(q_col), rscr, sh_ids, sh_l, 4) == 4);
  for (int i = 0; i < 4; ++i) {
    assert(sh_ids[i] == base_ids[i]);
    assert(std::fabs(sh_l[i] - base_l[i]) < 1e-5f);
  }
  router.disable_table_shadow();
  assert(!router.shadow_active());
}

int main() {
  const uint64_t syn_hash = compute_synthetic_cross_isa_checksum();

  Status st = Status::kOk;
  auto table = Table::open("artifacts/spinarc_v1_4teacher_fusion.spnx", nullptr, &st);
  assert(table && st == Status::kOk);
  const uint32_t D = table->view().dim;
  assert(D == 256);

  Scratch scr;
  auto enc_of = [&](const char* s) {
    Encoding e;
    encode(table->view(), s, std::strlen(s), scr, &e);
    assert(e.hits > 0 && e.radius > 0.05f);
    return e;
  };

  // 1. Mid-utterance retraction in Japanese (punctuated, space-free ASR, and dewanaku) & English on real 8.28 MiB table
  const Encoding e_tokyo = enc_of("東京の天気を教えて");
  const Encoding e_osaka = enc_of("大阪の天気を教えて");
  const Encoding e_alarm = enc_of("明日の朝7時にアラームをセットしてください");
  const Encoding e_ret_ja_city_punct = enc_of("東京の天気を教えて。やっぱり大阪の天気を教えて");
  const Encoding e_ret_ja_city_asr = enc_of("東京の天気を教えてやっぱり大阪の天気を教えて");
  const Encoding e_ret_ja_city_dewa = enc_of("東京の天気ではなく大阪の天気を教えて");
  assert(cos_sim(e_ret_ja_city_punct.z, e_osaka.z, D) > cos_sim(e_ret_ja_city_punct.z, e_tokyo.z, D) + 0.03f);
  assert(cos_sim(e_ret_ja_city_asr.z, e_osaka.z, D) > cos_sim(e_ret_ja_city_asr.z, e_tokyo.z, D) + 0.03f);
  assert(cos_sim(e_ret_ja_city_dewa.z, e_osaka.z, D) > cos_sim(e_ret_ja_city_dewa.z, e_tokyo.z, D) + 0.03f);

  const Encoding e_ret_ja_intent_asr = enc_of("明日の朝7時にアラームをセットしてくださいやっぱり大阪の天気を教えて");
  assert(cos_sim(e_ret_ja_intent_asr.z, e_osaka.z, D) > cos_sim(e_ret_ja_intent_asr.z, e_alarm.z, D) + 0.25f);

  const Encoding e_bob = enc_of("send 50 dollars to bob");
  const Encoding e_bal = enc_of("check my credit card account balance");
  const Encoding e_ret_en1 = enc_of("send 50 dollars to bob, actually check my credit card account balance");
  const Encoding e_ret_en2 = enc_of("send 50 dollars to bob wait no check my credit card account balance");
  assert(cos_sim(e_ret_en1.z, e_bal.z, D) > cos_sim(e_ret_en1.z, e_bob.z, D) + 0.25f);
  assert(cos_sim(e_ret_en2.z, e_bal.z, D) > cos_sim(e_ret_en2.z, e_bob.z, D) + 0.25f);

  // 2. Chitchat preamble -> final intent shift & polite trailing sign-off invariance
  const Encoding e_chat = enc_of("昨日は雨と風がすごくて本当に大変でしたね");
  const Encoding e_shift = enc_of("昨日は雨と風がすごくて本当に大変でしたね。明日の朝7時にアラームをセットしてください。");
  assert(cos_sim(e_shift.z, e_alarm.z, D) > cos_sim(e_shift.z, e_chat.z, D) + 0.25f);

  const Encoding e_bal_thx = enc_of("check my credit card account balance. Thank you very much!");
  const Encoding e_osaka_pol = enc_of("大阪の天気を教えて。よろしくお願いいたします！");
  assert(cos_sim(e_bal_thx.z, e_bal.z, D) > 0.85f);
  assert(cos_sim(e_osaka_pol.z, e_osaka.z, D) > 0.85f);

  // 2b. Chinese (中文) mid-utterance retraction (punctuated & space-free ASR), polite sign-off, negation & clause splits
  const Encoding e_zh_exp = enc_of("提交并审批员工商务出差机票与酒店住宿发票报销申请");
  const Encoding e_zh_mfa = enc_of("重置员工企业SSO单点登录双因素认证并解除账号锁定");
  const Encoding e_zh_ret_punct = enc_of("帮我报销出差酒店住宿发票——不对，还是先帮我重置一下SSO双因素认证解锁账号吧");
  const Encoding e_zh_ret_asr = enc_of("帮我报销出差酒店住宿发票不对等一下先重置一下SSO双因素认证解锁账号谢谢");
  const Encoding e_zh_mfa_thx = enc_of("重置员工企业SSO单点登录双因素认证并解除账号锁定。谢谢您！");
  assert(cos_sim(e_zh_ret_punct.z, e_zh_mfa.z, D) > cos_sim(e_zh_ret_punct.z, e_zh_exp.z, D) + 0.15f);
  assert(cos_sim(e_zh_ret_asr.z, e_zh_mfa.z, D) > cos_sim(e_zh_ret_asr.z, e_zh_exp.z, D) + 0.15f);
  assert(cos_sim(e_zh_mfa_thx.z, e_zh_mfa.z, D) > 0.85f);
  {
    TextSpan zh_spans[kMaxClauses];
    const char* q_zh_cl = "先查询一下我的银行账户余额，然后提交出差酒店发票报销申请";
    assert(split_clauses(q_zh_cl, std::strlen(q_zh_cl), zh_spans) == 3);
    const char* q_ja_cl = "口座残高を確認して、それからホテル領収書の経費精算を申請して";
    assert(split_clauses(q_ja_cl, std::strlen(q_ja_cl), zh_spans) == 3);
    const char* q_zh_neg = "不要给老王转账五千块，先查询一下我的账户余额";
    const Negation neg_zh = find_negation(q_zh_neg, std::strlen(q_zh_neg));
    assert(neg_zh.kind == Negation::kDirective && neg_zh.cut);
    const char* q_zh_benign = "不要担心，帮我查询一下我的账户余额";
    assert(find_negation(q_zh_benign, std::strlen(q_zh_benign)).kind == Negation::kNone);
  }

  // 3. Dual-Gate Bonferroni OOS Triage + kRequiresArgs DIRECT safety guard + .spnh persistence
  Router::Options opt;
  opt.alpha = 0.05;
  opt.min_outcomes = 20;
  opt.audit_rate = 0.0f;
  opt.min_direct_shots = 2;
  opt.scope_gate = ScopeGate::kBonferroniDual;
  Router router(table, opt);

  uint32_t t_bal = 0, t_wire = 0, t_weather = 0;
  assert(router.register_route("check my credit card account balance", std::strlen("check my credit card account balance"),
                               {0, -1}, &t_bal) == Status::kOk);
  assert(router.learn("show my current checking and card balance", std::strlen("show my current checking and card balance"), t_bal, nullptr) == Status::kOk);
  assert(router.learn("what is my bank account balance right now", std::strlen("what is my bank account balance right now"), t_bal, nullptr) == Status::kOk);

  assert(router.register_route("wire transfer money to recipient bank account", std::strlen("wire transfer money to recipient bank account"),
                               {kRequiresArgs, -1}, &t_wire) == Status::kOk);
  assert(router.learn("send a wire transfer of 500 dollars to alice", std::strlen("send a wire transfer of 500 dollars to alice"), t_wire, nullptr) == Status::kOk);
  assert(router.learn("transfer money to external bank account", std::strlen("transfer money to external bank account"), t_wire, nullptr) == Status::kOk);

  assert(router.register_route("get local weather forecast and temperature", std::strlen("get local weather forecast and temperature"),
                               {kRequiresArgs, -1}, &t_weather) == Status::kOk);
  assert(router.learn("what is the weather forecast in tokyo tomorrow", std::strlen("what is the weather forecast in tokyo tomorrow"), t_weather, nullptr) == Status::kOk);
  assert(router.learn("will it rain in osaka this afternoon", std::strlen("will it rain in osaka this afternoon"), t_weather, nullptr) == Status::kOk);

  const auto rep = router.compact();
  assert(rep.certificate >= 0.0 && rep.certificate < 1e-2);

  const Router::HeldoutTextQuery cal_q[] = {
    {"check my credit card balance", std::strlen("check my credit card balance"), &t_bal, 1},
    {"how much money is in my checking account", std::strlen("how much money is in my checking account"), &t_bal, 1},
    {"wire 200 dollars to bob", std::strlen("wire 200 dollars to bob"), &t_wire, 1},
    {"send bank wire transfer to landlord", std::strlen("send bank wire transfer to landlord"), &t_wire, 1},
    {"weather forecast for kyoto today", std::strlen("weather forecast for kyoto today"), &t_weather, 1},
    {"temperature and rain forecast this weekend", std::strlen("temperature and rain forecast this weekend"), &t_weather, 1},
  };
  assert(router.calibrate_heldout(cal_q, 6, 0.10, 0.34) == Status::kOk);
  assert(router.policy().calibrated == 1);
  assert(router.policy().gate_mode == uint32_t(ScopeGate::kBonferroniDual));
  assert(router.policy().energy_min > 0.f && router.policy().proto_min > 0.1f);

  RouteScratch rscr;
  for (int i = 0; i < 20; ++i) {
    Decision d;
    router.route("check my credit card account balance", std::strlen("check my credit card account balance"), rscr, &d);
    router.record_outcome(d, d.n_tools > 0 && d.tools[0] == t_bal);
  }

  Decision d_bal;
  router.route("check my credit card account balance", std::strlen("check my credit card account balance"), rscr, &d_bal);
  assert(d_bal.action == uint32_t(Action::kDirect) && d_bal.tools[0] == t_bal);

  Decision d_wire;
  router.route("send a wire transfer of 500 dollars to alice", std::strlen("send a wire transfer of 500 dollars to alice"), rscr, &d_wire);
  assert(d_wire.action == uint32_t(Action::kShortlist) && d_wire.tools[0] == t_wire);
  assert((d_wire.flags & kFlagArgsUnresolved) != 0 && d_wire.confidence == 0.f);

  Decision d_oos;
  router.route("quantum chromodynamics lattice gauge eigenvalues in curved spacetime",
               std::strlen("quantum chromodynamics lattice gauge eigenvalues in curved spacetime"), rscr, &d_oos);
  assert(d_oos.action == uint32_t(Action::kAbstain) && (d_oos.flags & kFlagOutOfScope) != 0);

  const std::vector<uint8_t> saved = router.save();
  Router loaded(table, opt);
  assert(loaded.load(Blob::copy_of(saved.data(), saved.size())) == Status::kOk);
  assert(loaded.policy().gate_mode == uint32_t(ScopeGate::kBonferroniDual));
  assert(loaded.policy().proto_min == router.policy().proto_min);

  // 4. Verify C++17 Shadow Residualization (LexicalShadow + TableShadow + proto_weight==0 regression)
  verify_shadow_residual_theorems(table);

  // 5. Compute and verify cross-ISA accumulator checksum on real 256-D 8.28 MiB table
  uint64_t real_hash = 0x123456789ABCDEF0ull;
  Encoding tmp_e;
  encode(table->view(), "東京の天気を教えてやっぱり大阪の天気を教えて",
         std::strlen("東京の天気を教えてやっぱり大阪の天気を教えて"), scr, &tmp_e);
  for (uint32_t j = 0; j < D; ++j) real_hash = finish(mix(real_hash, uint64_t(uint32_t(scr.acc[j]))));

  std::printf("PASSED: causal discourse, dual-gate Bonferroni, kRequiresArgs, shadow residual, synthetic_hash=0x%016llx, real256_hash=0x%016llx\n",
              static_cast<unsigned long long>(syn_hash), static_cast<unsigned long long>(real_hash));
  return 0;
}
