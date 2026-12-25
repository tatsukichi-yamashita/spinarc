// Spinarc C++17 Quickstart: Bulk Onboarding, Causal Discourse Pooling, Conformal Triage, and Lexical Shadow Residual.
#include <cassert>
#include <cstdio>
#include <cstring>

#include "spinarc/spinarc.hpp"

int main(int argc, char** argv) {
  const char* spnx_path = argc > 1 ? argv[1] : "artifacts/spinarc_v1_4teacher_fusion.spnx";
  spinarc::Status st = spinarc::Status::kOk;
  auto table = spinarc::Table::open(spnx_path, nullptr, &st);
  if (!table || st != spinarc::Status::kOk) {
    std::fprintf(stderr, "Failed to open %s (%s)\n", spnx_path, spinarc::status_name(st));
    return 1;
  }

  spinarc::Router::Options opt;
  opt.alpha = 0.02;
  opt.scope_gate = spinarc::ScopeGate::kBonferroniDual;
  spinarc::Router router(table, opt);

  const spinarc::Router::BatchRouteSpec specs[] = {
    {"東京・大阪の明日の天気予報と降水確率を取得する",
     std::strlen("東京・大阪の明日の天気予報と降水確率を取得する"),
     {spinarc::kRequiresArgs, -1}, 0},
    {"指定した時刻に目覚ましアラームをセットする",
     std::strlen("指定した時刻に目覚ましアラームをセットする"),
     {spinarc::kRequiresArgs, -1}, 0},
    {"Execute internal ledger reconciliation endpoint API_LEDGER_X9941",
     std::strlen("Execute internal ledger reconciliation endpoint API_LEDGER_X9941"),
     {spinarc::kRequiresArgs, -1}, 0},
    {"Execute internal ledger reconciliation endpoint API_LEDGER_Z8823",
     std::strlen("Execute internal ledger reconciliation endpoint API_LEDGER_Z8823"),
     {spinarc::kRequiresArgs, -1}, 0},
  };
  uint32_t ids[4] = {};
  assert(router.register_routes_batch(specs, 4, ids) == spinarc::Status::kOk);

  // Enable zero-label Lexical Shadow Residualization (auto-seeded from registered tool texts).
  router.enable_lexical_shadow();
  router.calibrate();

  spinarc::RouteScratch scratch;
  spinarc::Decision d_ja, d_sku;

  const char* q_ja = "朝7時にアラームをセットして、やっぱり大阪の明日の天気を教えて";
  router.route(q_ja, std::strlen(q_ja), scratch, &d_ja);
  assert(d_ja.tools[0] == ids[0]);
  std::printf("[JA Retraction]   action=%u top_tool=%u p1=%.3f\n", d_ja.action, d_ja.tools[0], d_ja.p1);

  const char* q_sku = "Call API_LEDGER_X9941 — wait no, actually call API_LEDGER_Z8823";
  router.route(q_sku, std::strlen(q_sku), scratch, &d_sku);
  assert(d_sku.tools[0] == ids[3]);
  std::printf("[Shadow Residual] action=%u top_tool=%u p1=%.3f\n", d_sku.action, d_sku.tools[0], d_sku.p1);
  return 0;
}
