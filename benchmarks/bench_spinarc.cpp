// Reproducible single-core latency & throughput benchmark for Spinarc (including Lexical Shadow Residualization).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "spinarc/spinarc.hpp"

using namespace spinarc;

static double percentile_us(std::vector<double>& v, double q) {
  if (v.empty()) return 0.0;
  const size_t idx = std::min(v.size() - 1, size_t(q * double(v.size())));
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(idx), v.end());
  return v[idx];
}

int main(int argc, char** argv) {
  const char* spnx_path = argc > 1 ? argv[1] : "artifacts/spinarc_v1_4teacher_fusion.spnx";
  Status st = Status::kOk;
  auto table = Table::open(spnx_path, nullptr, &st);
  if (!table || st != Status::kOk) {
    std::fprintf(stderr, "Failed to open %s (%s)\n", spnx_path, status_name(st));
    return 1;
  }

  const char* queries[] = {
    "check my credit card and checking account balance right now",
    "send 50 dollars to bob — wait no, actually check my credit card balance",
    "what is the weather forecast and rain probability in tokyo tomorrow morning",
    "schedule a 30-minute engineering sync meeting on Friday afternoon and invite Alice",
    "東京の天気を教えてやっぱり大阪の明日の天気と降水確率を教えて",
    "昨日は雨と風がすごくて大変でしたね。明日の朝7時にアラームをセットしてください。",
    "クレジットカードの利用明細と今月の引き落とし残高を確認したいです。よろしくお願いします！",
    "cancel order #48291 and refund the payment to my original card api_tool_37",
  };
  constexpr size_t NQ = sizeof(queries) / sizeof(queries[0]);

  // 1. Benchmark encode()
  Scratch scr;
  Encoding enc;
  for (size_t i = 0; i < 2000; ++i) encode(table->view(), queries[i % NQ], std::strlen(queries[i % NQ]), scr, &enc);
  std::vector<double> t_enc;
  t_enc.reserve(20000);
  for (size_t i = 0; i < 20000; ++i) {
    const char* q = queries[i % NQ];
    const size_t len = std::strlen(q);
    const auto t0 = std::chrono::steady_clock::now();
    encode(table->view(), q, len, scr, &enc);
    const auto t1 = std::chrono::steady_clock::now();
    t_enc.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::printf("encode() [256-D causal]        : p50 = %6.2f us | p99 = %6.2f us\n",
              percentile_us(t_enc, 0.50), percentile_us(t_enc, 0.99));

  // 2. Benchmark bulk onboarding + route() + rank() + Lexical Shadow across K = 64, 512, 3794 tools
  for (uint32_t K : {64u, 512u, 3794u}) {
    Router::Options opt;
    opt.alpha = 0.02;
    opt.audit_rate = 0.05f;
    opt.scope_gate = ScopeGate::kBonferroniDual;
    Router router(table, opt);

    std::vector<std::string> descs(K);
    std::vector<Router::BatchRouteSpec> specs(K);
    char buf[160];
    for (uint32_t c = 0; c < K; ++c) {
      const int n = std::snprintf(buf, sizeof(buf),
                                  "api_tool_%u category_%u: execute domain action %u with structured parameters %s",
                                  c, c % 29u, c * 7u, queries[c % NQ]);
      descs[c].assign(buf, size_t(n));
      specs[c].text = descs[c].data();
      specs[c].len = descs[c].size();
      specs[c].info = {c % 2 ? kRequiresArgs : 0u, -1};
      specs[c].is_json = 0;
    }
    const auto tb0 = std::chrono::steady_clock::now();
    router.register_routes_batch(specs.data(), K);
    const auto tb1 = std::chrono::steady_clock::now();
    const double bulk_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    RouteScratch rscr;
    Decision dec;
    uint32_t top_ids[16];
    float top_scores[16];

    for (size_t i = 0; i < 1000; ++i) {
      router.route(queries[i % NQ], std::strlen(queries[i % NQ]), rscr, &dec);
      router.rank(queries[i % NQ], std::strlen(queries[i % NQ]), rscr, top_ids, top_scores, 16);
    }

    const size_t iters = K > 1000 ? 6000 : 12000;
    std::vector<double> t_route, t_rank, t_shadow;
    t_route.reserve(iters);
    t_rank.reserve(iters);
    t_shadow.reserve(iters);
    for (size_t i = 0; i < iters; ++i) {
      const char* q = queries[i % NQ];
      const size_t len = std::strlen(q);
      const auto t0 = std::chrono::steady_clock::now();
      router.route(q, len, rscr, &dec);
      const auto t1 = std::chrono::steady_clock::now();
      t_route.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

      const auto t2 = std::chrono::steady_clock::now();
      router.rank(q, len, rscr, top_ids, top_scores, 16);
      const auto t3 = std::chrono::steady_clock::now();
      t_rank.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
    }

    router.enable_lexical_shadow();
    for (size_t i = 0; i < 500; ++i) router.route(queries[i % NQ], std::strlen(queries[i % NQ]), rscr, &dec);
    for (size_t i = 0; i < iters; ++i) {
      const char* q = queries[i % NQ];
      const size_t len = std::strlen(q);
      const auto t0 = std::chrono::steady_clock::now();
      router.route(q, len, rscr, &dec);
      const auto t1 = std::chrono::steady_clock::now();
      t_shadow.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    std::printf("onboard  [K=%4u batch]        : total = %6.1f ms\n", K, bulk_ms);
    std::printf("route()  [K=%4u]              : p50 = %6.2f us | p99 = %6.2f us\n",
                K, percentile_us(t_route, 0.50), percentile_us(t_route, 0.99));
    std::printf("rank@16  [K=%4u]              : p50 = %6.2f us | p99 = %6.2f us\n",
                K, percentile_us(t_rank, 0.50), percentile_us(t_rank, 0.99));
    std::printf("route()+Shadow [K=%4u]        : p50 = %6.2f us | p99 = %6.2f us\n",
                K, percentile_us(t_shadow, 0.50), percentile_us(t_shadow, 0.99));
  }

  // 3. Benchmark online LiveHead::learn() + unlearn() at K = 128
  {
    LiveHead head(256);
    char buf[128];
    for (uint32_t c = 0; c < 128; ++c) {
      uint32_t cid = 0;
      head.add_class(&cid);
      const int n = std::snprintf(buf, sizeof(buf), "tool_%u %s", c, queries[c % NQ]);
      encode(table->view(), buf, size_t(n), scr, &enc);
      uint64_t eid = 0;
      head.learn(enc.z, enc.radius, cid, &eid);
    }
    std::vector<double> t_learn;
    t_learn.reserve(400);
    for (uint32_t i = 0; i < 400; ++i) {
      const char* q = queries[i % NQ];
      encode(table->view(), q, std::strlen(q), scr, &enc);
      uint64_t eid = 0;
      const auto t0 = std::chrono::steady_clock::now();
      head.learn(enc.z, enc.radius, i % 128u, &eid);
      const auto t1 = std::chrono::steady_clock::now();
      t_learn.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      if (i % 3 == 2) head.unlearn(eid);
    }
    std::printf("LiveHead::learn() [K= 128]     : p50 = %6.2f us | p99 = %6.2f us\n",
                percentile_us(t_learn, 0.50), percentile_us(t_learn, 0.99));
  }
  return 0;
}
