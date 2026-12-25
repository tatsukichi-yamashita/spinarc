# Spinarc

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25628627.svg)](https://doi.org/10.5281/zenodo.25628627)
[![PyPI](https://img.shields.io/pypi/v/spinarc.svg)](https://pypi.org/project/spinarc/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20Zero--Dependency-00599C.svg)](include/spinarc/spinarc.hpp)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20Zero--Dep-3776AB.svg)](spinarc/__init__.py)
[![Live WASM Demo](https://img.shields.io/badge/Live_Demo-WASM_SIMD128_(JA%2FEN%2FZH)-10b981.svg)](https://tatsukichi-yamashita.github.io/spinarc/)

**Spinarc** is a zero-dependency C++17 / C11 / Python **microsecond CPU tool & intent routing engine** combining causal discourse-decay pooling, **zero-label Cross-Space Shadow Residualization** (eliminating common-word double-counting while recovering exact rare API/SKU identifiers), sub-millisecond drift-free online learning & record unlearning (`LiveHead`), and distribution-free conformal selective triage (`DIRECT`, `SHORTLIST`, `ABSTAIN`).

Instead of keeping a multi-gigabyte GPU bi-encoder on the critical path of every agent turn, Spinarc distills multi-teacher foundation embeddings (including cross-paradigm consensus between contrastive bi-encoders and spectrally whitened generative LLMs) into a single **`8.28 MiB` read-only `mmap` Cuckoo table** (`.spnx`) with optional kilobyte-scale transactional tenant overlays (`.spnd`), executing full routing and triage in **5–46 microseconds on a single CPU core** with **zero heap allocation** on the hot path.

> 日本語の設計解説・統計モデリングおよびシャドウ残差のアーキテクチャガイドは [docs/ARCHITECTURE_JA.md](docs/ARCHITECTURE_JA.md) を参照してください。

---

## Measured Single-Core Performance

Pinned to a single Intel Xeon Platinum 8370C core (`taskset -c 0`, 256-D 4-teacher `.spnx` table, [`benchmarks/bench_spinarc.cpp`](benchmarks/bench_spinarc.cpp)):

| Operation | 256-bit YMM AVX-512VL+VNNI ($p_{50}$ / $p_{99}$) | Pure AVX2 + FMA ($p_{50}$ / $p_{99}$) | Heap Allocs |
|---|---:|---:|---:|
| `encode()` (256-D causal pooling) | **`4.46` / `6.18` µs** | `4.67` / `8.29` µs | `0` |
| `route()` ($K = 64$ tools) | **`5.83` / `9.70` µs** | `6.15` / `13.02` µs | `0` |
| `route() + LexicalShadow` ($K = 64$) | **`10.16` / `16.73` µs** | `10.75` / `20.36` µs | `0` |
| `route()` ($K = 512$ tools) | **`8.27` / `12.75` µs** | `9.36` / `17.52` µs | `0` |
| `rank@16` ($K = 512$ tools) | **`7.03` / `10.23` µs** | `8.04` / `15.37` µs | `0` |
| `route() + LexicalShadow` ($K = 512$) | **`10.84` / `34.64` µs** | `11.84` / `43.78` µs | `0` |
| `route()` ($K = 3{,}794$ tools) | **`31.04` / `54.03` µs** | `36.51` / `63.09` µs | `0` |
| `rank@16` ($K = 3{,}794$ tools) | **`22.82` / `41.47` µs** | `28.06` / `53.46` µs | `0` |
| `route() + LexicalShadow` ($K = 3{,}794$) | **`46.50` / `167.99` µs** | `48.33` / `175.00` µs | `0` |
| `LiveHead::learn()` ($K = 128$, online) | **`270.5` / `356.7` µs** | `266.5` / `383.9` µs | amortized `0` |
| Bulk catalog onboarding (`K = 64` / `512` / `3,794`) | **`7.2 ms` / `146 ms` / `9.55 s`** | `6.7 ms` / `149 ms` / `9.84 s` | writer-only |

---

## Key Capabilities

1. **Cross-ISA Bit-Exact Integer Kernel (`8.28 MiB` `.spnx` + `.spnd` Tenant Overlays)**
   - 64-byte cache-line-aligned 10-way Cuckoo buckets (`Bucket10`) + `INT4 × U7` quantized rows (`60,000 × 256-D` in `8.28 MiB`), scored without 512-bit ZMM turbo-frequency downclocking.
   - **100% bit-for-bit identical integer accumulation** across Scalar, x86-64 SSE2, x86-64 AVX2, x86-64 AVX-512VL+VNNI, ARM64 NEON (Apple Silicon / Graviton), and WebAssembly SIMD128.
   - Zero-dictionary UTF-8 NFC/casefold mixed-script scanner (`scanner_id = 0x0103`) with **Causal Exponential-Decay Discourse Pooling**: resolves mid-utterance self-corrections (`"actually"`, `"wait no"`, `"never mind"`, `"やっぱり"`, `"ではなく"`, including space-free ASR) and chitchat preambles while keeping polite trailing sign-offs invariant.

2. **Zero-Label Cross-Space Shadow Residualization (`include/spinarc/shadow.hpp` & `spinarc.shadow`)**
   - **Zero overhead when disabled** (default OFF: `nullptr` RCU pointer, 0 bytes, 0 extra cycles).
   - **In-Memory Lexical Shadow (`enable_lexical_shadow`)**: Targets strictly `.spnx`-OOV identifiers (e.g., `E_7042`, `pod_group_x042`, unseen SKUs) and ultra-specific class terms ($\le \max(1, K/40)$ classes) in bounded $[0, 1]$ unit-cosine space, applying **one-sided positive innovation** $\max(0, c_{\text{act}}(q) - \hat{c}(p^A(q)))$ gated by $m / (m + \kappa)$. Guarantees **zero penalty on natural-language paraphrases** and **exact zero perturbation on zero-rare-overlap queries**, while lifting unseen 80-tool error-code/SKU routing from `2.5%` to `100.0%` without recompiling `.spnx`.
   - **Dual-Table & External Plug-In Shadow (`enable_table_shadow`, `ShadowBridge`, `sequential_shadow_ensemble`)**: Fuses a secondary `.spnx` table (e.g., combining `nl-fewshot` `U+B` with `tool-schema` `U+B+S`) or external Python embeddings/retrievers with **zero labeled data**, finite-anchor isometric collinear cancellation ($B = Q A \implies 0$ perturbation), and automatic manifold-coherence noise abstention ($\rho_B \to 0$).

3. **Prototype-Anchored Online `LiveHead` & Certified Record Unlearning**
   - Strongly convex prototype-anchored multinomial logistic head (`LiveHead`) with uniform-prior Bayes shot-balance correction and cache-tiled `compact()`: onboards single tools in **sub-millisecond** online `learn()` steps or full 3,794-tool catalogs via `register_tools_batch()`.
   - Drift-free `FP64` prototype sums + `unlearn(example_id)` and `compact()` returning an explicit double-precision gradient optimality certificate on the surviving dataset.
   - Wait-free 4-slot Read-Copy-Update (`SnapshotCell`) so concurrent reader threads never block during live onboarding, shadow updates, or unlearning.

4. **Conformal Selective Triage (`DIRECT` / `SHORTLIST` / `ABSTAIN`) & Dual-Gate OOS Rejection**
   - **Online Conformal Risk Control (`RiskController`)**: bounds marginal wrong-`DIRECT` execution error via random audit feedback while guarding parameterized or state-mutating tools (`kRequiresArgs` / `REQUIRES_ARGS`, `kSameTypeArgs` / `SAME_TYPE_ARGS`, mutual converse pairs, and negation directives).
   - **Three Calibrated Scope Gates (`ScopeGate`)** with both zero-heldout LOO (`calibrate()`) and exact finite-sample split-conformal calibration (`calibrate_heldout()`, `calibrate_clauses_heldout()`):
     - `kEnergy` (`"energy"`): radius-modulated logit energy $E(x)$ — best for broad, domain-agnostic base tables.
     - `kPrototype` (`"prototype"`): maximum spherical unit-prototype cosine $S_{\text{proto}}(z)$ — invariant to logit prior shifts.
     - `kBonferroniDual` (`"bonferroni"`): split-budget Bonferroni intersection $E_{\min}(\epsilon/2) \cap S_{\text{proto}}(\epsilon/2)$ — finite-sample union bound $\le \epsilon$ on exchangeable in-scope requests while tightening out-of-scope rejection.

5. **Deterministic Multi-Core Offline Compiler, Procrustes Consensus & Student-Shadow Boosting (`tools/spinarc_build.py`)**
   - `fuse`: Tempered spectral whitening ($\Sigma^{-\gamma}$) + Orthogonal Procrustes alignment to fuse contrastive bi-encoders and generative LLM hidden states into a shared 256-D consensus target (optimal when distilling into a **single fixed-dimension 256-D `.spnx` table** without splitting or starving primary dimensions).
   - `base` / `delta`: 64-block fixed-tree-reduction OpenMP CG ridge solver & post-quantization corpus-mean pass (100% byte-for-bit identical across thread counts) + stationary removal-cost pruning + discrete `INT4×U7` coordinate-descent polish.
   - `boost`: **Student-Shadow Boosting Distillation** — subtracts the Nadaraya-Watson shadow $\hat{T}_B(p^{S_1}(x))$ predicted by an already-compiled primary student `.spnx` ($S_1$) from a teacher $T_B$, and distills **100% of a compact kilobyte-scale sidecar `.spnx` (e.g., `64-D × 4,000 rows ≈ 190 KiB`) exclusively onto $S_1$'s hash-collision and row-budget blind spots**, ready for `router.enable_table_shadow("boost_sidecar.spnx")` (plus `spinarc.logit_shadow_distill_targets` for multi-teacher logit distillation).

---

## Quickstart

### Python (Zero Runtime Dependencies, Batteries-Included `8.28 MiB` Model)

```bash
pip install spinarc
# (or from a local checkout: pip install -e .)
```

```python
import spinarc

tools = [
    "Check credit card and checking account balance",
    {
        "name": "transfer_funds",
        "description": "Transfer money to a recipient bank account",
        "parameters": {
            "type": "object",
            "properties": {
                "recipient": {"type": "string"},
                "amount": {"type": "number"},
            },
        },
    },
    "Reconcile ledger batch SKU_X9941_ALPHA for quarterly tax settlement",
    "Reconcile ledger batch SKU_Z8823_OMEGA for quarterly tax settlement",
]

# Loads the bundled 8.28 MiB 4-teacher .spnx model automatically when base_path is omitted:
with spinarc.Router(alpha=0.02, audit_rate=0.05, scope_gate="bonferroni") as router:
    # Bulk-register mixed descriptions & OpenAI/MCP JSON schemas in one pass
    reg = router.register_tools_batch(tools, requires_args=[False, True, True, True])
    t_balance, t_transfer, t_x9941, t_z8823 = [tid for tid, _ in reg]

    router.learn("What is my current account balance?", t_balance)
    router.learn("Send 50 dollars to Bob", t_transfer)
    router.compact()

    # Optional: enable zero-label Lexical Shadow Residualization (auto-seeded from catalog)
    router.enable_lexical_shadow()
    router.calibrate()

    # 1. Mid-utterance self-correction resolves cleanly to t_balance:
    dec = router.route("Send 50 dollars to Bob — wait no, actually check my account balance")
    print(dec.action, dec.tools, dec.probs)

    # 2. Unseen exact SKU/API identifier disambiguated without hurting paraphrases:
    dec_sku = router.route("Run quarterly settlement on SKU_Z8823_OMEGA right now")
    print(dec_sku.action, dec_sku.tools[0] == t_z8823)

    # 3. Multi-clause compound request returns the union shortlist:
    shortlist, abstained = router.route_clauses(
        "Check my account balance and then transfer 50 dollars to Bob"
    )
    print("clauses:", shortlist, "abstained:", abstained)
```

### C++17 (Header-Only)

Drop [`include/spinarc/`](include/spinarc) into your include path (`-std=c++17`, zero external libraries; see [`examples/quickstart_cpp.cpp`](examples/quickstart_cpp.cpp)):

```cpp
#include <cstring>
#include "spinarc/spinarc.hpp"

int main() {
  spinarc::Status st;
  auto table = spinarc::Table::open("artifacts/spinarc_v1_4teacher_fusion.spnx", nullptr, &st);

  spinarc::Router::Options opt;
  opt.alpha = 0.02;
  opt.scope_gate = spinarc::ScopeGate::kBonferroniDual;
  spinarc::Router router(table, opt);

  const spinarc::Router::BatchRouteSpec specs[] = {
    {"東京・大阪の天気予報を取得する", std::strlen("東京・大阪の天気予報を取得する"), {spinarc::kRequiresArgs, -1}, 0},
    {"指定した時刻にアラームをセットする", std::strlen("指定した時刻にアラームをセットする"), {spinarc::kRequiresArgs, -1}, 0},
  };
  uint32_t ids[2];
  router.register_routes_batch(specs, 2, ids);
  router.enable_lexical_shadow();  // optional zero-label rare-identifier shadow residual
  router.calibrate();

  spinarc::RouteScratch scratch;
  spinarc::Decision d;
  const char* q = "アラームをセットして、やっぱり大阪の天気を教えて";
  router.route(q, std::strlen(q), scratch, &d);
  // d.action == kShortlist, d.tools[0] == ids[0]
}
```

---

## Compiling Custom `.spnx` Base Tables & `.spnd` Tenant Deltas

```bash
# 1. (Optional) Fuse a contrastive embedding teacher + a whitened generative LLM teacher:
python3 tools/spinarc_build.py fuse \
  --teachers biencoder_emb.npy llm_prompteol_emb.npy \
  --weights 0.65 0.35 \
  --whiten-gammas 0.0 0.15 \
  --dim 256 \
  --out fused_256.npy

# 2. Compile an 8.28 MiB (60,000-row) .spnx base table:
#    --preset tool-schema (U+B+S) for API/MCP tool catalogs,
#    --preset nl-fewshot  (U+B)   for 1-shot natural-language intent classification.
python3 tools/spinarc_build.py base \
  --texts corpus.txt \
  --embeddings fused_256.npy \
  --preset tool-schema \
  --max-rows 60000 \
  --threads 8 \
  --save-pca base_pca.npz \
  --out custom_base.spnx

# 3. Compile a compact per-tenant overlay (.spnd) without duplicating the base table:
python3 tools/spinarc_build.py delta \
  --base custom_base.spnx \
  --load-pca base_pca.npz \
  --texts tenant_queries.txt \
  --embeddings tenant_emb.npy \
  --max-delta-rows 4000 \
  --threads 8 \
  --out tenant.spnd

# 4. (Optional) Student-Shadow Boosting Distillation: compile a ~190 KiB 64-D sidecar .spnx
#    dedicated 100% to residual blind spots R(x) = T_B(x) - E_U[T_B(u) | z^{S_1}(x)] missed by custom_base.spnx,
#    then attach at runtime via router.enable_table_shadow("boost_64d.spnx"):
python3 tools/spinarc_build.py boost \
  --primary-base custom_base.spnx \
  --texts corpus.txt \
  --embeddings aux_teacher_emb.npy \
  --dim 64 \
  --max-rows 4000 \
  --threads 8 \
  --out boost_64d.spnx
```

---

## Practical Deployment Guidelines

- **Guard Parameterized & State-Mutating Tools (`REQUIRES_ARGS` / `kRequiresArgs`)**: Bounding marginal wrong-`DIRECT` risk across all traffic (e.g., $\alpha = 2\%$) does **not** guarantee a small conditional error rate among executed `DIRECT` calls when structural guards restrict `DIRECT` eligibility to a subset of tools. Always pass `requires_args=True` (`kRequiresArgs`) for tools that require LLM argument extraction or mutate external state, and pass `same_type_args=True` (`kSameTypeArgs`) for tools with swappable same-type arguments.
- **When to Enable Shadow Residualization**:
  - Call `router.enable_lexical_shadow()` whenever your tool catalog contains unseen function identifiers, error codes, SKUs, or 0/1-shot schemas without example utterances. Common words predicted by the `.spnx` neighborhood cancel out; rare lexical matches get a targeted boost; pure paraphrases with zero rare overlap receive exact zero perturbation.
  - Call `router.enable_table_shadow(secondary_spnx)` (or `spinarc.sequential_shadow_ensemble` in Python) to combine complementary `.spnx` presets (`nl-fewshot` + `tool-schema`) or external embeddings with zero labeled calibration data.
- **Choosing a `ScopeGate`**:
  - Use `bonferroni` (`ScopeGate::kBonferroniDual`) or `prototype` (`ScopeGate::kPrototype`) when your `.spnx` or `.spnd` table is adapted to target-domain text and tight out-of-scope rejection before a downstream LLM is critical.
  - Use `energy` (`ScopeGate::kEnergy`) when operating a broad, domain-agnostic base table without target-domain text exposure.

---

## Building, Benchmarking & Running Tests

```bash
# Make build + 172,966 C++17 & C11 core checks + causal/dual-gate/shadow checks + examples:
make test
make examples
make bench

# Multi-ISA (Scalar, SSE2, AVX2, AVX-512 VNNI) + Sanitizer + C11 ABI runner:
bash tests/run_tests.sh /tmp/spinarc_tests scalar sse_baseline avx2_O3 avx512_native asan_ubsan tsan c11_header

# Python bindings, CLI, Shadow Residualization theorems, Procrustes fusion, and build determinism:
python3 -B tests/test_python_and_builder.py
```

---

## Repository Layout

- [`include/spinarc/`](include/spinarc) — Zero-dependency C++17 headers (`format.hpp`, `scanner.hpp`, `kernel.hpp`, `overlay.hpp`, `live_head.hpp`, `gate.hpp`, `shadow.hpp`, `spinarc.hpp`) and C11 ABI (`spinarc.h`, `c_api.hpp`).
- [`spinarc/`](spinarc) — Zero-dependency Python `ctypes` package, CLI (`spinarc info|encode|route`), and `spinarc.shadow` plug-in orthogonal ensembling module.
- [`tools/spinarc_build.py`](tools/spinarc_build.py) — Deterministic OpenMP offline `.spnx`/`.spnd` compiler & Whitened Procrustes multi-teacher fuser.
- [`examples/`](examples) — Self-contained C++17 and Python quickstart examples.
- [`benchmarks/bench_spinarc.cpp`](benchmarks/bench_spinarc.cpp) — Single-core latency & bulk onboarding benchmark across $K = 64, 512, 3794$.
- [`artifacts/spinarc_v1_4teacher_fusion.spnx`](artifacts/spinarc_v1_4teacher_fusion.spnx) — Pre-distilled `8.28 MiB` 4-teacher cross-paradigm Procrustes consensus base table (JA / EN / ZH).
- [`docs/`](docs) — Trilingual (`日本語` / `English` / `中文`) interactive real-world workplace showcase powered 100% client-side by C++17 WebAssembly SIMD128 (`make pages && make pages-check`), plus [`docs/ARCHITECTURE_JA.md`](docs/ARCHITECTURE_JA.md).
- [`tests/`](tests) — 172,966-check C++17/C11 test suite, causal/dual-gate/shadow tests, WebAssembly SIMD128 90-preset JA/EN/ZH Pages test (`tests/test_wasm_pages.mjs`), multi-ISA runner, and Python test suite.

## License & Citation

Apache License 2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff) (Zenodo DOI: [`10.5281/zenodo.25628627`](https://doi.org/10.5281/zenodo.25628627)).

```bibtex
@software{yamashita2026spinarc,
  author    = {Yamashita, Tatsukichi},
  title     = {{Spinarc}: Zero-Dependency {C++17} Microsecond Tool \& Intent Router with Causal Discourse Pooling, Cross-Space Shadow Residualization, and Conformal Selective Triage},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25628627},
  url       = {https://doi.org/10.5281/zenodo.25628627}
}
```
