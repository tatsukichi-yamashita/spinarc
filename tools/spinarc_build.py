#!/usr/bin/env python3
"""Spinarc v1.0 Production Offline Artifact Compiler (`tools/spinarc_build.py`).

Compiles teacher embeddings (including multi-teacher cross-paradigm Procrustes fusion targets) + UTF-8 corpora
into verified single-file Spinarc v1.0 (`SPINARC1`) artifacts matched to the Causal Exponential-Decay Encoder:
  1. `base`  -> `.spnx` read-only mmap base table (PCA-256 + Causal-Weighted CG Ridge + 2-sweep Discrete INT4xU7 Polish + exact quantized MEAN)
  2. `delta` -> `.spnd` transactional Cuckoo-remap tenant overlay delta against an existing `.spnx` base

Uses the reference C++17 headers (`include/spinarc/overlay.hpp`) directly via ctypes so feature hashing,
causal Q6 survival weights, quantization, Cuckoo placement, section layout, and 64-bit digests are 100% bit-identical
to the C++ runtime.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
f32 = np.float32

ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = ROOT / "include"

_BRIDGE_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif
#include "spinarc/overlay.hpp"

template <uint32_t kBasis>
static void run_scan_basis(spinarc::Scanner& sc, const char* s, size_t len,
                           std::vector<uint64_t>& doc_k, std::vector<uint16_t>& doc_d, std::vector<uint8_t>& doc_c) {
  sc.run_causal<kBasis>(
      s, len,
      [&](uint64_t k) {
        if (doc_k.size() == (1u << 20)) return;
        doc_k.push_back(k);
        doc_d.push_back(spinarc::kDecayNoneQ8);
        doc_c.push_back(0);
      },
      [&](uint16_t d_q8, bool is_content) {
        if (doc_k.empty()) return;
        if (d_q8 < spinarc::kDecayNoneQ8) {
          doc_d.back() = uint16_t((uint32_t(doc_d.back()) * uint32_t(d_q8) + 128u) >> 8);
        }
        if (is_content && doc_c.back() < 255u) ++doc_c.back();
      });
}

extern "C" {

uint32_t spn_bridge_scanner_id() { return spinarc::kScannerId; }

long spn_bridge_scan_causal(const char* blob, const int64_t* off, int64_t n, uint32_t basis_mask,
                            uint64_t* out_keys, uint8_t* out_mult_q6, int64_t* out_ptr) {
  spinarc::Scanner sc;
  int64_t total = 0;
  out_ptr[0] = 0;
  std::vector<uint64_t> doc_k;
  std::vector<uint16_t> doc_d;
  std::vector<uint8_t> doc_c, doc_m;
  for (int64_t i = 0; i < n; ++i) {
    doc_k.clear();
    doc_d.clear();
    doc_c.clear();
    const char* doc_s = blob + off[i];
    const size_t doc_l = static_cast<size_t>(off[i + 1] - off[i]);
    if (basis_mask == spinarc::kBasisNoSubwords) run_scan_basis<spinarc::kBasisNoSubwords>(sc, doc_s, doc_l, doc_k, doc_d, doc_c);
    else if (basis_mask == (spinarc::kBasisWords | spinarc::kBasisSubwords)) run_scan_basis<spinarc::kBasisWords | spinarc::kBasisSubwords>(sc, doc_s, doc_l, doc_k, doc_d, doc_c);
    else if (basis_mask == spinarc::kBasisWords) run_scan_basis<spinarc::kBasisWords>(sc, doc_s, doc_l, doc_k, doc_d, doc_c);
    else run_scan_basis<spinarc::kBasisAll>(sc, doc_s, doc_l, doc_k, doc_d, doc_c);
    const size_t m = doc_k.size();
    if (out_keys && out_mult_q6 && m > 0) {
      doc_m.resize(m);
      // Replicate exact Scratch::kBatch causal computation
      constexpr size_t B = spinarc::Scratch::kBatch;
      for (size_t b0 = 0; b0 < m; b0 += B) {
        const size_t bn = std::min(B, m - b0);
        const bool is_last = (b0 + bn == m);
        const uint32_t net_q16 = spinarc::compute_causal_mult_q6(
            doc_d.data() + b0, doc_c.data() + b0, bn, is_last ? 0u : 2u, doc_m.data() + b0);
        if (b0 > 0 && net_q16 < 65536u) {
          for (size_t p = 0; p < b0; ++p)
            doc_m[p] = uint8_t(std::max<uint32_t>(1u, (uint32_t(doc_m[p]) * net_q16 + 32768u) >> 16));
        }
      }
      std::memcpy(out_keys + total, doc_k.data(), m * sizeof(uint64_t));
      std::memcpy(out_mult_q6 + total, doc_m.data(), m * sizeof(uint8_t));
    }
    total += static_cast<int64_t>(m);
    out_ptr[i + 1] = total;
  }
  return static_cast<long>(total);
}

void spn_bridge_csr_mul(int64_t n, const int64_t* ptr, const int32_t* ix, const float* v,
                        const float* W, int32_t d, float* Y) {
  const size_t du = static_cast<size_t>(d);
  std::memset(Y, 0, sizeof(float) * static_cast<size_t>(n) * du);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = ptr[i]; k < ptr[i + 1]; ++k)
      spinarc::axpy_f32(v[k], W + static_cast<size_t>(ix[k]) * du, Y + static_cast<size_t>(i) * du, du);
}

static void csr_tmul(int64_t n, int64_t V, const int64_t* ptr, const int32_t* ix, const float* v,
                     const float* Y, int32_t d, float* W) {
  const size_t du = static_cast<size_t>(d);
  std::memset(W, 0, sizeof(float) * static_cast<size_t>(V) * du);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = ptr[i]; k < ptr[i + 1]; ++k)
      spinarc::axpy_f32(v[k], Y + static_cast<size_t>(i) * du, W + static_cast<size_t>(ix[k]) * du, du);
}

int spn_bridge_ridge(int64_t n, int64_t V, const int64_t* ptr, const int32_t* ix, const float* v,
                     const float* T, int32_t d, const float* lam, float tol, int32_t max_iter, float* B) {
  const size_t du = static_cast<size_t>(d), S = static_cast<size_t>(V) * du;
  std::vector<float> R(S), P(S), AP(S), Y(static_cast<size_t>(n) * du), D(lam, lam + V);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = ptr[i]; k < ptr[i + 1]; ++k) D[static_cast<size_t>(ix[k])] += v[k] * v[k];
  spn_bridge_csr_mul(n, ptr, ix, v, B, d, Y.data());
  for (size_t q = 0; q < static_cast<size_t>(n) * du; ++q) Y[q] = T[q] - Y[q];
  csr_tmul(n, V, ptr, ix, v, Y.data(), d, R.data());
  for (size_t q = 0; q < S; ++q) R[q] -= lam[q / du] * B[q];

  csr_tmul(n, V, ptr, ix, v, T, d, AP.data());
  std::vector<double> b2(du, 1e-30), rz(du, 0.0);
  for (int64_t f = 0; f < V; ++f)
    for (int32_t j = 0; j < d; ++j) {
      const size_t q = static_cast<size_t>(f) * du + static_cast<size_t>(j);
      b2[static_cast<size_t>(j)] += double(AP[q]) * AP[q];
      const float z = R[q] / D[static_cast<size_t>(f)];
      P[q] = z;
      rz[static_cast<size_t>(j)] += double(R[q]) * z;
    }

  std::vector<float> al(du), be(du);
  std::vector<double> pap(du), rn(du), rr(du);
  int32_t it = 1;
  for (; it <= max_iter; ++it) {
    spn_bridge_csr_mul(n, ptr, ix, v, P.data(), d, Y.data());
    csr_tmul(n, V, ptr, ix, v, Y.data(), d, AP.data());
    std::fill(pap.begin(), pap.end(), 1e-30);
    for (int64_t f = 0; f < V; ++f)
      for (int32_t j = 0; j < d; ++j) {
        const size_t q = static_cast<size_t>(f) * du + static_cast<size_t>(j);
        AP[q] += lam[f] * P[q];
        pap[static_cast<size_t>(j)] += double(P[q]) * AP[q];
      }
    for (int32_t j = 0; j < d; ++j) al[static_cast<size_t>(j)] = float(rz[static_cast<size_t>(j)] / pap[static_cast<size_t>(j)]);
    std::fill(rn.begin(), rn.end(), 0.0);
    std::fill(rr.begin(), rr.end(), 0.0);
    for (int64_t f = 0; f < V; ++f) {
      const float iD = 1.f / D[static_cast<size_t>(f)];
      for (int32_t j = 0; j < d; ++j) {
        const size_t q = static_cast<size_t>(f) * du + static_cast<size_t>(j);
        B[q] += al[static_cast<size_t>(j)] * P[q];
        R[q] -= al[static_cast<size_t>(j)] * AP[q];
        rn[static_cast<size_t>(j)] += double(R[q]) * R[q] * iD;
        rr[static_cast<size_t>(j)] += double(R[q]) * R[q];
      }
    }
    double rel = 0.0;
    for (int32_t j = 0; j < d; ++j) rel = std::max(rel, std::sqrt(rr[static_cast<size_t>(j)] / b2[static_cast<size_t>(j)]));
    if (rel < double(tol)) break;
    for (int32_t j = 0; j < d; ++j) {
      be[static_cast<size_t>(j)] = float(rn[static_cast<size_t>(j)] / std::max(rz[static_cast<size_t>(j)], 1e-30));
      rz[static_cast<size_t>(j)] = rn[static_cast<size_t>(j)];
    }
    for (int64_t f = 0; f < V; ++f) {
      const float iD = 1.f / D[static_cast<size_t>(f)];
      for (int32_t j = 0; j < d; ++j) {
        const size_t q = static_cast<size_t>(f) * du + static_cast<size_t>(j);
        P[q] = R[q] * iD + be[static_cast<size_t>(j)] * P[q];
      }
    }
  }
  return it;
}


int spn_bridge_ridge_omp(int64_t n, int64_t V,
                         const int64_t* csr_p, const int32_t* csr_ix, const float* csr_v,
                         const int64_t* csc_p, const int32_t* csc_r, const float* csc_v,
                         const float* T_full, int32_t d_full, const float* lam,
                         float tol, int32_t max_iter, int32_t n_threads, float* B_full) {
#if defined(_OPENMP)
  if (n_threads > 0) omp_set_num_threads(n_threads);
#else
  (void)n_threads;
#endif
  std::vector<float> D_diag(lam, lam + V);
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t f = 0; f < V; ++f) {
    double acc = D_diag[f];
    for (int64_t p = csc_p[f]; p < csc_p[f + 1]; ++p) {
      const double vv = csc_v[p];
      acc += vv * vv;
    }
    D_diag[f] = float(acc);
  }

  constexpr int32_t TILE = 32;
  constexpr int64_t NBLK = 64;
  const int64_t blk_sz = std::max<int64_t>(1, (V + NBLK - 1) / NBLK);
  int32_t max_it_used = 0;

  for (int32_t j0 = 0; j0 < d_full; j0 += TILE) {
    const int32_t bw = std::min(TILE, d_full - j0);
    const size_t du = static_cast<size_t>(bw);
    const size_t S = static_cast<size_t>(V) * du;

    std::vector<float> B(S), R(S), P(S), AP(S), Y(static_cast<size_t>(n) * du), T(static_cast<size_t>(n) * du);
    std::vector<double> blk_a(static_cast<size_t>(NBLK) * du), blk_b(static_cast<size_t>(NBLK) * du);

    for (int64_t i = 0; i < n; ++i)
      std::memcpy(&T[static_cast<size_t>(i) * du], &T_full[static_cast<size_t>(i) * d_full + j0], du * sizeof(float));
    for (int64_t f = 0; f < V; ++f)
      std::memcpy(&B[static_cast<size_t>(f) * du], &B_full[static_cast<size_t>(f) * d_full + j0], du * sizeof(float));

    auto mul_X = [&](const float* W_in, float* Y_out) {
#if defined(_OPENMP)
      #pragma omp parallel for schedule(static)
#endif
      for (int64_t i = 0; i < n; ++i) {
        float* yi = Y_out + static_cast<size_t>(i) * du;
        std::memset(yi, 0, du * sizeof(float));
        for (int64_t k = csr_p[i]; k < csr_p[i + 1]; ++k) {
          const float a = csr_v[k];
          const float* wf = W_in + static_cast<size_t>(csr_ix[k]) * du;
          for (size_t j = 0; j < du; ++j) yi[j] += a * wf[j];
        }
      }
    };

    auto mul_XT = [&](const float* Y_in, float* W_out) {
#if defined(_OPENMP)
      #pragma omp parallel for schedule(static)
#endif
      for (int64_t f = 0; f < V; ++f) {
        float* wf = W_out + static_cast<size_t>(f) * du;
        std::memset(wf, 0, du * sizeof(float));
        for (int64_t p = csc_p[f]; p < csc_p[f + 1]; ++p) {
          const float a = csc_v[p];
          const float* yi = Y_in + static_cast<size_t>(csc_r[p]) * du;
          for (size_t j = 0; j < du; ++j) wf[j] += a * yi[j];
        }
      }
    };

    mul_X(B.data(), Y.data());
    for (size_t q = 0; q < Y.size(); ++q) Y[q] = T[q] - Y[q];
    mul_XT(Y.data(), R.data());
    for (int64_t f = 0; f < V; ++f) {
      const float lf = lam[f];
      for (size_t j = 0; j < du; ++j) R[static_cast<size_t>(f) * du + j] -= lf * B[static_cast<size_t>(f) * du + j];
    }

    mul_XT(T.data(), AP.data());
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t b = 0; b < NBLK; ++b) {
      double* b2_b = &blk_a[static_cast<size_t>(b) * du];
      double* rz_b = &blk_b[static_cast<size_t>(b) * du];
      std::fill(b2_b, b2_b + du, 0.0);
      std::fill(rz_b, rz_b + du, 0.0);
      const int64_t f0 = b * blk_sz, f1 = std::min(V, f0 + blk_sz);
      for (int64_t f = f0; f < f1; ++f) {
        const float iD = 1.f / D_diag[f];
        for (size_t j = 0; j < du; ++j) {
          const size_t q = static_cast<size_t>(f) * du + j;
          b2_b[j] += double(AP[q]) * double(AP[q]);
          const float z = R[q] * iD;
          P[q] = z;
          rz_b[j] += double(R[q]) * double(z);
        }
      }
    }
    std::vector<double> b2(du, 1e-30), rz(du, 0.0);
    for (int64_t b = 0; b < NBLK; ++b) {
      for (size_t j = 0; j < du; ++j) {
        b2[j] += blk_a[static_cast<size_t>(b) * du + j];
        rz[j] += blk_b[static_cast<size_t>(b) * du + j];
      }
    }

    std::vector<float> al(du), be(du);
    int32_t it = 1;
    for (; it <= max_iter; ++it) {
      mul_X(P.data(), Y.data());
      mul_XT(Y.data(), AP.data());
#if defined(_OPENMP)
      #pragma omp parallel for schedule(static)
#endif
      for (int64_t b = 0; b < NBLK; ++b) {
        double* out_b = &blk_a[static_cast<size_t>(b) * du];
        std::fill(out_b, out_b + du, 0.0);
        const int64_t f0 = b * blk_sz, f1 = std::min(V, f0 + blk_sz);
        for (int64_t f = f0; f < f1; ++f) {
          const float lf = lam[f];
          for (size_t j = 0; j < du; ++j) {
            const size_t q = static_cast<size_t>(f) * du + j;
            AP[q] += lf * P[q];
            out_b[j] += double(P[q]) * double(AP[q]);
          }
        }
      }
      std::vector<double> pap(du, 1e-30);
      for (int64_t b = 0; b < NBLK; ++b)
        for (size_t j = 0; j < du; ++j) pap[j] += blk_a[static_cast<size_t>(b) * du + j];
      for (size_t j = 0; j < du; ++j) al[j] = float(rz[j] / pap[j]);

#if defined(_OPENMP)
      #pragma omp parallel for schedule(static)
#endif
      for (int64_t b = 0; b < NBLK; ++b) {
        double* rn_b = &blk_a[static_cast<size_t>(b) * du];
        double* rr_b = &blk_b[static_cast<size_t>(b) * du];
        std::fill(rn_b, rn_b + du, 0.0);
        std::fill(rr_b, rr_b + du, 0.0);
        const int64_t f0 = b * blk_sz, f1 = std::min(V, f0 + blk_sz);
        for (int64_t f = f0; f < f1; ++f) {
          const float iD = 1.f / D_diag[f];
          for (size_t j = 0; j < du; ++j) {
            const size_t q = static_cast<size_t>(f) * du + j;
            B[q] += al[j] * P[q];
            R[q] -= al[j] * AP[q];
            const double rq = R[q];
            rn_b[j] += rq * rq * iD;
            rr_b[j] += rq * rq;
          }
        }
      }
      std::vector<double> rn(du, 0.0), rr(du, 0.0);
      for (int64_t b = 0; b < NBLK; ++b)
        for (size_t j = 0; j < du; ++j) {
          rn[j] += blk_a[static_cast<size_t>(b) * du + j];
          rr[j] += blk_b[static_cast<size_t>(b) * du + j];
        }
      double rel = 0.0;
      for (size_t j = 0; j < du; ++j) rel = std::max(rel, std::sqrt(rr[j] / b2[j]));
      if (rel < double(tol)) break;
      for (size_t j = 0; j < du; ++j) {
        be[j] = float(rn[j] / std::max(rz[j], 1e-30));
        rz[j] = rn[j];
      }
#if defined(_OPENMP)
      #pragma omp parallel for schedule(static)
#endif
      for (int64_t f = 0; f < V; ++f) {
        const float iD = 1.f / D_diag[f];
        for (size_t j = 0; j < du; ++j) {
          const size_t q = static_cast<size_t>(f) * du + j;
          P[q] = R[q] * iD + be[j] * P[q];
        }
      }
    }
    if (it > max_it_used) max_it_used = it;
    for (int64_t f = 0; f < V; ++f)
      std::memcpy(&B_full[static_cast<size_t>(f) * d_full + j0], &B[static_cast<size_t>(f) * du], du * sizeof(float));
  }
  return max_it_used;
}

static void quant_row_int4_grid(const float* x, int32_t d, float u, float* out) {
  float mx = 0.f;
  for (int32_t j = 0; j < d; ++j) mx = std::max(mx, std::fabs(x[j]));
  double best_e = 1e30;
  int best_w = 1;
  for (int k = 0; k < 6; ++k) {
    const float s = (mx / 7.f) * (1.f - 0.05f * float(k));
    const int w = std::min(127, std::max(1, int(std::lround(s / u))));
    const float a = u * float(w), ia = 1.f / a;
    double e = 0.0;
    for (int32_t j = 0; j < d; ++j) {
      const float q = std::min(7.f, std::max(-8.f, float(std::lround(x[j] * ia))));
      const float t = x[j] - q * a;
      e += double(t) * t;
    }
    if (e < best_e) { best_e = e; best_w = w; }
  }
  const float a = u * float(best_w), ia = 1.f / a;
  for (int32_t j = 0; j < d; ++j)
    out[j] = std::min(7.f, std::max(-8.f, float(std::lround(x[j] * ia)))) * a;
}

void spn_bridge_polish_int4(int64_t n, int64_t V, const int64_t* ptr, const int32_t* ix, const float* v_raw,
                            const float* T, int32_t d, const float* lamf, float unit, int32_t sweeps,
                            int32_t n_threads, const float* anchor, float* Rq) {
#if defined(_OPENMP)
  if (n_threads > 0) omp_set_num_threads(n_threads);
#else
  (void)n_threads;
#endif
  const size_t du = static_cast<size_t>(d);
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t f = 0; f < V; ++f)
    quant_row_int4_grid(Rq + static_cast<size_t>(f) * du, d, unit, Rq + static_cast<size_t>(f) * du);
  if (sweeps <= 0) return;

  std::vector<int64_t> cp(static_cast<size_t>(V) + 1, 0);
  for (int64_t k = 0; k < ptr[n]; ++k) ++cp[static_cast<size_t>(ix[k]) + 1];
  for (int64_t f = 0; f < V; ++f) cp[static_cast<size_t>(f) + 1] += cp[static_cast<size_t>(f)];
  std::vector<int32_t> ri(static_cast<size_t>(ptr[n]));
  std::vector<float> rv(static_cast<size_t>(ptr[n]));
  auto cur = cp;
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = ptr[i]; k < ptr[i + 1]; ++k) {
      const int64_t p = cur[static_cast<size_t>(ix[k])]++;
      ri[static_cast<size_t>(p)] = int32_t(i);
      rv[static_cast<size_t>(p)] = v_raw[k];
    }

  std::vector<float> E(static_cast<size_t>(n) * du), g(du), nr(du);
  spn_bridge_csr_mul(n, ptr, ix, v_raw, Rq, d, E.data());
  for (size_t q = 0; q < E.size(); ++q) E[q] = T[q] - E[q];

  std::vector<int64_t> ord(static_cast<size_t>(V));
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
    return cp[static_cast<size_t>(a) + 1] - cp[static_cast<size_t>(a)] >
           cp[static_cast<size_t>(b) + 1] - cp[static_cast<size_t>(b)];
  });

  for (int32_t s = 0; s < sweeps; ++s) {
    for (int64_t f : ord) {
      if (cp[static_cast<size_t>(f)] == cp[static_cast<size_t>(f) + 1]) continue;
      float* r = Rq + static_cast<size_t>(f) * du;
      std::fill(g.begin(), g.end(), 0.f);
      float ss = 0.f;
      for (int64_t p = cp[static_cast<size_t>(f)]; p < cp[static_cast<size_t>(f) + 1]; ++p) {
        spinarc::axpy_f32(rv[static_cast<size_t>(p)], &E[static_cast<size_t>(ri[static_cast<size_t>(p)]) * du], g.data(), du);
        ss += rv[static_cast<size_t>(p)] * rv[static_cast<size_t>(p)];
      }
      const float iv = 1.f / (ss + lamf[f]);
      const float* a = anchor ? anchor + static_cast<size_t>(f) * du : nullptr;
      for (size_t j = 0; j < du; ++j) g[j] = (g[j] + ss * r[j] + (a ? lamf[f] * a[j] : 0.f)) * iv;
      quant_row_int4_grid(g.data(), d, unit, nr.data());
      for (size_t j = 0; j < du; ++j) g[j] = r[j] - nr[j];
      for (int64_t p = cp[static_cast<size_t>(f)]; p < cp[static_cast<size_t>(f) + 1]; ++p)
        spinarc::axpy_f32(rv[static_cast<size_t>(p)], g.data(), &E[static_cast<size_t>(ri[static_cast<size_t>(p)]) * du], du);
      std::memcpy(r, nr.data(), du * sizeof(float));
    }
  }
}

int spn_bridge_write_base(const char* out_path, uint32_t dim, float max_load, float unit_quantile, float fixed_unit,
                          int with_keys, size_t n_rows, const uint64_t* keys, const float* rows,
                          const char* corpus_blob, const int64_t* corpus_off, int64_t n_corpus, int32_t n_threads) {
#if defined(_OPENMP)
  if (n_threads > 0) omp_set_num_threads(n_threads);
#else
  (void)n_threads;
#endif
  spinarc::BaseSpec spec;
  spec.dim = dim;
  spec.max_load = max_load;
  spec.unit_quantile = unit_quantile;
  spec.fixed_unit = fixed_unit;
  spec.with_keys = (with_keys != 0);

  const std::vector<uint64_t> kv(keys, keys + n_rows);
  const std::vector<float> rv(rows, rows + n_rows * dim);
  std::vector<float> zero_mean(dim, 0.f);
  std::vector<uint8_t> pass1;
  spinarc::Status st = spinarc::build_base(spec, kv, rv, zero_mean, &pass1);
  if (st != spinarc::Status::kOk) return int(st);

  // Measure exact post-quantization causal-decay output mean on the training corpus using spinarc::encode!
  spinarc::Blob mem1 = spinarc::Blob::copy_of(pass1.data(), pass1.size());
  spinarc::BaseTable bt1;
  st = spinarc::parse_base(mem1.data(), mem1.size(), &bt1);
  if (st != spinarc::Status::kOk) return int(st);
  const spinarc::TableView tv1 = spinarc::make_view(bt1);
  constexpr int64_t NBLK = 64;
  const int64_t blk_sz = std::max<int64_t>(1, (n_corpus + NBLK - 1) / NBLK);
  std::vector<double> blk_mean(static_cast<size_t>(NBLK) * dim, 0.0);
  std::vector<int64_t> blk_valid(static_cast<size_t>(NBLK), 0);
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t b = 0; b < NBLK; ++b) {
    const int64_t i0 = b * blk_sz, i1 = std::min(n_corpus, i0 + blk_sz);
    if (i0 >= i1) continue;
    std::unique_ptr<spinarc::Scratch> sc(new spinarc::Scratch);
    spinarc::Encoding enc;
    double* bm = &blk_mean[static_cast<size_t>(b) * dim];
    int64_t vd = 0;
    for (int64_t i = i0; i < i1; ++i) {
      spinarc::encode(tv1, corpus_blob + corpus_off[i], static_cast<size_t>(corpus_off[i + 1] - corpus_off[i]), *sc, &enc);
      if (enc.hits == 0) continue;
      ++vd;
      for (uint32_t j = 0; j < dim; ++j) bm[j] += double(enc.z[j]) * double(enc.radius);
    }
    blk_valid[static_cast<size_t>(b)] = vd;
  }
  std::vector<double> mean_acc(dim, 0.0);
  int64_t valid_docs = 0;
  for (int64_t b = 0; b < NBLK; ++b) {
    valid_docs += blk_valid[static_cast<size_t>(b)];
    const double* bm = &blk_mean[static_cast<size_t>(b) * dim];
    for (uint32_t j = 0; j < dim; ++j) mean_acc[j] += bm[j];
  }
  std::vector<float> qmean(dim, 0.f);
  if (valid_docs > 0)
    for (uint32_t j = 0; j < dim; ++j) qmean[j] = float(mean_acc[j] / double(valid_docs));

  std::vector<uint8_t> final_img;
  st = spinarc::build_base(spec, kv, rv, qmean, &final_img);
  if (st != spinarc::Status::kOk) return int(st);

  spinarc::Blob mem2 = spinarc::Blob::copy_of(final_img.data(), final_img.size());
  spinarc::BaseTable bt2;
  st = spinarc::parse_base(mem2.data(), mem2.size(), &bt2);
  if (st != spinarc::Status::kOk) return int(st);
  if (!spinarc::verify_digest(bt2.header)) return int(spinarc::Status::kCorrupt);

  std::FILE* f = std::fopen(out_path, "wb");
  if (!f) return int(spinarc::Status::kNotFound);
  const bool ok = std::fwrite(final_img.data(), 1, final_img.size(), f) == final_img.size();
  return (std::fclose(f) == 0 && ok) ? int(spinarc::Status::kOk) : int(spinarc::Status::kTruncated);
}

int spn_bridge_base_rows(const char* base_path, size_t n, const uint64_t* keys, float* rows, uint8_t* found, float* unit) {
  spinarc::Blob b = spinarc::Blob::open(base_path);
  if (!b) return int(spinarc::Status::kNotFound);
  spinarc::BaseTable bt;
  const spinarc::Status st = spinarc::parse_base(b.data(), b.size(), &bt);
  if (st != spinarc::Status::kOk) return int(st);
  const spinarc::TableView tv = spinarc::make_view(bt);
  spinarc::Hit hit;
  std::vector<int32_t> acc(tv.dim);
  *unit = tv.unit;
  for (size_t i = 0; i < n; ++i) {
    found[i] = spinarc::lookup(tv, keys + i, 1, &hit) == 1;
    std::fill(acc.begin(), acc.end(), 0);
    const int64_t w = found[i] ? spinarc::accumulate(&hit, 1, tv.row_bytes, acc.data()) : 0;
    for (uint32_t j = 0; j < tv.dim; ++j) rows[i * tv.dim + j] = found[i] ? tv.unit * float(acc[j] - int32_t(8 * w)) : 0.f;
  }
  return int(spinarc::Status::kOk);
}

int spn_bridge_read_base_keys(const char* base_path, uint32_t* out_dim, uint32_t* out_rows, uint64_t* out_keys) {
  spinarc::Blob b = spinarc::Blob::open(base_path);
  if (!b) return int(spinarc::Status::kNotFound);
  spinarc::BaseTable bt;
  const spinarc::Status st = spinarc::parse_base(b.data(), b.size(), &bt);
  if (st != spinarc::Status::kOk) return int(st);
  if (!spinarc::verify_digest(bt.header)) return int(spinarc::Status::kCorrupt);
  if (!bt.keys) return int(spinarc::Status::kUnsupported);
  *out_dim = bt.header->dim;
  *out_rows = bt.header->n_rows;
  if (out_keys) std::memcpy(out_keys, bt.keys, bt.header->n_rows * sizeof(uint64_t));
  return int(spinarc::Status::kOk);
}

int spn_bridge_base_kept_contrib(const char* base_path, const char* blob, const int64_t* off, int64_t n,
                                 size_t n_delta, const uint64_t* delta_keys_sorted, const float* m_eff_tot,
                                 float* out_kept_minus_mean) {
  spinarc::Blob b = spinarc::Blob::open(base_path);
  if (!b) return int(spinarc::Status::kNotFound);
  spinarc::BaseTable bt;
  const spinarc::Status st = spinarc::parse_base(b.data(), b.size(), &bt);
  if (st != spinarc::Status::kOk) return int(st);
  const spinarc::TableView tv = spinarc::make_view(bt);
  const uint32_t dim = tv.dim;
  std::unique_ptr<spinarc::Scratch> sc(new spinarc::Scratch);
  std::vector<uint64_t> all_k, kept_k;
  std::vector<uint16_t> all_d;
  std::vector<uint8_t> all_c, all_m, kept_m;
  for (int64_t i = 0; i < n; ++i) {
    all_k.clear(); all_d.clear(); all_c.clear();
    sc->scanner.run_causal(
        blob + off[i], static_cast<size_t>(off[i + 1] - off[i]),
        [&](uint64_t k) {
          if (all_k.size() >= (1u << 20)) return;
          all_k.push_back(k); all_d.push_back(spinarc::kDecayNoneQ8); all_c.push_back(0);
        },
        [&](uint16_t d_q8, bool is_content) {
          if (all_k.empty()) return;
          if (d_q8 < spinarc::kDecayNoneQ8)
            all_d.back() = uint16_t((uint32_t(all_d.back()) * uint32_t(d_q8) + 128u) >> 8);
          if (is_content && all_c.back() < 255u) ++all_c.back();
        });
    all_m.resize(all_k.size());
    if (!all_k.empty()) {
      spinarc::compute_causal_mult_q6(all_d.data(), all_c.data(), all_k.size(), 0u, all_m.data());
    }
    kept_k.clear(); kept_m.clear();
    for (size_t q = 0; q < all_k.size(); ++q) {
      if (!std::binary_search(delta_keys_sorted, delta_keys_sorted + n_delta, all_k[q])) {
        kept_k.push_back(all_k[q]);
        kept_m.push_back(all_m[q]);
      }
    }
    std::memset(sc->acc, 0, dim * sizeof(int32_t));
    size_t matched = 0;
    uint64_t mq12 = 0;
    for (size_t at = 0; at < kept_k.size(); at += spinarc::Scratch::kBatch) {
      const size_t batch = std::min(spinarc::Scratch::kBatch, kept_k.size() - at);
      std::memset(sc->batch_acc, 0, dim * sizeof(int32_t));
      const size_t nh = spinarc::lookup_causal(tv, kept_k.data() + at, kept_m.data() + at, batch, sc->hits, &matched, &mq12);
      const int64_t bw = spinarc::accumulate(sc->hits, nh, tv.row_bytes, sc->batch_acc);
      const int32_t bias = int32_t(8 * bw);
      for (uint32_t j = 0; j < dim; ++j) sc->acc[j] += sc->batch_acc[j] - bias;
    }
    const float scale = m_eff_tot[i] > 1e-9f ? tv.unit / std::sqrt(m_eff_tot[i]) : 0.f;
    float* dst = out_kept_minus_mean + static_cast<size_t>(i) * dim;
    for (uint32_t j = 0; j < dim; ++j) dst[j] = scale * float(sc->acc[j]) - tv.mean[j];
  }
  return int(spinarc::Status::kOk);
}

int spn_bridge_write_delta(const char* base_path, const char* out_path, size_t n_rows, const uint64_t* keys,
                           const float* rows, const float* mean_or_null, uint32_t* out_stats) {
  spinarc::Blob b = spinarc::Blob::open(base_path);
  if (!b) return int(spinarc::Status::kNotFound);
  spinarc::BaseTable bt;
  spinarc::Status st = spinarc::parse_base(b.data(), b.size(), &bt);
  if (st != spinarc::Status::kOk) return int(st);
  const std::vector<uint64_t> kv(keys, keys + n_rows);
  const std::vector<float> rv(rows, rows + n_rows * bt.header->dim);
  std::vector<uint8_t> dimg;
  spinarc::DeltaReport rep;
  st = spinarc::compile_delta(bt, kv, rv, mean_or_null, &dimg, &rep);
  if (st != spinarc::Status::kOk) return int(st);

  spinarc::Blob dm = spinarc::Blob::copy_of(dimg.data(), dimg.size());
  spinarc::DeltaTable dt;
  st = spinarc::parse_delta(dm.data(), dm.size(), bt, &dt);
  if (st != spinarc::Status::kOk) return int(st);
  if (!spinarc::verify_digest(dt.header)) return int(spinarc::Status::kCorrupt);

  if (out_stats) {
    out_stats[0] = rep.replaced;
    out_stats[1] = rep.inserted;
    out_stats[2] = rep.aliased;
    out_stats[3] = rep.dirty_buckets;
    out_stats[4] = uint32_t(rep.kicks);
  }
  std::FILE* f = std::fopen(out_path, "wb");
  if (!f) return int(spinarc::Status::kNotFound);
  const bool ok = std::fwrite(dimg.data(), 1, dimg.size(), f) == dimg.size();
  return (std::fclose(f) == 0 && ok) ? int(spinarc::Status::kOk) : int(spinarc::Status::kTruncated);
}

int spn_bridge_encode_base(const char* base_path, const char* blob, const int64_t* off, int64_t n,
                           int32_t n_threads, uint32_t* out_dim, float* out_z, uint32_t* out_hits) {
#if defined(_OPENMP)
  if (n_threads > 0) omp_set_num_threads(n_threads);
#else
  (void)n_threads;
#endif
  spinarc::Blob b = spinarc::Blob::open(base_path);
  if (!b) return int(spinarc::Status::kNotFound);
  spinarc::BaseTable bt;
  const spinarc::Status st = spinarc::parse_base(b.data(), b.size(), &bt);
  if (st != spinarc::Status::kOk) return int(st);
  if (!spinarc::verify_digest(bt.header)) return int(spinarc::Status::kCorrupt);
  const spinarc::TableView tv = spinarc::make_view(bt);
  if (out_dim) *out_dim = tv.dim;
  if (!out_z || n <= 0) return int(spinarc::Status::kOk);
#if defined(_OPENMP)
  #pragma omp parallel
#endif
  {
    std::unique_ptr<spinarc::Scratch> sc(new spinarc::Scratch);
    spinarc::Encoding enc;
#if defined(_OPENMP)
    #pragma omp for schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
      spinarc::encode(tv, blob + off[i], static_cast<size_t>(off[i + 1] - off[i]), *sc, &enc);
      std::memcpy(out_z + static_cast<size_t>(i) * tv.dim, enc.z, tv.dim * sizeof(float));
      if (out_hits) out_hits[i] = enc.hits;
    }
  }
  return int(spinarc::Status::kOk);
}

}  // extern "C"
'''


def _load_bridge():
    hdr_hash = hashlib.sha256()
    hdr_hash.update(_BRIDGE_CPP.encode())
    for hp in sorted((INCLUDE_DIR / "spinarc").glob("*.h*")):
        hdr_hash.update(hp.read_bytes())
    digest = hdr_hash.hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "spinarc_v1_build_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libspn1_bridge_{digest}.so"
    if not so_path.exists():
        cpp_path = cache_dir / f"spn1_bridge_{digest}.cpp"
        tmp_so = cache_dir / f"libspn1_bridge_{digest}.{os.getpid()}.so"
        cpp_path.write_text(_BRIDGE_CPP)
        cxx = os.environ.get("CXX", "g++")
        base_cmd = [cxx, "-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC",
                    f"-I{INCLUDE_DIR}", str(cpp_path), "-o", str(tmp_so)]
        try:
            subprocess.check_call([*base_cmd[:4], "-fopenmp", *base_cmd[4:]], stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            subprocess.check_call(base_cmd)
        tmp_so.replace(so_path)
    lib = C.CDLL(str(so_path))
    lib.spn_bridge_scanner_id.restype = C.c_uint32
    lib.spn_bridge_scan_causal.restype = C.c_long
    return lib


def _vp(arr):
    return None if arr is None else arr.ctypes.data_as(C.c_void_p)


def _pack_texts(texts):
    bs = [t.encode("utf-8") for t in texts]
    off = np.r_[0, np.cumsum([len(b) for b in bs])].astype(np.int64)
    return b"".join(bs), off


def load_corpus_inputs(args):
    if args.panel:
        Texts, Embs = [], []
        for p in args.panel:
            raw = Path(p).read_bytes()
            n, d, K = struct.unpack_from("<Iii", raw, 0)
            o = 12
            for _ in range(K):
                l, = struct.unpack_from("<i", raw, o)
                o += 4 + l
            E = np.zeros((n, d), f32)
            for i in range(n):
                _, tl = struct.unpack_from("<ii", raw, o)
                o += 8
                Texts.append(raw[o:o + tl].decode("utf-8"))
                o += tl
                E[i] = np.frombuffer(raw, f32, d, o)
                o += 4 * d
            Embs.append(E)
        return Texts, np.vstack(Embs)

    if not args.texts or not args.embeddings:
        raise SystemExit("Provide either --panel <panel.bin>... OR both --texts <txt/jsonl> and --embeddings <emb.npy>")
    tpath = Path(args.texts)
    if tpath.suffix == ".jsonl":
        texts = [json.loads(line)[args.text_key] for line in tpath.read_text("utf-8").splitlines() if line.strip()]
    else:
        texts = tpath.read_text("utf-8").splitlines()
    emb = np.load(args.embeddings).astype(f32)
    if len(texts) != emb.shape[0]:
        raise SystemExit(f"Text count ({len(texts)}) != embedding row count ({emb.shape[0]})")
    return texts, emb


def l2_rows(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(f32)


def make_pca_targets(E, dim, pca_out=None, pca_in=None):
    if E.shape[1] == dim and not pca_in:
        # Already pre-fused 256-D targets (e.g., 4-Teacher Orthogonal Procrustes Consensus)!
        mu = np.zeros((1, dim), f32)
        U = np.eye(dim, dtype=f32)
        if pca_out:
            np.savez(pca_out, mean=mu, components=U)
        return np.ascontiguousarray(l2_rows(E), f32)
    if pca_in:
        npz = np.load(pca_in)
        mu, U = npz["mean"].astype(f32), npz["components"].astype(f32)
    else:
        mu = E.mean(0, keepdims=True).astype(f32)
        Ec = E - mu
        if Ec.shape[1] < dim:
            raise SystemExit(f"Teacher embedding dim ({Ec.shape[1]}) < target dim ({dim})")
        eigvals, eigvecs = np.linalg.eigh(np.cov(Ec.T))
        U = eigvecs[:, ::-1][:, :dim]
        max_idx = np.argmax(np.abs(U), axis=0)
        signs = np.where(U[max_idx, np.arange(U.shape[1])] < 0, -1.0, 1.0)
        U = (U * signs).astype(f32)
        if pca_out:
            np.savez(pca_out, mean=mu, components=U)
    return np.ascontiguousarray(l2_rows((E - mu) @ U), f32)


BASIS_MASKS = {"u+b+s": 7, "u+b": 3, "u+s": 5, "u": 1}
PRESET_TO_BASIS = {"tool-schema": "u+b+s", "nl-fewshot": "u+b"}

def resolve_basis_mask(args) -> tuple[str, int]:
    bname = getattr(args, "basis", None) or PRESET_TO_BASIS[getattr(args, "preset", "tool-schema")]
    return bname, BASIS_MASKS[bname]

def scan_and_build_vocab(lib, texts, min_df, max_rows=0, basis_mask=7):
    blob, off = _pack_texts(texts)
    n = len(texts)
    ptr = np.zeros(n + 1, np.int64)
    total = lib.spn_bridge_scan_causal(blob, _vp(off), C.c_int64(n), C.c_uint32(basis_mask), None, None, _vp(ptr))
    H = np.zeros(total, np.uint64)
    MQ = np.zeros(total, np.uint8)
    lib.spn_bridge_scan_causal(blob, _vp(off), C.c_int64(n), C.c_uint32(basis_mask), _vp(H), _vp(MQ), _vp(ptr))

    doc_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))
    order = np.lexsort((doc_ids, H))
    hs, ds = H[order], doc_ids[order]
    uniq_doc_feat = np.r_[True, (hs[1:] != hs[:-1]) | (ds[1:] != ds[:-1])]
    keys, df = np.unique(hs[uniq_doc_feat], return_counts=True)

    keep = df >= min_df
    keys, df = keys[keep], df[keep]
    if max_rows and len(keys) > max_rows:
        top = np.argsort(-df, kind="stable")[:max_rows]
        top.sort()
        keys, df = keys[top], df[top]
    idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(f32)
    return blob, off, H, MQ, ptr, keys, df, idf


def _csr_to_csc(n: int, V: int, csr_p: np.ndarray, csr_ix: np.ndarray, csr_v: np.ndarray):
    nnz = int(csr_p[n])
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr_p))
    order = np.argsort(csr_ix[:nnz], kind="mergesort")
    cols_s = csr_ix[:nnz][order]
    csc_r = np.ascontiguousarray(rows[order], np.int32)
    csc_v = np.ascontiguousarray(csr_v[:nnz][order], f32)
    csc_p = np.r_[0, np.cumsum(np.bincount(cols_s, minlength=V))].astype(np.int64)
    return csc_p, csc_r, csc_v

def fit_ridge(lib, n, csr, T, lambda_ratio, tol, max_iter, B, min_s2=0.0, extra=0.0, threads=0):
    p, ix, v_idf, _ = csr
    V = len(B)
    lam = np.full(V, lambda_ratio * max(float((v_idf ** 2).sum() / max(n, 1)), min_s2), f32) + np.float32(extra)
    lam = np.ascontiguousarray(lam, f32)
    csc_p, csc_r, csc_v = _csr_to_csc(n, V, p, ix, v_idf)
    iters = lib.spn_bridge_ridge_omp(
        C.c_int64(n), C.c_int64(V), _vp(p), _vp(ix), _vp(v_idf), _vp(csc_p), _vp(csc_r), _vp(csc_v),
        _vp(T), C.c_int32(T.shape[1]), _vp(lam), C.c_float(tol), C.c_int32(max_iter), C.c_int32(threads), _vp(B)
    )
    return lam, iters


def removal_cost(csr, B, lam):
    _, ix, v_idf, _ = csr
    return (np.bincount(ix, weights=v_idf.astype(np.float64) ** 2, minlength=len(B)) + lam) * (B.astype(np.float64) ** 2).sum(1)


def build_csr(H, MQ, ptr, keys, idf):
    """Builds the causal-weighted CSR design matrix matching `spinarc::encode` Q6 survival & effective L2 mass."""
    n = len(ptr) - 1
    V = len(keys)
    r = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    j = np.searchsorted(keys, H)
    j[j == V] = 0
    ok = keys[j] == H
    r, j, mq = r[ok], j[ok], MQ[ok].astype(np.float64) * (1.0 / 64.0)
    m_eff = np.bincount(r, weights=mq * mq, minlength=n)

    code = r * V + j
    order = np.argsort(code, kind="mergesort")
    cs = code[order]
    ms = mq[order]
    uniq_mask = np.r_[True, cs[1:] != cs[:-1]]
    u = cs[uniq_mask]
    grp_starts = np.flatnonzero(uniq_mask)
    w_sum = np.add.reduceat(ms, grp_starts)

    r_u = u // V
    j_u = (u % V).astype(np.int32)
    v_raw = (w_sum / np.sqrt(np.maximum(m_eff[r_u], 1e-9))).astype(f32)
    v_idf = (v_raw * idf[j_u]).astype(f32)
    p_out = np.r_[0, np.cumsum(np.bincount(r_u, minlength=n))].astype(np.int64)
    return p_out, j_u, v_idf, v_raw


def cmd_base(args):
    t0 = time.time()
    lib = _load_bridge()
    texts, E = load_corpus_inputs(args)
    n = len(texts)
    print(f"[spinarc_build v1.0] Loaded {n} texts, teacher shape={E.shape}, scanner_id=0x{lib.spn_bridge_scanner_id():04x}")

    bname, bmask = resolve_basis_mask(args)
    print(f"[spinarc_build v1.0] Basis={bname} (mask=0x{bmask:x}), threads={args.threads or 'auto'}")
    T = make_pca_targets(E, args.dim, pca_out=args.save_pca, pca_in=args.load_pca)
    blob, off, H, MQ, ptr, keys, _, idf = scan_and_build_vocab(lib, texts, args.min_df, args.max_rows if args.select == "df" else 0, basis_mask=bmask)
    candidates = len(keys)
    if candidates == 0:
        raise SystemExit("No feature met --min-df")
    csr = build_csr(H, MQ, ptr, keys, idf)
    B = np.zeros((candidates, args.dim), f32)
    if candidates > args.max_rows:
        lam, it = fit_ridge(lib, n, csr, T, args.lambda_ratio, 5 * args.cg_tol, args.max_iter, B, threads=args.threads)
        cost = removal_cost(csr, B, lam)
        keep = np.sort(np.argsort(-cost, kind="stable")[:args.max_rows])
        print(f"[spinarc_build v1.0] Kept {len(keep)} of {candidates} features by removal cost "
              f"({100 * cost[keep].sum() / cost.sum():.1f}% of total cost, {it} CG iterations)")
        keys, idf, B = keys[keep], idf[keep], np.ascontiguousarray(B[keep])
        csr = build_csr(H, MQ, ptr, keys, idf)
    V = len(keys)
    if V > 131072:
        raise SystemExit(f"Too many rows ({V} > 131072): lower --max-rows")
    lam, iters = fit_ridge(lib, n, csr, T, args.lambda_ratio, args.cg_tol, args.max_iter, B, threads=args.threads)
    p_out, j_ix, _, v_raw = csr
    if args.save_pca:
        support = np.bincount(j_ix, weights=v_raw.astype(np.float64) ** 2, minlength=V) + lam / idf.astype(np.float64) ** 2
        with np.load(args.save_pca) as z:
            np.savez(args.save_pca, mean=z["mean"], components=z["components"], keys=keys, support=support.astype(f32))
    R = np.ascontiguousarray(B * idf[:, None], f32)
    unit = float(np.quantile(np.abs(R).max(1), args.unit_quantile) / (7.0 * 127.0))
    if args.polish_sweeps > 0:
        lamf = np.ascontiguousarray(lam / (idf ** 2), f32)
        lib.spn_bridge_polish_int4(C.c_int64(n), C.c_int64(V), _vp(p_out), _vp(j_ix), _vp(v_raw),
                                   _vp(T), C.c_int32(args.dim), _vp(lamf), C.c_float(unit),
                                   C.c_int32(args.polish_sweeps), C.c_int32(args.threads), None, _vp(R))

    out_path = str(Path(args.out).resolve())
    st = lib.spn_bridge_write_base(
        out_path.encode("utf-8"), C.c_uint32(args.dim), C.c_float(args.max_load), C.c_float(args.unit_quantile),
        C.c_float(unit if args.polish_sweeps > 0 else 0.0), C.c_int(0 if args.strip_keys else 1),
        C.c_size_t(V), _vp(keys), _vp(R), blob, _vp(off), C.c_int64(n), C.c_int32(args.threads),
    )
    if st != 0:
        raise SystemExit(f"spinarc::build_base failed with status code {st}")
    mb = Path(out_path).stat().st_size / (1024.0 * 1024.0)
    print(f"[spinarc_build v1.0] Wrote verified base '{out_path}' ({mb:.2f} MB, rows={V}, ridge_iters={iters}, "
          f"polish={args.polish_sweeps}, elapsed={time.time() - t0:.1f}s)")


def cmd_delta(args):
    t0 = time.time()
    lib = _load_bridge()
    base_path = str(Path(args.base).resolve())
    dim_c, rows_c = C.c_uint32(), C.c_uint32()
    st = lib.spn_bridge_read_base_keys(base_path.encode("utf-8"), C.byref(dim_c), C.byref(rows_c), None)
    if st != 0:
        raise SystemExit(f"Cannot read base '{base_path}' (status={st}; stripped bases cannot compile deltas)")
    dim, base_rows = int(dim_c.value), int(rows_c.value)
    base_keys = np.zeros(base_rows, np.uint64)
    lib.spn_bridge_read_base_keys(base_path.encode("utf-8"), C.byref(dim_c), C.byref(rows_c), _vp(base_keys))

    texts, E = load_corpus_inputs(args)
    n = len(texts)
    T = make_pca_targets(E, dim, pca_in=args.load_pca)
    _, bmask = resolve_basis_mask(args)
    blob, off, H, MQ, ptr, keys, _, idf = scan_and_build_vocab(lib, texts, args.min_df, basis_mask=bmask)
    if len(keys) == 0:
        raise SystemExit("No tenant features met --min-df threshold")
    r_all = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    mq_f = MQ.astype(np.float64) * (1.0 / 64.0)
    none = np.zeros(0, np.uint64)
    with np.load(args.load_pca) as z:
        known, support = (z["keys"], z["support"]) if "keys" in z.files else (none, np.zeros(0, f32))
    hold = np.zeros(len(keys), f32)
    if len(known):
        at = np.minimum(np.searchsorted(known, keys), len(known) - 1)
        hold = np.where(known[at] == keys, args.hold * support[at], 0).astype(f32) * idf ** 2

    def system(keys, idf):
        known_u = np.union1d(base_keys, keys)
        at = np.minimum(np.searchsorted(known_u, H), len(known_u) - 1)
        ok_tot = known_u[at] == H
        m_tot = np.maximum(np.bincount(r_all[ok_tot], weights=(mq_f[ok_tot] ** 2), minlength=n), 1e-6).astype(f32)
        base_part = np.zeros((n, dim), f32)
        st = lib.spn_bridge_base_kept_contrib(base_path.encode("utf-8"), blob, _vp(off), C.c_int64(n), C.c_size_t(0),
                                              _vp(none), _vp(m_tot), _vp(base_part))
        if st != 0:
            raise SystemExit(f"Reading the base part failed with status {st}")
        p, ix, _, v_raw = build_csr(H, MQ, ptr, keys, idf)
        at_o = np.minimum(np.searchsorted(keys, H), len(keys) - 1)
        ok_own = keys[at_o] == H
        m_own = np.maximum(np.bincount(r_all[ok_own], weights=(mq_f[ok_own] ** 2), minlength=n), 1e-6).astype(f32)
        v_raw = (v_raw * np.repeat(np.sqrt(m_own / m_tot), np.diff(p))).astype(f32)
        return (p, ix, (v_raw * idf[ix]).astype(f32), v_raw), np.ascontiguousarray(T - base_part, f32)

    csr, left = system(keys, idf)
    D = np.zeros((len(keys), dim), f32)
    if len(keys) > args.max_delta_rows:
        lam, _ = fit_ridge(lib, n, csr, left, args.lambda_ratio, 5 * args.cg_tol, args.max_iter, D, 1e-4, hold, threads=args.threads)
        keep = np.sort(np.argsort(-removal_cost(csr, D, lam), kind="stable")[:args.max_delta_rows])
        keys, idf, hold, D = keys[keep], idf[keep], hold[keep], np.ascontiguousarray(D[keep])
        csr, left = system(keys, idf)
    V = len(keys)
    lam, iters = fit_ridge(lib, n, csr, left, args.lambda_ratio, args.cg_tol, args.max_iter, D, 1e-4, hold, threads=args.threads)
    R0, found, unit = np.zeros((V, dim), f32), np.zeros(V, np.uint8), C.c_float()
    if lib.spn_bridge_base_rows(base_path.encode("utf-8"), C.c_size_t(V), _vp(keys), _vp(R0), _vp(found), C.byref(unit)) != 0:
        raise SystemExit("Reading the base rows failed")
    R = np.ascontiguousarray(R0 + D * idf[:, None], f32)
    if args.polish_sweeps > 0:
        p_out, j_ix, _, v_raw = csr
        own = np.zeros((n, dim), f32)
        lib.spn_bridge_csr_mul(C.c_int64(n), _vp(p_out), _vp(j_ix), _vp(v_raw), _vp(R0), C.c_int32(dim), _vp(own))
        target = np.ascontiguousarray(left + own, f32)
        lamf = np.ascontiguousarray(lam / (idf ** 2), f32)
        lib.spn_bridge_polish_int4(C.c_int64(n), C.c_int64(V), _vp(p_out), _vp(j_ix), _vp(v_raw), _vp(target), C.c_int32(dim),
                                   _vp(lamf), unit, C.c_int32(args.polish_sweeps), C.c_int32(args.threads), _vp(R0), _vp(R))

    out_path = str(Path(args.out).resolve())
    stats = np.zeros(5, np.uint32)
    st = lib.spn_bridge_write_delta(base_path.encode("utf-8"), out_path.encode("utf-8"),
                                    C.c_size_t(V), _vp(keys), _vp(R), None, _vp(stats))
    if st != 0:
        raise SystemExit(f"spinarc::compile_delta failed with status code {st}")
    kb = Path(out_path).stat().st_size / 1024.0
    print(f"[spinarc_build v1.0] Wrote verified delta '{out_path}' ({kb:.1f} KB, replaced={stats[0]}, "
          f"inserted={stats[1]}, aliased={stats[2]}, dirty_buckets={stats[3]}, kicks={stats[4]}, "
          f"ridge_iters={iters}, elapsed={time.time() - t0:.1f}s)")



def _shadow_residual_targets(z_s1: np.ndarray, hits_s1: np.ndarray, E_teacher: np.ndarray,
                             dim_out: int, max_anchors: int, beta: float, top_k: int) -> tuple[np.ndarray, float]:
    """Computes Student-Shadow Residual targets R(x) = T_B(x) - E_U[T_B(u) | z^{S_1}(x)] projected to dim_out."""
    E_u = l2_rows(E_teacher).astype(np.float64)
    n = len(E_u)
    valid = np.flatnonzero(hits_s1 > 0)
    if len(valid) == 0:
        raise SystemExit("Primary base table produced zero lexical hits across the entire training corpus")
    m = min(len(valid), max(1, int(max_anchors)))
    anc_idx = valid[np.linspace(0, len(valid) - 1, num=m, dtype=np.int64)]
    U_s1 = z_s1[anc_idx].astype(np.float64)
    U_tb = E_u[anc_idx]

    R = E_u.copy()
    k_eff = min(max(1, int(top_k)), m)
    for start in range(0, n, 2048):
        sl = slice(start, min(n, start + 2048))
        q = z_s1[sl].astype(np.float64)
        q_valid = (hits_s1[sl] > 0)
        if not np.any(q_valid):
            continue
        logits = (q @ U_s1.T) * float(beta)
        if k_eff < m:
            idx = np.argpartition(logits, -k_eff, axis=1)[:, -k_eff:]
            sub = np.take_along_axis(logits, idx, axis=1)
            sub -= sub.max(axis=1, keepdims=True)
            np.exp(sub, out=sub)
            sub /= np.maximum(sub.sum(axis=1, keepdims=True), 1e-30)
            p = np.zeros_like(logits)
            p[np.arange(len(sub))[:, None], idx] = sub
        else:
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            p = logits / np.maximum(logits.sum(axis=1, keepdims=True), 1e-30)
        shadow_tb = p @ U_tb
        R[sl] = np.where(q_valid[:, None], E_u[sl] - shadow_tb, E_u[sl])

    tot_var = float(((E_u - E_u.mean(0, keepdims=True)) ** 2).sum())
    res_var = float(((R - R.mean(0, keepdims=True)) ** 2).sum())
    blindspot_ratio = res_var / max(tot_var, 1e-12)

    mu = R.mean(axis=0, keepdims=True)
    Rc = R - mu
    if Rc.shape[1] < dim_out:
        raise SystemExit(f"Teacher embedding dim ({Rc.shape[1]}) < boosted sidecar dim ({dim_out})")
    eigvals, eigvecs = np.linalg.eigh(np.cov(Rc.T))
    U = eigvecs[:, ::-1][:, :dim_out]
    max_idx = np.argmax(np.abs(U), axis=0)
    signs = np.where(U[max_idx, np.arange(dim_out)] < 0, -1.0, 1.0)
    U = U * signs
    proj = Rc @ U
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    # Smoothly damp already-explained near-zero residual documents instead of amplifying float noise to unit norm
    floor_norm = max(float(np.quantile(norms, 0.20)), 1e-6)
    targets = (proj / np.maximum(norms, floor_norm)).astype(f32)
    return np.ascontiguousarray(targets, f32), blindspot_ratio


def cmd_boost(args):
    """Student-Shadow Boosting Distillation: compiles a compact orthogonal sidecar .spnx targeting S_1's blind spots."""
    t0 = time.time()
    lib = _load_bridge()
    primary_path = str(Path(args.primary_base).resolve())
    p_dim = C.c_uint32()
    st = lib.spn_bridge_encode_base(primary_path.encode("utf-8"), None, None, C.c_int64(0),
                                    C.c_int32(args.threads), C.byref(p_dim), None, None)
    if st != 0:
        raise SystemExit(f"Cannot open primary base '{primary_path}' (status={st})")

    texts, E = load_corpus_inputs(args)
    n = len(texts)
    blob, off = _pack_texts(texts)
    d1 = int(p_dim.value)
    z_s1 = np.zeros((n, d1), f32)
    hits_s1 = np.zeros(n, np.uint32)
    st = lib.spn_bridge_encode_base(primary_path.encode("utf-8"), blob, _vp(off), C.c_int64(n),
                                    C.c_int32(args.threads), C.byref(p_dim), _vp(z_s1), _vp(hits_s1))
    if st != 0:
        raise SystemExit(f"Encoding corpus with primary base failed (status={st})")

    bname, bmask = resolve_basis_mask(args)
    T_res, blind_ratio = _shadow_residual_targets(
        z_s1, hits_s1, E, args.dim, args.anchors, args.shadow_beta, args.shadow_topk,
    )
    print(f"[spinarc_build boost] Primary S_1 ({d1}-D) blind-spot residual variance={100.0 * blind_ratio:.1f}%, "
          f"compiling {args.dim}-D sidecar (basis={bname}, max_rows={args.max_rows})")

    _, _, H, MQ, ptr, keys, _, idf = scan_and_build_vocab(
        lib, texts, args.min_df, args.max_rows if args.select == "df" else 0, basis_mask=bmask,
    )
    candidates = len(keys)
    if candidates == 0:
        raise SystemExit("No feature met --min-df for boosted sidecar")
    csr = build_csr(H, MQ, ptr, keys, idf)
    B = np.zeros((candidates, args.dim), f32)
    if candidates > args.max_rows:
        lam, it = fit_ridge(lib, n, csr, T_res, args.lambda_ratio, 5 * args.cg_tol, args.max_iter, B, threads=args.threads)
        cost = removal_cost(csr, B, lam)
        keep = np.sort(np.argsort(-cost, kind="stable")[:args.max_rows])
        print(f"[spinarc_build boost] Kept {len(keep)} of {candidates} residual features "
              f"({100 * cost[keep].sum() / max(cost.sum(), 1e-30):.1f}% of residual cost, {it} CG iters)")
        keys, idf, B = keys[keep], idf[keep], np.ascontiguousarray(B[keep])
        csr = build_csr(H, MQ, ptr, keys, idf)
    V = len(keys)
    if V > 131072:
        raise SystemExit(f"Too many rows ({V} > 131072): lower --max-rows")
    lam, iters = fit_ridge(lib, n, csr, T_res, args.lambda_ratio, args.cg_tol, args.max_iter, B, threads=args.threads)
    p_out, j_ix, _, v_raw = csr
    R = np.ascontiguousarray(B * idf[:, None], f32)
    unit = float(np.quantile(np.abs(R).max(1), args.unit_quantile) / (7.0 * 127.0))
    if args.polish_sweeps > 0:
        lamf = np.ascontiguousarray(lam / (idf ** 2), f32)
        lib.spn_bridge_polish_int4(C.c_int64(n), C.c_int64(V), _vp(p_out), _vp(j_ix), _vp(v_raw),
                                   _vp(T_res), C.c_int32(args.dim), _vp(lamf), C.c_float(unit),
                                   C.c_int32(args.polish_sweeps), C.c_int32(args.threads), None, _vp(R))

    out_path = str(Path(args.out).resolve())
    st = lib.spn_bridge_write_base(
        out_path.encode("utf-8"), C.c_uint32(args.dim), C.c_float(args.max_load), C.c_float(args.unit_quantile),
        C.c_float(unit if args.polish_sweeps > 0 else 0.0), C.c_int(0 if args.strip_keys else 1),
        C.c_size_t(V), _vp(keys), _vp(R), blob, _vp(off), C.c_int64(n), C.c_int32(args.threads),
    )
    if st != 0:
        raise SystemExit(f"spinarc::build_base failed for boosted sidecar with status {st}")
    kb = Path(out_path).stat().st_size / 1024.0
    print(f"[spinarc_build boost] Wrote verified boosted sidecar '{out_path}' ({kb:.1f} KB, dim={args.dim}, "
          f"rows={V}, ridge_iters={iters}, elapsed={time.time() - t0:.1f}s)")


def cmd_fuse(args):
    """Cross-paradigm Tempered-Whitened Orthogonal Procrustes Multi-Teacher Consensus."""
    t_paths = args.teachers
    m = len(t_paths)
    weights = args.weights if args.weights else [1.0 / m] * m
    gammas = args.whiten_gammas if args.whiten_gammas else [0.0] * m
    if len(weights) != m or len(gammas) != m:
        raise SystemExit("--weights and --whiten-gammas must match the number of --teachers")
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]
    dim = args.dim

    projected = []
    for idx, (tp, gamma) in enumerate(zip(t_paths, gammas)):
        E = np.load(tp).astype(np.float64)
        mu = E.mean(axis=0, keepdims=True)
        Ec = E - mu
        if Ec.shape[1] < dim:
            raise SystemExit(f"Teacher {tp} dim ({Ec.shape[1]}) < target dim ({dim})")
        cov = np.cov(Ec.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:dim]
        vals = np.maximum(eigvals[order], 1e-8)
        vecs = eigvecs[:, order]
        max_idx = np.argmax(np.abs(vecs), axis=0)
        signs = np.where(vecs[max_idx, np.arange(dim)] < 0, -1.0, 1.0)
        vecs = vecs * signs
        Z = Ec @ vecs
        if gamma > 0.0:
            Z = Z * (vals[None, :] ** (-gamma))
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        projected.append(Z)
        print(f"[spinarc_build fuse] Projected teacher[{idx}] '{tp}' -> {Z.shape} (whiten_gamma={gamma:.3f}, weight={weights[idx]:.3f})")

    anchor = projected[0]
    fused = weights[0] * anchor
    for idx in range(1, m):
        Zi = projected[idx]
        U_svd, _, Vt_svd = np.linalg.svd(Zi.T @ anchor, full_matrices=False)
        Q = U_svd @ Vt_svd
        fused = fused + weights[idx] * (Zi @ Q)

    fused = (fused / np.maximum(np.linalg.norm(fused, axis=1, keepdims=True), 1e-12)).astype(f32)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, fused)
    print(f"[spinarc_build fuse] Wrote Procrustes consensus targets '{out_p}' (shape={fused.shape}, dtype=float32)")


def main():
    ap = argparse.ArgumentParser(description="Spinarc v1.0 offline .spnx base and .spnd tenant-delta compiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--panel", nargs="+", help="One or more cached panel .bin files")
        p.add_argument("--texts", help="UTF-8 text file (one per line) or .jsonl file")
        p.add_argument("--text-key", default="text", help="JSON key when --texts is .jsonl")
        p.add_argument("--embeddings", help="NumPy .npy float32 teacher embeddings [N, D_teacher or 256]")
        p.add_argument("--load-pca", help="Load precomputed PCA mean & components from .npz")
        p.add_argument("--lambda-ratio", type=float, default=0.35, help="Ridge lambda / mean_row_norm2 (default: 0.35)")
        p.add_argument("--cg-tol", type=float, default=4e-3, help="CG relative residual tolerance")
        p.add_argument("--max-iter", type=int, default=300, help="Max CG iterations")
        p.add_argument("--threads", type=int, default=0, help="OpenMP threads for deterministic 64-block CG (0 = auto)")
        p.add_argument("--preset", choices=("tool-schema", "nl-fewshot"), default="tool-schema",
                       help="Feature basis preset: tool-schema (U+B+S) for API/tool schemas; nl-fewshot (U+B) for few-shot NL intent classification")
        p.add_argument("--basis", choices=("u+b+s", "u+b", "u+s", "u"), default=None,
                       help="Explicit feature basis override (overrides --preset)")

    p_base = sub.add_parser("base", help="Compile a .spnx base artifact")
    add_common(p_base)
    p_base.add_argument("--out", required=True, help="Output .spnx path")
    p_base.add_argument("--save-pca", help="Save fitted PCA mean & components to .npz for later delta builds")
    p_base.add_argument("--dim", type=int, default=256, choices=(64, 128, 192, 256))
    p_base.add_argument("--min-df", type=int, default=2, help="Minimum document frequency (default: 2)")
    p_base.add_argument("--max-rows", type=int, default=60000, help="Table rows to keep (default: 60000, ~8.3 MB)")
    p_base.add_argument("--select", choices=("cost", "df"), default="cost")
    p_base.add_argument("--max-load", type=float, default=0.75)
    p_base.add_argument("--unit-quantile", type=float, default=0.9995)
    p_base.add_argument("--polish-sweeps", type=int, default=2)
    p_base.add_argument("--strip-keys", action="store_true")
    p_base.set_defaults(func=cmd_base)

    p_delta = sub.add_parser("delta", help="Compile a .spnd tenant overlay delta against a .spnx base")
    add_common(p_delta)
    p_delta.add_argument("--base", required=True, help="Input .spnx base table (with KEYS section)")
    p_delta.add_argument("--out", required=True, help="Output .spnd delta path")
    p_delta.add_argument("--min-df", type=int, default=2)
    p_delta.add_argument("--max-delta-rows", type=int, default=4000)
    p_delta.add_argument("--hold", type=float, default=0.1)
    p_delta.add_argument("--polish-sweeps", type=int, default=2)
    p_delta.set_defaults(func=cmd_delta)

    p_boost = sub.add_parser(
        "boost",
        help="Student-Shadow Boosting Distillation: compile a compact sidecar .spnx targeting a primary .spnx student's blind spots",
    )
    add_common(p_boost)
    p_boost.add_argument("--primary-base", required=True, help="Compiled primary student .spnx table (S_1)")
    p_boost.add_argument("--out", required=True, help="Output boosted sidecar .spnx path (plug into enable_table_shadow)")
    p_boost.add_argument("--dim", type=int, default=64, choices=(64, 128, 192, 256), help="Sidecar dimension (default: 64)")
    p_boost.add_argument("--min-df", type=int, default=2)
    p_boost.add_argument("--max-rows", type=int, default=4000, help="Sidecar rows to keep (default: 4000, ~190 KB at 64-D)")
    p_boost.add_argument("--select", choices=("cost", "df"), default="cost")
    p_boost.add_argument("--max-load", type=float, default=0.75)
    p_boost.add_argument("--unit-quantile", type=float, default=0.9995)
    p_boost.add_argument("--polish-sweeps", type=int, default=2)
    p_boost.add_argument("--strip-keys", action="store_true")
    p_boost.add_argument("--anchors", type=int, default=2048, help="Unlabeled anchors M for S_1 shadow subtraction")
    p_boost.add_argument("--shadow-beta", type=float, default=16.0, help="Primary student anchor inverse temperature")
    p_boost.add_argument("--shadow-topk", type=int, default=64, help="Primary student top-k anchor neighborhood")
    p_boost.set_defaults(func=cmd_boost)

    p_fuse = sub.add_parser("fuse", help="Fuse multiple teacher embeddings via Tempered-Whitened Orthogonal Procrustes")
    p_fuse.add_argument("--teachers", nargs="+", required=True, help="List of teacher .npy embedding matrices [N, D_m] (first is anchor)")
    p_fuse.add_argument("--weights", nargs="+", type=float, help="Consensus weights (default: uniform)")
    p_fuse.add_argument("--whiten-gammas", nargs="+", type=float, help="Spectral whitening exponents gamma >= 0 per teacher (e.g. 0.15 for generative LLM hidden states)")
    p_fuse.add_argument("--dim", type=int, default=256, choices=(64, 128, 192, 256))
    p_fuse.add_argument("--out", required=True, help="Output fused [N, dim] float32 .npy path")
    p_fuse.set_defaults(func=cmd_fuse)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
