// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// mlops_fbla_decode against a float64 host model of the format's definition (include/mlops_fbla.h): per group q-hat = rint(z * fl(127 / max|z|)), z = q * step_K exact, sq = max|z| *
// fl(sl / 127), sl = fl(scale * log2 e); per 16-token sub-block the coarse or the full code by W_j = 2^(lse_j - R) > tau (from the coarse scores), p = round(255 * 2^(s - m_block)),
// o = sum_j 2^m_j sum_t p_t v_t / sum_j 2^m_j sum_t p_t. Both layouts, GQA 1 / 2 / 4, every work decomposition, a partial open group. MUFU 2^x / log2 may shift a rounded p by one: bound on BF16 output.
#include "mlops_fbla.h"
#include "mlops_fbla_items.h"
#include "rope.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

// Cases hold this shared while they run; one that captures a CUDA graph takes it exclusively (a device-wide synchronize is not
// allowed while any stream captures).
static std::shared_mutex gpu_lock;
struct ExclusiveGpu {
  ExclusiveGpu() { gpu_lock.unlock_shared(); gpu_lock.lock(); }
  ~ExclusiveGpu() { gpu_lock.unlock(); gpu_lock.lock_shared(); }
};

// A case's report goes to its own buffer while the cases run on several threads, and is printed in the cases' order.
static thread_local std::string *report_sink = nullptr;
static void say(const char *fmt, ...) {
  char text[1024];
  va_list args;
  va_start(args, fmt);
  vsnprintf(text, sizeof text, fmt, args);
  va_end(args);
  if (report_sink) *report_sink += text;
  else fputs(text, stdout);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static float b2f(uint16_t x) { uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2b(float x) {
  uint32_t u; memcpy(&u, &x, 4);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f2b_dir(float x, int dir) {  // toward -inf (dir < 0) or +inf
  uint16_t b = f2b(x);
  if (dir < 0 ? b2f(b) > x : b2f(b) < x) b = (b2f(b) > 0) == (dir > 0) ? b + 1 : b - 1;
  if (dir < 0 && b2f(b) > x) b = b2f(b) >= 0 ? b - 1 : b + 1;
  return b;
}

// D: the channels of a half of a head, the unit of the format (records, metadata, the query's quantization); DT: the head dimension of the run (a
// multiple of 128, set by main from MLOPS_FBLA_TEST_DIM or the loop over the dimensions of the library), H = DT / D halves.
constexpr int D = 128, G = 128, S = 16;
static thread_local int DT = 128;  // (thread-local: the jobs of the dimensions run side by side, each sets its own)
static int H() { return DT / D; }
// the head dimension of the caller's tensors (a multiple of 8, at most DT, more than DT - 128): 0 is DT; the channels past it are 0 in q, k and v, the rows of the
// tensors the library gets and gives have hdim() channels
static thread_local int HD = 0;
static int hdim() { return HD ? HD : DT; }
// rows of DT channels -> rows of hdim() channels (the channels past it are 0)
template <class T> static std::vector<T> pack_rows(const std::vector<T> &p, size_t rows) {
  if (hdim() == DT) return p;
  std::vector<T> r(rows * hdim());
  for (size_t i = 0; i < rows; ++i) std::copy_n(p.begin() + i * DT, hdim(), r.begin() + i * hdim());
  return r;
}

// mlops_fbla.h, written from its text: the byte of a record holding word w of K (tensor 0) or V (1) of a lane.
static int word_at(int bits, int tensor, int lane, int w) {
  if (bits == 4) return 1024 * tensor + (w < 4 ? 16 * lane + 4 * w : 512 + 16 * lane + 4 * (w - 4));
  if (bits == 2) return 512 * tensor + 16 * lane + 4 * w;
  if (w < 4) return 512 * tensor + 16 * lane + 4 * w;
  return tensor ? 1280 + 8 * lane + 4 * (w - 4) : 1024 + 16 * (lane % 16) + 8 * (lane / 16) + 4 * (w - 4);
}
// V slot s -> (channel, token quad)
static void v_of(int bits, int s, int &ch, int &j) {
  if (bits == 4) { ch = s < 8 ? s % 2 : 2 + s % 2; j = s < 8 ? s / 2 : (s - 8) / 2; }
  else if (bits == 2) { ch = s / 4; j = s % 4; }
  else if (s < 4) { ch = 0; j = s; }
  else if (s >= 6 && s < 10) { ch = 1; j = s - 6; }
  else if (s >= 12) { ch = 3; j = s - 12; }
  else { ch = 2; j = s == 4 ? 0 : s == 5 ? 1 : s == 10 ? 2 : 3; }
}
// code of slot s, byte b of a lane into a record
static void put(uint8_t *rec, int bits, int tensor, int lane, int s, int b, int code) {
  auto set = [&](int w, int bit, int v, int n) {
    for (int k = 0; k < n; ++k) if (v >> k & 1) rec[word_at(bits, tensor, lane, w) + b] |= (uint8_t)(1u << (bit + k));
  };
  if (bits == 4) set(s % 8, 4 * (s / 8), code, 4);
  else if (bits == 2) set(s % 4, 2 * (s / 4), code, 2);
  else if (s < 12) set(s % 6, 3 * (s / 6), code, 3);
  else { const int r = s - 12; set(r, 6, code & 3, 2); set(4 + r / 2, 6 + r % 2, code >> 2, 1); }
}

struct Case {
  int cb, fb, B, QH, KH, N, groups, nb, cgroups;  // cgroups: groups of the capacity (layout stride)
  float tau;
  std::vector<float> q, k, v;                       // dense [.., N, 128], BF16-valued
  std::vector<uint16_t> qb, kbase, kstep, vbase, vstep, sk, sv, ok, ov, meta;
  std::vector<uint8_t> kcode, vcode;                // full 6-bit codes
  std::vector<uint8_t> coarse, fine;

  Case(int cb_, int fb_, int B_, int QH_, int KH_, int N_, float tau_, unsigned seed, int capacity)
      : cb(cb_), fb(fb_), B(B_), QH(QH_), KH(KH_), N(N_), groups((N_ + G - 1) / G), nb(groups * 8),
        cgroups((std::max(capacity, N_) + G - 1) / G), tau(tau_) {
    std::mt19937 r(seed);
    std::normal_distribution<float> n01(0.f, 1.f);
    const size_t heads = (size_t)B * KH, pad = (size_t)groups * G;
    q.resize((size_t)B * QH * DT); qb.resize(q.size());
    for (size_t i = 0; i < q.size(); ++i) { qb[i] = (int)(i % DT) < hdim() ? f2b(1.5f * n01(r)) : 0; q[i] = b2f(qb[i]); }
    k.assign(heads * pad * DT, 0.f); v.assign(k.size(), 0.f);
    std::vector<float> chan(DT);
    for (int c = 0; c < DT; ++c) chan[c] = .2f + 1.5f * fabsf(n01(r));  // uneven channel ranges, as in K
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < N; ++t)
        for (int c = 0; c < DT; ++c) {
          k[(h * pad + t) * DT + c] = c < hdim() ? b2f(f2b(chan[c] * n01(r) + (c % 7 == 0 ? 3.f : 0.f))) : 0.f;
          v[(h * pad + t) * DT + c] = c < hdim() ? b2f(f2b(n01(r))) : 0.f;
        }
    // metadata and codes of every group (the exact groups' are unused)
    kbase.resize(heads * cgroups * DT); kstep.resize(kbase.size()); vbase.resize(kbase.size()); vstep.resize(kbase.size());
    kcode.assign(heads * pad * DT, 0); vcode.assign(kcode.size(), 0);
    for (int pass = 0; pass < 2; ++pass) {
      const std::vector<float> &x = pass ? v : k;
      std::vector<uint16_t> &base = pass ? vbase : kbase, &step = pass ? vstep : kstep;
      std::vector<uint8_t> &code = pass ? vcode : kcode;
      for (size_t h = 0; h < heads; ++h)
        for (int g = 0; g < groups; ++g)
          for (int c = 0; c < DT; ++c) {
            const int n = std::min(G, N - g * G);
            float lo = INFINITY, hi = -INFINITY;
            for (int t = 0; t < n; ++t) { const float e = x[(h * pad + g * G + t) * DT + c]; lo = std::min(lo, e); hi = std::max(hi, e); }
            const size_t m = (h * cgroups + g) * DT + c;
            base[m] = f2b_dir(lo, -1);
            step[m] = f2b_dir((hi - b2f(base[m])) * (1.f / 63.f), +1);
            for (int t = 0; t < n; ++t) {
              const float e = x[(h * pad + g * G + t) * DT + c];
              const float s = b2f(step[m]), inv = s > 0 ? 1.f / s : 0.f;
              code[(h * pad + g * G + t) * DT + c] = (uint8_t)std::min(63.f, std::max(0.f, nearbyintf((e - b2f(base[m])) * inv)));
            }
          }
    }
    // exact sink (group 0) and open (last group) arrays, [heads][128][DT]
    sk.assign(heads * G * DT, 0); sv.assign(sk.size(), 0); ok.assign(sk.size(), 0); ov.assign(sk.size(), 0);
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < G; ++t)
        for (int c = 0; c < DT; ++c) {
          const size_t e = (h * G + t) * DT + c;
          sk[e] = f2b(k[(h * pad + t) * DT + c]); sv[e] = f2b(v[(h * pad + t) * DT + c]);
          const int to = (groups - 1) * G + t;
          if (to < N) { ok[e] = f2b(k[(h * pad + to) * DT + c]); ov[e] = f2b(v[(h * pad + to) * DT + c]); }
        }
    // records and metadata: the record of sub-block j, half hh is the (j H + hh)-th of the head's, channel c of the half is c % 128
    const size_t Hh = H();
    coarse.assign(heads * cgroups * 8 * Hh * 2 * cb * 256, 0);
    fine.assign(heads * cgroups * 8 * Hh * 2 * fb * 256, 0);
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < N; ++t)
        for (int ch = 0; ch < DT; ++ch) {
          const int c = ch % D, hh = ch / D;
          const size_t sub = (h * cgroups * 8 + t / S) * Hh + hh;
          const int tt = t % S, ck = kcode[(h * pad + t) * DT + ch], cv = vcode[(h * pad + t) * DT + ch];
          const int lk = tt + 16 * (c / 64), sk_ = (c % 64) / 4, bk = c % 4;
          int sv_ = 0;
          for (int x = 0; x < 16; ++x) { int cc, j; v_of(cb, x, cc, j); if (cc == c % 4 && j == tt / 4) sv_ = x; }
          int svf = 0;
          for (int x = 0; x < 16; ++x) { int cc, j; v_of(fb, x, cc, j); if (cc == c % 4 && j == tt / 4) svf = x; }
          uint8_t *rc = coarse.data() + sub * 2 * cb * 256, *rf = fine.data() + sub * 2 * fb * 256;
          put(rc, cb, 0, lk, sk_, bk, ck >> fb); put(rf, fb, 0, lk, sk_, bk, ck & ((1 << fb) - 1));
          put(rc, cb, 1, c / 4, sv_, tt % 4, cv >> fb); put(rf, fb, 1, c / 4, svf, tt % 4, cv & ((1 << fb) - 1));
        }
    meta.assign(heads * cgroups * 512 * Hh, 0);  // a group's metadata: the KiB of half hh at hh KiB
    for (size_t hg = 0; hg < heads * cgroups; ++hg)
      for (int ch = 0; ch < DT; ++ch) {
        const int c = ch % D, hh = ch / D;
        uint16_t *m = meta.data() + (hg * Hh + hh) * 512;
        const int l = c / 4, x = c % 4;
        m[8 * l + x] = kbase[hg * DT + ch]; m[8 * l + 4 + x] = kstep[hg * DT + ch];
        m[256 + 8 * l + x] = vbase[hg * DT + ch]; m[256 + 8 * l + 4 + x] = vstep[hg * DT + ch];
      }
  }

  // float64 model of the definition, decode semantics at position P - 1 over its prefix of P tokens, queries qv [B, QH, D]. pc / pe: tokens of a P block (its maximum and
  // weight) in the closed / the BF16 groups: 16 in decode and the DP4A prefill, 128 / 64 in the tensor-core prefill. fpe: the BF16 groups' P = 255 2^(s - mb) rounded to
  // BF16 (the tensor-core prefill), else rint (every block's of decode and DP4A)
  std::vector<double> reference_at(int P, const float *qv, int pc = S, int pe = S, bool fpe = false, bool joint = false) const {
    const int groups = (P + G - 1) / G, nb = groups * 8, N = P;
    const size_t pad = (size_t)this->groups * G;
    const float sl = (1.f / sqrtf((float)hdim())) * 1.4426950408889634f;  // FP32, as the kernel scales q
    const double hoff = .5 * ((1 << fb) - 1);
    std::vector<double> out((size_t)B * QH * DT);
    for (int b = 0; b < B; ++b)
      for (int hq = 0; hq < QH; ++hq) {
        const int hk = hq / (QH / KH);
        const size_t h = (size_t)b * KH + hk;
        std::vector<float> qs(DT);
        for (int c = 0; c < DT; ++c) qs[c] = qv[((size_t)b * QH + hq) * DT + c] * sl;
        // per sub-block: coarse and full scores
        std::vector<double> sc((size_t)nb * S, -INFINITY), sf(sc.size(), -INFINITY);
        std::vector<char> exact(nb, 0);
        for (int g = 0; g < groups; ++g) {
          const bool ex = g == 0 || g == groups - 1;
          const int n = std::min(G, N - g * G);
          // q is quantized per half of the head (joint: over the whole head, as the tensor-core prefill of the wider heads does): its own q-hat, scale, base term
          // and sum; a token's score is the sum over the parts
          const int nq = joint ? 1 : H(), wq = DT / nq;
          std::vector<int8_t> qh(DT, 0);
          std::vector<double> sq(nq, 0), qbs(nq, 0), qsum(nq, 0);
          if (!ex) {  // z = q step exact; q-hat = rint(z r) of the exact product (z r in double: exact, then one rounding)
            const float *qr = qv + ((size_t)b * QH + hq) * DT;
            for (int hh = 0; hh < nq; ++hh) {
              float amax = 0;
              for (int c = hh * wq; c < (hh + 1) * wq; ++c) amax = std::max(amax, fabsf(qr[c] * b2f(kstep[(h * cgroups + g) * DT + c])));
              const float sqf = amax * (sl * (1.f / 127.f)), rq = amax > 0 ? 127.f / amax : 0.f;
              for (int c = hh * wq; c < (hh + 1) * wq; ++c) {
                const float z = qr[c] * b2f(kstep[(h * cgroups + g) * DT + c]);
                qh[c] = (int8_t)nearbyint((double)z * rq);
                qbs[hh] += (double)qr[c] * b2f(kbase[(h * cgroups + g) * DT + c]);
                qsum[hh] += qh[c];
              }
              qbs[hh] *= sl;
              sq[hh] = sqf;
            }
          }
          for (int t = 0; t < n; ++t) {
            const int tok = g * G + t;
            if (ex) {
              double s = 0;
              for (int c = 0; c < DT; ++c) s += (double)qs[c] * k[(h * pad + tok) * DT + c];
              sc[tok] = sf[tok] = s;
            } else {
              double scs = 0, sfs = 0;
              for (int hh = 0; hh < nq; ++hh) {
                double ic = 0, iff = 0;
                for (int c = hh * wq; c < (hh + 1) * wq; ++c) {
                  const int code = kcode[(h * pad + tok) * DT + c];
                  ic += (double)qh[c] * (code >> fb); iff += (double)qh[c] * code;
                }
                scs += qbs[hh] + sq[hh] * ((1 << fb) * ic + hoff * qsum[hh]);
                sfs += qbs[hh] + sq[hh] * iff;
              }
              sc[tok] = scs;
              sf[tok] = sfs;
            }
          }
          for (int j = 0; j < 8; ++j) exact[g * 8 + j] = ex;
        }
        // the P blocks: start token and length (pc or pe tokens, within a group)
        std::vector<int> bs, bl;
        for (int g = 0; g < groups; ++g) {
          const int len = exact[g * 8] ? pe : pc;
          for (int t0 = 0; t0 < G; t0 += len) { bs.push_back(g * G + t0); bl.push_back(len); }
        }
        const int nbk = (int)bs.size();
        std::vector<double> p(G);
        auto block = [&](const std::vector<double> &s, int j, double &mb, double &sp) {
          mb = -INFINITY;
          for (int t = 0; t < bl[j]; ++t) mb = std::max(mb, s[bs[j] + t]);
          sp = 0;
          const bool fp = fpe && exact[bs[j] / S];
          for (int t = 0; t < bl[j]; ++t) {
            const double x = std::isfinite(s[bs[j] + t]) ? 255.0 * exp2(s[bs[j] + t] - mb) : 0;
            p[t] = fp ? b2f(f2b((float)x)) : nearbyint(x);
            sp += p[t];
          }
        };
        double R = -INFINITY;
        std::vector<double> lse(nbk, -INFINITY);
        for (int j = 0; j < nbk; ++j) {
          double mb, sp;
          block(sc, j, mb, sp);
          if (!std::isfinite(mb)) continue;
          lse[j] = mb + log2(sp);
          R = std::max(R, lse[j]) + log2(1 + exp2(-fabs(R - lse[j])));
        }
        double L = 0;
        std::vector<double> O(DT, 0.0);
        for (int j = 0; j < nbk; ++j) {
          if (!std::isfinite(lse[j])) continue;
          const bool ex = exact[bs[j] / S];
          const bool fine = !ex && exp2(lse[j] - R) > tau;
          double mb, sp;
          block(fine ? sf : sc, j, mb, sp);
          const double w = exp2(mb - R);
          L += w * sp;
          const int g = bs[j] / G;
          for (int c = 0; c < DT; ++c) {
            double acc = 0;
            for (int t = 0; t < bl[j]; ++t) {
              const int tok = bs[j] + t;
              if (!p[t]) continue;
              double val;
              if (ex) val = v[(h * pad + tok) * DT + c];
              else {
                const int code = vcode[(h * pad + tok) * DT + c];
                const double base = b2f(vbase[(h * cgroups + g) * DT + c]), st = b2f(vstep[(h * cgroups + g) * DT + c]);
                val = fine ? base + st * code : base + st * ((code >> fb) * (1 << fb) + hoff);
              }
              acc += p[t] * val;
            }
            O[c] += w * acc;
          }
        }
        for (int c = 0; c < DT; ++c) out[((size_t)b * QH + hq) * DT + c] = O[c] / L;
      }
    return out;
  }
  std::vector<double> reference() const { return reference_at(N, q.data()); }

};

template <class T> static T *up(const std::vector<T> &h) {
  T *p; CK(cudaMalloc(&p, h.size() * sizeof(T)));
  CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}

// Strided runs (cfg head_stride / group_stride): the cache is layer 1 of 3 whose groups lie side by side -- unit (head
// h, group g) at (layer heads + h) + g (3 heads); the other layers' units hold random bytes.
static thread_local bool g_strided = false;
constexpr int kLayers = 3, kLayer = 1;
static void set_strides(mlops_fbla_config &cfg, size_t heads) {
  cfg.head_stride = g_strided ? 1 : 0;
  cfg.group_stride = g_strided ? (int)(kLayers * heads) : 0;
}
static size_t unit_at(size_t h, size_t g, size_t heads, size_t cgroups) {
  return g_strided ? (kLayer * heads + h) + g * kLayers * heads : h * cgroups + g;
}
// h: an array of [head][capacity group] units of `unit` elements -> the device array of the run's layout (*base: the
// allocation)
template <class T> static T *place(const std::vector<T> &h, size_t unit, size_t heads, size_t cgroups, T **base) {
  std::vector<T> s(g_strided ? kLayers * heads * cgroups * unit : h.size());
  std::mt19937 r(77);
  for (auto &x : s) x = (T)r();
  for (size_t hh = 0; hh < heads; ++hh)
    for (size_t g = 0; g < cgroups; ++g)
      std::copy_n(h.begin() + (hh * cgroups + g) * unit, unit, s.begin() + unit_at(hh, g, heads, cgroups) * unit);
  *base = up(s);
  return *base;
}
// the device array of the run's layout -> [head][capacity group] units
template <class T> static std::vector<T> gather(const T *base, size_t n, size_t unit, size_t heads, size_t cgroups) {
  std::vector<T> s(g_strided ? kLayers * heads * cgroups * unit : n), h(n);
  CK(cudaMemcpy(s.data(), base, s.size() * sizeof(T), cudaMemcpyDeviceToHost));
  for (size_t hh = 0; hh < heads; ++hh)
    for (size_t g = 0; g < cgroups; ++g)
      std::copy_n(s.begin() + unit_at(hh, g, heads, cgroups) * unit, unit, h.begin() + (hh * cgroups + g) * unit);
  return h;
}
// a run's cache pointer: unit 0 of its layer
template <class T> static T *own(T *base, size_t unit, size_t heads) { return base + (g_strided ? kLayer * heads * unit : 0); }

static int run(int cb, int fb, int B, int QH, int KH, int N, float tau, unsigned seed, int capacity = 0) {
  Case c(cb, fb, B, QH, KH, N, tau, seed, capacity);
  const std::vector<double> ref = pack_rows(c.reference(), (size_t)B * QH);  // (rows of hdim() channels)
  const size_t heads = (size_t)B * KH, uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  uint16_t *dq = up(pack_rows(c.qb, (size_t)B * QH)), *dmeta, *dsk = up(c.sk), *dsv = up(c.sv), *dok = up(c.ok), *dov = up(c.ov), *dout;
  uint8_t *dc, *df;
  place(c.meta, um, heads, c.cgroups, &dmeta);
  place(c.coarse, uc, heads, c.cgroups, &dc);
  place(c.fine, uf, heads, c.cgroups, &df);
  CK(cudaMalloc(&dout, ref.size() * 2));
  mlops_fbla_config cfg{B, QH, KH, N, 0.f, tau, cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2, capacity};
  cfg.head_dim = hdim();
  set_strides(cfg, heads);
  const size_t sz = mlops_fbla_decode_scratch_bytes(&cfg);
  void *scratch; CK(cudaMalloc(&scratch, sz)); CK(cudaMemset(scratch, 0xFF, sz));  // no initial contents required
  mlops_fbla_cache cache{own(dc, uc, heads), own(df, uf, heads), own(dmeta, um, heads), dsk, dsv, dok, dov};
  int f = 0;
  std::vector<uint16_t> first;
  for (int rep = 0; rep < 2; ++rep) {  // twice: the result repeats bitwise on the used scratch
    if (mlops_fbla_decode(&cfg, dq, &cache, dout, scratch, sz, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> got(ref.size());
    CK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
    const bool same = rep == 0 || got == first;
    first = got;
    double worst = 0, rms = 0, nrm = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double e = b2f(got[i]) - ref[i];
      worst = std::max(worst, fabs(e)); rms += e * e; nrm += ref[i] * ref[i];
    }
    const double rel = sqrt(rms / nrm);
    const bool ok = rel < 4e-3 && worst < 2e-2 && same;
    char dims[16] = "";
    if (hdim() != 128) snprintf(dims, sizeof dims, " D=%d", hdim());
    say("[%s] %d+%d%s B=%d heads %d/%d N=%-6d capacity %-6d tau %-6g run %d%s: rel. RMS error %.2e, max abs %.2e%s\n",
           ok ? "PASS" : "FAIL", cb, fb, dims, B, QH, KH, N, capacity, tau, rep, g_strided ? " (strided)" : "", rel, worst,
           same ? "" : ", differs from run 0");
    f += !ok;
  }
  for (void *p : {(void *)dq, (void *)dmeta, (void *)dsk, (void *)dsv, (void *)dok, (void *)dov, (void *)dout,
                  (void *)dc, (void *)df, scratch}) cudaFree(p);
  return f;
}

// Prefill: an empty cache of capacity N filled by chunks; every chunk's queries (one per position and q head) against the float64 model at their positions (a sample: the first and
// last of a chunk, around group boundaries, every 37th), then the records and metadata of every closed group against the host's packing, bit for bit. append_only: chunks are
// appended with q = null, only the cache is checked. The prefill runs on tensor cores (P blocks of 128 tokens in closed groups, 64 in BF16 ones) on sm_75 .. sm_89 unless MLOPS_FBLA_DP4A=1
// dt: the head dimension; the tensor-core prefill of a head of more than 128 channels runs on sm_80 .. sm_89 (MLOPS_FBLA_TC_WIDE=0: not)
static bool tc_prefill(int dt = 128) {
  int dev = 0, major = 0, minor = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  const char *e = getenv("MLOPS_FBLA_DP4A"), *w = getenv("MLOPS_FBLA_TC_WIDE");
  const int cc = 10 * major + minor;
  if (dt > 128 && !(cc >= 80 && !(w && w[0] == '0'))) return false;
  return cc >= 75 && cc <= 89 && !(e && e[0] == '1');
}

static thread_local bool g_images = false;  // the cache carries the tensor-core prefill's persistent images (tc_images)
static int run_prefill(int cb, int fb, int B, int QH, int KH, int N, unsigned seed, std::vector<int> chunks,
                       bool append_only = false) {
  const bool tc = tc_prefill(DT);
  Case c(cb, fb, B, QH, KH, N, 1e-30f, seed, N);  // prefill refines every block
  const size_t pad = (size_t)c.groups * G, heads = (size_t)B * KH;
  std::mt19937 r(seed + 1000);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::vector<float> qall((size_t)B * QH * N * DT);  // [B, QH, N, DT]
  for (size_t i = 0; i < qall.size(); ++i) qall[i] = (int)(i % DT) < hdim() ? b2f(f2b(1.5f * n01(r))) : 0.f;
  const size_t uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  std::vector<uint8_t> zc(c.coarse.size(), 0), zf(c.fine.size(), 0);
  std::vector<uint16_t> zm(c.meta.size(), 0), ze(heads * G * DT, 0);
  uint8_t *dc, *df;
  uint16_t *dm, *dsk = up(ze), *dsv = up(ze), *dok = up(ze), *dov = up(ze);
  place(zc, uc, heads, c.cgroups, &dc);
  place(zf, uf, heads, c.cgroups, &df);
  place(zm, um, heads, c.cgroups, &dm);
  mlops_fbla_cache cache{own(dc, uc, heads), own(df, uf, heads), own(dm, um, heads), dsk, dsv, dok, dov};
  uint8_t *dimg = nullptr;
  if (g_images) {  // zero-filled once, then kept over the chunks (strided: the other layers' slots random)
    mlops_fbla_config one{1, 1, 1, 0, 0.f, 0.f, MLOPS_FBLA_3P3, G};
    one.head_dim = hdim();
    const size_t slot = mlops_fbla_images_bytes(&one);
    place(std::vector<uint8_t>(heads * c.cgroups * slot, 0), slot, heads, c.cgroups, &dimg);
    cache.tc_images = own(dimg, slot, heads);
  }
  int f = 0, n0 = 0;
  double err2 = 0, nrm2 = 0, worst = 0;
  long checked = 0;
  for (int cnt : chunks) {
    std::vector<uint16_t> kh(heads * cnt * DT), vh(kh.size()), qh((size_t)B * QH * cnt * DT);
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < DT; ++x) {
          kh[(h * cnt + t) * DT + x] = f2b(c.k[(h * pad + n0 + t) * DT + x]);
          vh[(h * cnt + t) * DT + x] = f2b(c.v[(h * pad + n0 + t) * DT + x]);
        }
    for (size_t hq = 0; hq < (size_t)B * QH; ++hq)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < DT; ++x) qh[(hq * cnt + t) * DT + x] = f2b(qall[(hq * N + n0 + t) * DT + x]);
    // (the library's tensors: rows of hdim() channels)
    const std::vector<uint16_t> pkh = pack_rows(kh, heads * cnt), pvh = pack_rows(vh, heads * cnt), pqh = pack_rows(qh, (size_t)B * QH * cnt);
    uint16_t *dk = up(pkh), *dv = up(pvh), *dq = up(pqh), *dout;
    CK(cudaMalloc(&dout, pqh.size() * 2));
    mlops_fbla_config cfg{B, QH, KH, n0, 0.f, 0.f, cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2, N};
    cfg.head_dim = hdim();
    set_strides(cfg, heads);
    if (mlops_fbla_prefill(&cfg, cnt, append_only ? nullptr : dq, dk, dv, &cache, append_only ? nullptr : dout, 0)) {
      fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1);
    }
    CK(cudaDeviceSynchronize());
    if (!append_only) {
      std::vector<uint16_t> got(pqh.size());
      CK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
      for (int t = 0; t < cnt; ++t) {
        const int p = n0 + t;
        if (!(t == 0 || t == cnt - 1 || p % G <= 1 || p % G == G - 1 || p % 37 == 0)) continue;
        std::vector<float> qv((size_t)B * QH * DT);
        for (size_t hq = 0; hq < (size_t)B * QH; ++hq)
          for (int x = 0; x < DT; ++x) qv[hq * DT + x] = qall[(hq * N + p) * DT + x];
        const std::vector<double> ref = c.reference_at(p + 1, qv.data(), tc ? G : S, tc ? 64 : S, tc, tc && DT > 128);
        for (size_t hq = 0; hq < (size_t)B * QH; ++hq)
          for (int x = 0; x < hdim(); ++x) {
            const double e = b2f(got[(hq * cnt + t) * hdim() + x]) - ref[hq * DT + x];
            err2 += e * e; nrm2 += ref[hq * DT + x] * ref[hq * DT + x]; worst = std::max(worst, fabs(e));
          }
        ++checked;
      }
    }
    for (void *x : {(void *)dk, (void *)dv, (void *)dq, (void *)dout}) cudaFree(x);
    n0 += cnt;
  }
  // the closed groups' records and metadata, bit for bit
  const int closed = (N - 1) / G;
  const std::vector<uint8_t> gc = gather(dc, c.coarse.size(), uc, heads, c.cgroups), gf = gather(df, c.fine.size(), uf, heads, c.cgroups);
  const std::vector<uint16_t> gm = gather(dm, c.meta.size(), um, heads, c.cgroups);
  long bad = 0;
  for (size_t h = 0; h < heads; ++h)
    for (int g = 0; g < closed; ++g) {
      const size_t hg = h * c.cgroups + g;
      for (size_t e = 0; e < uc; ++e) bad += gc[hg * uc + e] != c.coarse[hg * uc + e];
      for (size_t e = 0; e < uf; ++e) bad += gf[hg * uf + e] != c.fine[hg * uf + e];
      for (size_t e = 0; e < um; ++e) bad += gm[hg * um + e] != c.meta[hg * um + e];
    }
  const double rel = nrm2 > 0 ? sqrt(err2 / nrm2) : 0;
  const bool ok = bad == 0 && (append_only || (rel < 4e-3 && worst < 2e-2));
  char dims[16] = "";
  if (hdim() != 128) snprintf(dims, sizeof dims, " D=%d", hdim());
  say("[%s] prefill %d+%d%s B=%d heads %d/%d N=%-6d chunks %-3zu%s%s: ", ok ? "PASS" : "FAIL", cb, fb, dims, B, QH, KH, N,
         chunks.size(), append_only ? " (append only)" : g_images ? " (images)" : "", g_strided ? " (strided)" : "");
  if (!append_only) say("%ld positions, rel. RMS error %.2e, max abs %.2e; ", checked, rel, worst);
  say("closed groups' bytes differing: %ld\n", bad);
  f += !ok;
  for (void *x : {(void *)dc, (void *)df, (void *)dm, (void *)dsk, (void *)dsv, (void *)dok, (void *)dov, (void *)dimg}) cudaFree(x);
  return f;
}

// The prefill's chunks at the device length and count: n0 tokens prefilled into both caches, then the same chunks two ways -- mlops_fbla_prefill per chunk on the host, and one
// CUDA graph of mlops_fbla_prefill_at calls with the length and each chunk's count in device memory -- bit for bit, every chunk's outputs and the caches. The chunk buffers are the
// ceiling's size; the last chunk holds fewer tokens.
__global__ void step_chunk(int *length, int *count, const int *counts, int i) {
  if (threadIdx.x == 0) { *count = counts[i + 1]; *length += counts[i]; }
}
static int run_prefill_at(int cb, int fb, int B, int QH, int KH, int n0, std::vector<int> counts, unsigned seed,
                          bool append_only = false) {
  ExclusiveGpu exclusive;  // (captures a graph)
  const int hd = hdim();  // the rows of the tensors the library gets and gives; the cache's windows have DT channels a row
  const int max_count = *std::max_element(counts.begin(), counts.end());
  int total = 0;
  for (int c : counts) total += c;
  const int cap = n0 + total + 100;
  const size_t heads = (size_t)B * KH, cg = (cap + G - 1) / G;
  const size_t uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  const mlops_fbla_format fmt = cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2;
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) x = f2b(sd * n01(r)); return v; };
  struct Cache { uint8_t *c, *f; uint16_t *m, *e; mlops_fbla_cache x; uint8_t *cb_, *fb_; uint16_t *mb_; uint8_t *im = nullptr; } cache[2];
  {
    mlops_fbla_config one{1, 1, 1, 0, 0.f, 0.f, fmt, G};
    one.head_dim = DT;  // (the build)
    const size_t slot = mlops_fbla_images_bytes(&one);  // (0 where the prefill runs on CUDA cores)
    for (Cache &k : cache) {
      place(std::vector<uint8_t>(heads * cg * uc, 0), uc, heads, cg, &k.cb_);
      place(std::vector<uint8_t>(heads * cg * uf, 0), uf, heads, cg, &k.fb_);
      place(std::vector<uint16_t>(heads * cg * um, 0), um, heads, cg, &k.mb_);
      k.e = up(std::vector<uint16_t>(4 * heads * G * DT, 0));
      k.x = {own(k.cb_, uc, heads), own(k.fb_, uf, heads), own(k.mb_, um, heads), k.e, k.e + heads * G * DT,
             k.e + 2 * heads * G * DT, k.e + 3 * heads * G * DT, nullptr};
      if (slot) {
        place(std::vector<uint8_t>(heads * cg * slot, 0), slot, heads, cg, &k.im);
        k.x.tc_images = own(k.im, slot, heads);
      }
    }
  }
  const std::vector<uint16_t> kv = randn(2 * heads * (n0 + total) * hd, 2.f), qall = randn((size_t)B * QH * total * hd, 1.5f);
  mlops_fbla_config cfg{B, QH, KH, 0, 0.f, 0.f, fmt, cap};
  cfg.head_dim = hdim();
  set_strides(cfg, heads);
  {  // the prompt, n0 tokens, into both, attending (the closed groups get their images: a prefill_at cannot
     // build images of groups older than its own chunk)
    const std::vector<uint16_t> p(kv.begin(), kv.begin() + 2 * heads * n0 * hd), pq = randn((size_t)B * QH * n0 * hd, 1.5f);
    uint16_t *d = up(p), *dq = up(pq), *dout;
    CK(cudaMalloc(&dout, pq.size() * 2));
    for (Cache &k : cache)
      if (mlops_fbla_prefill(&cfg, n0, dq, d, d + heads * n0 * hd, &k.x, dout, 0)) {
        fprintf(stderr, "%s\n", mlops_fbla_last_error());
        exit(1);
      }
    cudaFree(d);
    cudaFree(dq);
    cudaFree(dout);
  }
  // the host way: every chunk compact, into cache[0]
  std::vector<std::vector<uint16_t>> outs;
  int pos = n0;
  for (int cnt : counts) {
    std::vector<uint16_t> kh(heads * cnt * hd), vh(kh.size()), qh((size_t)B * QH * cnt * hd);
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < hd; ++x) {
          kh[(h * cnt + t) * hd + x] = kv[(h * (n0 + total) + pos + t) * hd + x];
          vh[(h * cnt + t) * hd + x] = kv[(heads * (n0 + total) + h * (n0 + total) + pos + t) * hd + x];
        }
    for (size_t hq = 0; hq < (size_t)B * QH; ++hq)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < hd; ++x) qh[(hq * cnt + t) * hd + x] = qall[(hq * total + (pos - n0) + t) * hd + x];
    uint16_t *dk = up(kh), *dv = up(vh), *dq = up(qh), *dout;
    CK(cudaMalloc(&dout, qh.size() * 2));
    mlops_fbla_config c = cfg;
    c.tokens = pos;
    if (mlops_fbla_prefill(&c, cnt, append_only ? nullptr : dq, dk, dv, &cache[0].x, append_only ? nullptr : dout, 0)) {
      fprintf(stderr, "%s\n", mlops_fbla_last_error());
      exit(1);
    }
    CK(cudaDeviceSynchronize());
    if (!append_only) {
      outs.emplace_back(qh.size());
      CK(cudaMemcpy(outs.back().data(), dout, outs.back().size() * 2, cudaMemcpyDeviceToHost));
    }
    for (void *x : {(void *)dk, (void *)dv, (void *)dq, (void *)dout}) cudaFree(x);
    pos += cnt;
  }
  // the graph way: one capture of every chunk, the buffers the ceiling's size, into cache[1]
  const int n = (int)counts.size();
  const std::vector<int> cvec = [&] { std::vector<int> v(counts); v.push_back(0); return v; }();  // the last step's count
  int *dlen, *dcount, *dcounts;
  CK(cudaMalloc(&dlen, 4)); CK(cudaMalloc(&dcount, 4)); CK(cudaMalloc(&dcounts, (n + 1) * 4));
  CK(cudaMemcpy(dlen, &n0, 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dcount, cvec.data(), 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dcounts, cvec.data(), (n + 1) * 4, cudaMemcpyHostToDevice));
  std::vector<uint16_t *> dk(n), dv(n), dq(n), dout(n);
  pos = n0;
  for (int i = 0; i < n; ++i) {
    const int cnt = counts[i];
    std::vector<uint16_t> kh(heads * max_count * hd, 0), vh(kh.size()), qh((size_t)B * QH * max_count * hd, 0);
    for (size_t h = 0; h < heads; ++h)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < hd; ++x) {
          kh[(h * max_count + t) * hd + x] = kv[(h * (n0 + total) + pos + t) * hd + x];
          vh[(h * max_count + t) * hd + x] = kv[(heads * (n0 + total) + h * (n0 + total) + pos + t) * hd + x];
        }
    for (size_t hq = 0; hq < (size_t)B * QH; ++hq)
      for (int t = 0; t < cnt; ++t)
        for (int x = 0; x < hd; ++x) qh[(hq * max_count + t) * hd + x] = qall[(hq * total + (pos - n0) + t) * hd + x];
    dk[i] = up(kh); dv[i] = up(vh); dq[i] = up(qh);
    CK(cudaMalloc(&dout[i], qh.size() * 2));
    pos += cnt;
  }
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));  // (the calls' once-per-thread setup may fall inside)
  int bad_call = 0;
  for (int i = 0; i < n; ++i) {
    bad_call |= mlops_fbla_prefill_at(&cfg, dlen, dcount, max_count, append_only ? nullptr : dq[i], dk[i], dv[i],
                                      &cache[1].x, append_only ? nullptr : dout[i], st);
    step_chunk<<<1, 32, 0, st>>>(dlen, dcount, dcounts, i);
  }
  CK(cudaStreamEndCapture(st, &graph));
  if (bad_call) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
  CK(cudaGraphInstantiate(&exec, graph, 0));
  CK(cudaGraphLaunch(exec, st));
  CK(cudaStreamSynchronize(st));
  long differ = 0;
  if (!append_only) {
    std::vector<uint16_t> all((size_t)B * QH * max_count * hd);
    for (int i = 0; i < n; ++i) {
      CK(cudaMemcpy(all.data(), dout[i], all.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t h = 0; h < (size_t)B * QH; ++h)  // the used rows within each head's ceiling-sized block
        differ += memcmp(all.data() + h * max_count * hd, outs[i].data() + h * counts[i] * hd, (size_t)counts[i] * hd * 2) != 0;
    }
  }
  long bytes_differ = 0;  // the caches after the last chunk
  {
    const auto a = gather(cache[0].cb_, heads * cg * uc, uc, heads, cg), b = gather(cache[1].cb_, heads * cg * uc, uc, heads, cg);
    const auto af = gather(cache[0].fb_, heads * cg * uf, uf, heads, cg), bf = gather(cache[1].fb_, heads * cg * uf, uf, heads, cg);
    const auto am = gather(cache[0].mb_, heads * cg * um, um, heads, cg), bm = gather(cache[1].mb_, heads * cg * um, um, heads, cg);
    std::vector<uint16_t> ae(4 * heads * G * DT), be(ae.size());
    CK(cudaMemcpy(ae.data(), cache[0].e, ae.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(be.data(), cache[1].e, be.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i) bytes_differ += a[i] != b[i];
    for (size_t i = 0; i < af.size(); ++i) bytes_differ += af[i] != bf[i];
    for (size_t i = 0; i < am.size(); ++i) bytes_differ += am[i] != bm[i];
    for (size_t i = 0; i < ae.size(); ++i) bytes_differ += ae[i] != be[i];
    if (cache[0].im) {  // the images, as the attention reads them
      const size_t slot = 34048 * H() + 128;
      const std::vector<uint8_t> ai = gather(cache[0].im, heads * cg * slot, slot, heads, cg);
      const std::vector<uint8_t> bi = gather(cache[1].im, heads * cg * slot, slot, heads, cg);
      for (size_t i = 0; i < ai.size(); ++i) bytes_differ += ai[i] != bi[i];
    }
  }
  const bool ok = differ == 0 && bytes_differ == 0;
  char dims[16] = "";
  if (hdim() != 128) snprintf(dims, sizeof dims, " D=%d", hdim());
  say("[%s] prefill_at %d+%d%s B=%d heads %d/%d tokens %d..%d, %zu chunks (max %d)%s%s: chunk outputs differing %ld, cache elements differing %ld\n",
         ok ? "PASS" : "FAIL", cb, fb, dims, B, QH, KH, n0, n0 + total, counts.size(), max_count,
         append_only ? ", append only" : "", g_strided ? " (strided)" : "", differ, bytes_differ);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(st);
  for (Cache &k : cache)
    for (void *x : {(void *)k.cb_, (void *)k.fb_, (void *)k.mb_, (void *)k.e, (void *)k.im}) cudaFree(x);
  for (int i = 0; i < n; ++i)
    for (void *x : {(void *)dk[i], (void *)dv[i], (void *)dq[i], (void *)dout[i]}) cudaFree(x);
  for (void *x : {(void *)dlen, (void *)dcount, (void *)dcounts}) cudaFree(x);
  return !ok;
}

// Device length: the same token by token two ways from the same prefilled cache -- host appends and decodes with the
// length on the host, and one CUDA graph of append_at, the length's increment and decode_at replayed per token (the
// launches do not depend on the length) -- bit for bit, outputs and caches.
__global__ void advance(int *length) { ++*length; }
static int run_device_length(int cb, int fb, int B, int QH, int KH, int n0, int steps, float tau, unsigned seed) {
  ExclusiveGpu exclusive;  // (captures a graph)
  const int cap = n0 + steps + 100;
  const size_t heads = (size_t)B * KH, cg = (cap + G - 1) / G;
  const size_t uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  const int hd = hdim();  // the rows of the library's tensors; the cache's windows have DT channels a row
  const mlops_fbla_format fmt = cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2;
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) x = f2b(sd * n01(r)); return v; };
  struct Cache { uint8_t *c, *f; uint16_t *m, *e; mlops_fbla_cache x; uint8_t *cb_, *fb_; uint16_t *mb_; } cache[2];
  for (Cache &k : cache) {
    place(std::vector<uint8_t>(heads * cg * uc, 0), uc, heads, cg, &k.cb_);
    place(std::vector<uint8_t>(heads * cg * uf, 0), uf, heads, cg, &k.fb_);
    place(std::vector<uint16_t>(heads * cg * um, 0), um, heads, cg, &k.mb_);
    k.e = up(std::vector<uint16_t>(4 * heads * G * DT, 0));
    k.x = {own(k.cb_, uc, heads), own(k.fb_, uf, heads), own(k.mb_, um, heads), k.e, k.e + heads * G * DT, k.e + 2 * heads * G * DT,
           k.e + 3 * heads * G * DT, nullptr};
  }
  mlops_fbla_config cfg{B, QH, KH, 0, 0.f, tau, fmt, cap, 0, 0};
  cfg.head_dim = hd;
  set_strides(cfg, heads);
  {  // the prompt, n0 tokens, into both
    const std::vector<uint16_t> kv = randn(2 * heads * n0 * hd, 2.f);
    uint16_t *d = up(kv);
    for (Cache &k : cache)
      if (mlops_fbla_prefill(&cfg, n0, nullptr, d, d + heads * n0 * hd, &k.x, nullptr, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    cudaFree(d);
  }
  // fixed buffers of the step: k, v [heads, hd], q [B QH, hd], the outputs, the device length, the scratches
  uint16_t *dk, *dv, *dq, *out[2];
  int *dlen;
  CK(cudaMalloc(&dk, heads * hd * 2)); CK(cudaMalloc(&dv, heads * hd * 2)); CK(cudaMalloc(&dq, (size_t)B * QH * hd * 2));
  for (auto &o : out) CK(cudaMalloc(&o, (size_t)B * QH * hd * 2));
  CK(cudaMalloc(&dlen, 4)); CK(cudaMemcpy(dlen, &n0, 4, cudaMemcpyHostToDevice));
  mlops_fbla_config lc = cfg;
  lc.tokens = cap;
  const size_t sz = mlops_fbla_decode_scratch_bytes(&lc);
  void *scratch[2];
  for (auto &x : scratch) CK(cudaMalloc(&x, sz));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));  // (the calls' once-per-thread setup may fall inside)
  int bad_call = mlops_fbla_append_at(&cfg, dlen, dk, dv, &cache[1].x, st);
  advance<<<1, 1, 0, st>>>(dlen);
  bad_call |= mlops_fbla_decode_at(&cfg, dlen, dq, &cache[1].x, out[1], scratch[1], sz, st);
  CK(cudaStreamEndCapture(st, &graph));
  if (bad_call) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
  CK(cudaGraphInstantiate(&exec, graph, 0));
  long differ = 0;
  for (int s = 0; s < steps; ++s) {
    const std::vector<uint16_t> kh = randn(heads * hd, 2.f), vh = randn(heads * hd, 2.f), qh = randn((size_t)B * QH * hd, 1.5f);
    CK(cudaMemcpy(dk, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    mlops_fbla_config c = cfg;
    c.tokens = n0 + s;
    if (mlops_fbla_prefill(&c, 1, nullptr, dk, dv, &cache[0].x, nullptr, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    c.tokens = n0 + s + 1;
    if (mlops_fbla_decode(&c, dq, &cache[0].x, out[0], scratch[0], sz, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    CK(cudaDeviceSynchronize());
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> o0((size_t)B * QH * hd), o1(o0.size());
    CK(cudaMemcpy(o0.data(), out[0], o0.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o1.data(), out[1], o1.size() * 2, cudaMemcpyDeviceToHost));
    differ += o0 != o1;
  }
  long bytes = 0;  // the caches after the last token
  {
    const auto a = gather(cache[0].cb_, heads * cg * uc, uc, heads, cg), b = gather(cache[1].cb_, heads * cg * uc, uc, heads, cg);
    const auto af = gather(cache[0].fb_, heads * cg * uf, uf, heads, cg), bf = gather(cache[1].fb_, heads * cg * uf, uf, heads, cg);
    const auto am = gather(cache[0].mb_, heads * cg * um, um, heads, cg), bm = gather(cache[1].mb_, heads * cg * um, um, heads, cg);
    std::vector<uint16_t> ae(4 * heads * G * DT), be(ae.size());
    CK(cudaMemcpy(ae.data(), cache[0].e, ae.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(be.data(), cache[1].e, be.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i) bytes += a[i] != b[i];
    for (size_t i = 0; i < af.size(); ++i) bytes += af[i] != bf[i];
    for (size_t i = 0; i < am.size(); ++i) bytes += am[i] != bm[i];
    for (size_t i = 0; i < ae.size(); ++i) bytes += ae[i] != be[i];
  }
  int length = 0;
  CK(cudaMemcpy(&length, dlen, 4, cudaMemcpyDeviceToHost));
  const bool ok = differ == 0 && bytes == 0 && length == n0 + steps;
  say("[%s] device length %d+%d%s B=%d heads %d/%d tokens %d .. %d tau %-6g%s: outputs differing %ld, cache elements differing %ld\n",
         ok ? "PASS" : "FAIL", cb, fb, hd != 128 ? (" D=" + std::to_string(hd)).c_str() : "", B, QH, KH, n0, n0 + steps, tau, g_strided ? " (strided)" : "", differ, bytes);
  cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(st);
  for (Cache &k : cache) for (void *x : {(void *)k.cb_, (void *)k.fb_, (void *)k.mb_, (void *)k.e}) cudaFree(x);
  for (void *x : {(void *)dk, (void *)dv, (void *)dq, (void *)out[0], (void *)out[1], (void *)dlen, scratch[0], scratch[1]}) cudaFree(x);
  return !ok;
}

// The fused step input (mlops_fbla_qkv_at) against its parts: q and k normalized on the host (the documented order: the lane's four squares, the xor butterfly, 1 / sqrt rounded
// to nearest), rotated by the RoPE device code itself (rope.cuh, as mlops_rope), k and v appended with append_at -- q and the cache bit for bit, token by token from n0, q / k / v
// in inferno's layout (per KV head its q heads, k, v).
__global__ void ref_rope(const uint16_t *x, uint16_t *y, const int *length, int off, const mlops_rope_detail::Freq *freq, int dt) {
  const int i = threadIdx.x, h = blockIdx.x;  // dt / 2 threads: the pair (i, i + dt / 2)
  float c, sn;
  mlops_rope_detail::angle_cos_sin(*length + off, freq[i], 1.f, c, sn);
  float y1, y2;
  auto ld = [](uint16_t v) { return __uint_as_float((uint32_t)v << 16); };
  auto st = [](float v) { return (uint16_t)(mlops_rope_detail::bf16_rne_hi(__float_as_uint(v)) >> 16); };
  mlops_rope_detail::rotate_exact(ld(x[h * dt + i]), ld(x[h * dt + i + dt / 2]), make_float4(c, sn, c, sn), y1, y2);
  y[h * dt + i] = st(y1);
  y[h * dt + i + dt / 2] = st(y2);
}
static float host_bf16r(float x) { return b2f(f2b(x)); }
// the lane's elements in the device's order: 2 l, 2 l + 1 (+ 64 j) of the first half of the head for j < H, then those of the second half (those past hd: 0)
static std::vector<uint16_t> host_norm(const uint16_t *x, const std::vector<uint16_t> &w, float eps) {
  const int hd = hdim(), M = hd / 2;
  float lanes[32];
  for (int l = 0; l < 32; ++l) {
    std::vector<float> v;
    for (int j = 0; j < H(); ++j) { const bool on = 64 * j + 2 * l < M; v.push_back(on ? b2f(x[64 * j + 2 * l]) : 0.f); v.push_back(on ? b2f(x[64 * j + 2 * l + 1]) : 0.f); }
    for (int j = 0; j < H(); ++j) { const bool on = 64 * j + 2 * l < M; v.push_back(on ? b2f(x[M + 64 * j + 2 * l]) : 0.f); v.push_back(on ? b2f(x[M + 64 * j + 2 * l + 1]) : 0.f); }
    float s = v[0] * v[0];
    for (size_t i = 1; i < v.size(); ++i) s = fmaf(v[i], v[i], s);
    lanes[l] = s;
  }
  for (int o = 16; o; o >>= 1) {
    float nx[32];
    for (int l = 0; l < 32; ++l) nx[l] = lanes[l] + lanes[l ^ o];
    memcpy(lanes, nx, sizeof nx);
  }
  const float r = (float)(1.0 / sqrt((double)(lanes[0] * (1.f / (float)hd) + eps)));
  std::vector<uint16_t> y(hd);
  for (int e = 0; e < hd; ++e) y[e] = f2b(host_bf16r(b2f(x[e]) * r) * b2f(w[e]));
  return y;
}
static int run_qkv(int cb, int fb, int B, int QH, int KH, int n0, int steps, bool norm, unsigned seed) {
  const int cap = n0 + steps + 100, qg = QH / KH;
  const size_t heads = (size_t)B * KH, cg = (cap + G - 1) / G, row = (size_t)KH * (qg + 2) * hdim();
  const size_t uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) x = f2b(sd * n01(r)); return v; };
  const float eps = 1e-6f;
  const std::vector<uint16_t> qw = randn(hdim(), 0.5f), kw = randn(hdim(), 0.5f);
  std::vector<float> freq(4 * (hdim() / 2));
  for (int i = 0; i < hdim() / 2; ++i) {  // mlops_rope_freq of theta 1e6
    const double f = pow(1e6, -2.0 * i / hdim()) / (2 * M_PI), g = fmod(65536.0 * f, 1.0);
    freq[4 * i] = (float)f; freq[4 * i + 1] = (float)(f - (float)f);
    freq[4 * i + 2] = (float)g; freq[4 * i + 3] = (float)(g - (float)g);
  }
  struct Cache { uint16_t *e; mlops_fbla_cache x; uint8_t *cb_, *fb_; uint16_t *mb_; } cache[2];
  for (Cache &k : cache) {
    place(std::vector<uint8_t>(heads * cg * uc, 0), uc, heads, cg, &k.cb_);
    place(std::vector<uint8_t>(heads * cg * uf, 0), uf, heads, cg, &k.fb_);
    place(std::vector<uint16_t>(heads * cg * um, 0), um, heads, cg, &k.mb_);
    k.e = up(std::vector<uint16_t>(4 * heads * G * DT, 0));
    k.x = {own(k.cb_, uc, heads), own(k.fb_, uf, heads), own(k.mb_, um, heads), k.e, k.e + heads * G * DT, k.e + 2 * heads * G * DT,
           k.e + 3 * heads * G * DT, nullptr};
  }
  mlops_fbla_config cfg{B, QH, KH, 0, 0.f, 0.f, cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2, cap, 0, 0};
  cfg.head_dim = hdim();
  set_strides(cfg, heads);
  if (n0) {
    const std::vector<uint16_t> kv = randn(2 * heads * n0 * hdim(), 2.f);
    uint16_t *d = up(kv);
    for (Cache &k : cache)
      if (mlops_fbla_prefill(&cfg, n0, nullptr, d, d + heads * n0 * hdim(), &k.x, nullptr, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    cudaFree(d);
  }
  uint16_t *dqkv, *dqn, *dkn, *dv, *dqr, *dkr, *dqo, *dqw = up(qw), *dkw = up(kw);
  float *dfreq = up(freq);
  int *len[2];
  CK(cudaMalloc(&dqkv, B * row * 2)); CK(cudaMalloc(&dqn, (size_t)B * QH * hdim() * 2)); CK(cudaMalloc(&dkn, heads * hdim() * 2));
  CK(cudaMalloc(&dv, heads * hdim() * 2)); CK(cudaMalloc(&dqr, (size_t)B * QH * hdim() * 2)); CK(cudaMalloc(&dkr, heads * hdim() * 2));
  CK(cudaMalloc(&dqo, (size_t)B * QH * hdim() * 2));
  for (auto &l : len) { CK(cudaMalloc(&l, 4)); CK(cudaMemcpy(l, &n0, 4, cudaMemcpyHostToDevice)); }
  const mlops_fbla_token tok{dqkv, dqkv + qg * hdim(), dqkv + (qg + 1) * hdim(), (int64_t)row, (int64_t)(qg + 2) * hdim(), (int64_t)(qg + 2) * hdim(),
                             norm ? dqw : nullptr, norm ? dkw : nullptr, eps, dfreq, 0.f, dqo};
  long qdiff = 0;
  for (int s = 0; s < steps; ++s) {
    const std::vector<uint16_t> h = randn(B * row, 2.f);
    std::vector<uint16_t> qn((size_t)B * QH * hdim()), kn(heads * hdim()), vv(heads * hdim());
    for (int b = 0; b < B; ++b)
      for (int g = 0; g < KH; ++g) {
        const uint16_t *grp = h.data() + b * row + (size_t)g * (qg + 2) * hdim();
        for (int j = 0; j < qg + 2; ++j) {
          std::vector<uint16_t> y(grp + j * hdim(), grp + (j + 1) * hdim());
          if (norm && j <= qg) y = host_norm(grp + j * hdim(), j < qg ? qw : kw, eps);
          uint16_t *to = j < qg ? &qn[(((size_t)b * QH) + g * qg + j) * hdim()] : j == qg ? &kn[((size_t)b * KH + g) * hdim()] : &vv[((size_t)b * KH + g) * hdim()];
          std::copy(y.begin(), y.end(), to);
        }
      }
    CK(cudaMemcpy(dqkv, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqn, qn.data(), qn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkn, kn.data(), kn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, vv.data(), vv.size() * 2, cudaMemcpyHostToDevice));
    // the parts: RoPE of the normalized q and k, k / v appended
    const auto *fr = reinterpret_cast<const mlops_rope_detail::Freq *>(dfreq);
    ref_rope<<<B * QH, hdim() / 2>>>(dqn, dqr, len[0], 0, fr, hdim());
    ref_rope<<<(int)heads, hdim() / 2>>>(dkn, dkr, len[0], 0, fr, hdim());
    if (mlops_fbla_append_at(&cfg, len[0], dkr, dv, &cache[0].x, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    advance<<<1, 1>>>(len[0]);
    // fused
    if (mlops_fbla_qkv_at(&cfg, len[1], &tok, &cache[1].x, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    advance<<<1, 1>>>(len[1]);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> a(qn.size()), b(qn.size());
    CK(cudaMemcpy(a.data(), dqr, a.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), dqo, b.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i) qdiff += a[i] != b[i];
  }
  long bytes = 0;
  {
    const auto a = gather(cache[0].cb_, heads * cg * uc, uc, heads, cg), b = gather(cache[1].cb_, heads * cg * uc, uc, heads, cg);
    const auto af = gather(cache[0].fb_, heads * cg * uf, uf, heads, cg), bf = gather(cache[1].fb_, heads * cg * uf, uf, heads, cg);
    const auto am = gather(cache[0].mb_, heads * cg * um, um, heads, cg), bm = gather(cache[1].mb_, heads * cg * um, um, heads, cg);
    std::vector<uint16_t> ae(4 * heads * G * DT), be(ae.size());
    CK(cudaMemcpy(ae.data(), cache[0].e, ae.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(be.data(), cache[1].e, be.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i) bytes += a[i] != b[i];
    for (size_t i = 0; i < af.size(); ++i) bytes += af[i] != bf[i];
    for (size_t i = 0; i < am.size(); ++i) bytes += am[i] != bm[i];
    for (size_t i = 0; i < ae.size(); ++i) bytes += ae[i] != be[i];
  }
  const bool ok = qdiff == 0 && bytes == 0;
  char dims[16] = "";
  if (hdim() != 128) snprintf(dims, sizeof dims, " D=%d", hdim());
  say("[%s] qkv_at %d+%d%s B=%d heads %d/%d tokens %d .. %d %s%s: q differing %ld, cache elements differing %ld\n", ok ? "PASS" : "FAIL",
         cb, fb, dims, B, QH, KH, n0, n0 + steps, norm ? "q/k norm" : "no norm", g_strided ? " (strided)" : "", qdiff, bytes);
  for (Cache &k : cache) for (void *x : {(void *)k.cb_, (void *)k.fb_, (void *)k.mb_, (void *)k.e}) cudaFree(x);
  for (void *x : {(void *)dqkv, (void *)dqn, (void *)dkn, (void *)dv, (void *)dqr, (void *)dkr, (void *)dqo, (void *)dqw, (void *)dkw,
                  (void *)dfreq, (void *)len[0], (void *)len[1]})
    cudaFree(x);
  return !ok;
}

// The prefill's output in token-major rows [position][q_heads * 128] (out_head_stride 128, out_token_stride q_heads * 128) against
// the default [q_heads][position][128]: the same values, by mlops_fbla_prefill and by mlops_fbla_prefill_at (count < max_count),
// the items' write ranges inside the array.
static int run_out_layout(int cb, int fb, int QH, int KH, int n0, int count, int max_count, unsigned seed) {
  const int cap = n0 + max_count + 1, hd = hdim();  // hd: the rows of the library's tensors; the cache's windows have DT channels a row
  const size_t heads = KH, cg = (cap + G - 1) / G;
  const size_t uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  const mlops_fbla_format fmt = cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2;
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) x = f2b(sd * n01(r)); return v; };
  struct Cache { uint16_t *e; mlops_fbla_cache x; uint8_t *cb_, *fb_, *im = nullptr; uint16_t *mb_; } cache[2];
  mlops_fbla_config one{1, 1, 1, 0, 0.f, 0.f, fmt, G};
  one.head_dim = DT;  // (the build)
  const size_t slot = mlops_fbla_images_bytes(&one);
  for (Cache &k : cache) {
    place(std::vector<uint8_t>(heads * cg * uc, 0), uc, heads, cg, &k.cb_);
    place(std::vector<uint8_t>(heads * cg * uf, 0), uf, heads, cg, &k.fb_);
    place(std::vector<uint16_t>(heads * cg * um, 0), um, heads, cg, &k.mb_);
    k.e = up(std::vector<uint16_t>(4 * heads * G * DT, 0));
    k.x = {own(k.cb_, uc, heads), own(k.fb_, uf, heads), own(k.mb_, um, heads), k.e, k.e + heads * G * DT, k.e + 2 * heads * G * DT,
           k.e + 3 * heads * G * DT, nullptr};
    if (slot) {
      place(std::vector<uint8_t>(heads * cg * slot, 0), slot, heads, cg, &k.im);
      k.x.tc_images = own(k.im, slot, heads);
    }
  }
  mlops_fbla_config cfg{1, QH, KH, 0, 0.f, 0.f, fmt, cap};
  cfg.head_dim = hd;
  set_strides(cfg, heads);
  const std::vector<uint16_t> pk = randn(2 * heads * n0 * hd, 2.f), pq = randn((size_t)QH * n0 * hd, 1.5f);
  uint16_t *dpk = up(pk), *dpq = up(pq), *dpo;
  CK(cudaMalloc(&dpo, pq.size() * 2 + 16));
  if (n0)
    for (Cache &k : cache)
      if (mlops_fbla_prefill(&cfg, n0, dpq, dpk, dpk + heads * n0 * hd, &k.x, dpo, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
  const std::vector<uint16_t> kc = randn(2 * heads * max_count * hd, 2.f), qc = randn((size_t)QH * max_count * hd, 1.5f);
  uint16_t *dk = up(kc), *dv = dk + heads * max_count * hd, *dq = up(qc);
  const size_t qn = (size_t)QH * max_count * hd;
  uint16_t *o_head = up(std::vector<uint16_t>(qn, 0xA5A5)), *o_tok = up(std::vector<uint16_t>(qn, 0xA5A5));
  int *len, *cnt;
  CK(cudaMalloc(&len, 4)); CK(cudaMemcpy(len, &n0, 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&cnt, 4)); CK(cudaMemcpy(cnt, &count, 4, cudaMemcpyHostToDevice));
  mlops_fbla_config c0 = cfg, c1 = cfg;
  c0.tokens = c1.tokens = 0;
  c1.out_head_stride = hd;
  c1.out_token_stride = (int64_t)QH * hd;
  if (mlops_fbla_prefill_at(&c0, len, cnt, max_count, dq, dk, dv, &cache[0].x, o_head, 0) ||
      mlops_fbla_prefill_at(&c1, len, cnt, max_count, dq, dk, dv, &cache[1].x, o_tok, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> a(qn), b(qn);
  CK(cudaMemcpy(a.data(), o_head, qn * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), o_tok, qn * 2, cudaMemcpyDeviceToHost));
  long diff = 0, untouched = 0;
  for (int h = 0; h < QH; ++h)
    for (int i = 0; i < max_count; ++i)
      for (int e = 0; e < hd; ++e) {
        const uint16_t x = a[((size_t)h * max_count + i) * hd + e], y = b[(size_t)i * QH * hd + (size_t)h * hd + e];
        if (i < count) diff += x != y;
        else untouched += (x != 0xA5A5) + (y != 0xA5A5);
      }
  // the cache: the same records
  const auto ea = gather(cache[0].cb_, heads * cg * uc, uc, heads, cg), eb = gather(cache[1].cb_, heads * cg * uc, uc, heads, cg);
  for (size_t i = 0; i < ea.size(); ++i) diff += ea[i] != eb[i];
  // the items' ranges: inside the output, covering every position of the chunk
  mlops_fbla_items pass[8];
  const int np = mlops_fbla_prefill_at_items(&c1, len, cnt, max_count, dq, dk, dv, &cache[1].x, o_tok, pass, 8);
  long bad = np <= 0;
  std::vector<char> covered(qn * 2, 0);
  for (int p = 0; p < np; ++p)
    for (int it = 0; it < pass[p].items; ++it) {
      mlops_fbla_item_range rg[64];
      const int nr = mlops_fbla_item_access(pass, np, p, it, rg, 64);
      for (int q = 0; q < nr && q < 64; ++q) {
        if (rg[q].arg != MLOPS_FBLA_ARG_OUT) continue;
        const long long end = rg[q].offset + (long long)(rg[q].rows - 1) * rg[q].stride + rg[q].bytes;
        if (!rg[q].write || rg[q].offset < 0 || end > (long long)qn * 2) { ++bad; continue; }
        for (int row = 0; row < rg[q].rows; ++row) std::fill(covered.begin() + rg[q].offset + row * rg[q].stride, covered.begin() + rg[q].offset + row * rg[q].stride + rg[q].bytes, 1);
      }
    }
  for (int i = 0; i < count; ++i)
    for (int h = 0; h < QH; ++h) bad += !covered[((size_t)i * QH + h) * hd * 2] || !covered[((size_t)i * QH + h) * hd * 2 + hd * 2 - 1];
  const bool ok = diff == 0 && untouched == 0 && bad == 0;
  say("[%s] out layout %d+%d%s heads %d/%d positions %d + %d of %d: differing %ld, past the count touched %ld, bad ranges %ld\n", ok ? "PASS" : "FAIL", cb, fb, hd != 128 ? (" D=" + std::to_string(hd)).c_str() : "", QH, KH,
         n0, count, max_count, diff, untouched, bad);
  for (Cache &k : cache) for (void *x : {(void *)k.cb_, (void *)k.fb_, (void *)k.mb_, (void *)k.e, (void *)k.im}) cudaFree(x);
  for (void *x : {(void *)dpk, (void *)dpq, (void *)dpo, (void *)dk, (void *)dq, (void *)o_head, (void *)o_tok, (void *)len, (void *)cnt}) cudaFree(x);
  return !ok;
}

// A prefill chunk's attention inputs (mlops_fbla_qkv_prefill_at) against the same parts position by position (the host norm,
// the RoPE device code at *length + n0 + i): q, k and v bit for bit for the chunk's `count` of `max_count` rows, the rest of the
// outputs untouched.
static int run_qkv_chunk(int QH, int KH, int n0, int count, int max_count, bool norm, unsigned seed) {
  const int qg = QH / KH, cap = n0 + max_count + 8;
  const size_t row = (size_t)KH * (qg + 2) * hdim();
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) x = f2b(sd * n01(r)); return v; };
  const float eps = 1e-6f;
  const std::vector<uint16_t> qw = randn(hdim(), 0.5f), kw = randn(hdim(), 0.5f), h = randn(max_count * row, 2.f);
  std::vector<float> freq(4 * (hdim() / 2));
  for (int i = 0; i < hdim() / 2; ++i) {
    const double f = pow(1e6, -2.0 * i / hdim()) / (2 * M_PI), g = fmod(65536.0 * f, 1.0);
    freq[4 * i] = (float)f; freq[4 * i + 1] = (float)(f - (float)f);
    freq[4 * i + 2] = (float)g; freq[4 * i + 3] = (float)(g - (float)g);
  }
  const size_t qn = (size_t)QH * max_count * hdim(), kn = (size_t)KH * max_count * hdim();
  std::vector<uint16_t> wq(qn, 0xA5A5), wk(kn, 0xA5A5), wv(kn, 0xA5A5);  // the expected outputs, poison where untouched
  int *len, *cnt;
  CK(cudaMalloc(&len, 4)); CK(cudaMemcpy(len, &n0, 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&cnt, 4)); CK(cudaMemcpy(cnt, &count, 4, cudaMemcpyHostToDevice));
  uint16_t *dx, *dnorm, *dro;
  CK(cudaMalloc(&dnorm, (size_t)QH * hdim() * 2)); CK(cudaMalloc(&dro, (size_t)QH * hdim() * 2));
  float *dfreq = up(freq);
  const auto *fr = reinterpret_cast<const mlops_rope_detail::Freq *>(dfreq);
  for (int i = 0; i < count; ++i) {
    std::vector<uint16_t> qs((size_t)QH * hdim()), ks((size_t)KH * hdim()), vs((size_t)KH * hdim());
    for (int g = 0; g < KH; ++g) {
      const uint16_t *grp = h.data() + i * row + (size_t)g * (qg + 2) * hdim();
      for (int j = 0; j < qg + 2; ++j) {
        std::vector<uint16_t> y(grp + j * hdim(), grp + (j + 1) * hdim());
        if (norm && j <= qg) y = host_norm(grp + j * hdim(), j < qg ? qw : kw, eps);
        uint16_t *to = j < qg ? &qs[((size_t)g * qg + j) * hdim()] : j == qg ? &ks[(size_t)g * hdim()] : &vs[(size_t)g * hdim()];
        std::copy(y.begin(), y.end(), to);
      }
    }
    const auto rope = [&](const std::vector<uint16_t> &in, int heads) {
      CK(cudaMemcpy(dnorm, in.data(), in.size() * 2, cudaMemcpyHostToDevice));
      ref_rope<<<heads, hdim() / 2>>>(dnorm, dro, len, i, fr, hdim());
      std::vector<uint16_t> out(in.size());
      CK(cudaMemcpy(out.data(), dro, out.size() * 2, cudaMemcpyDeviceToHost));
      return out;
    };
    const auto qr = rope(qs, QH), kr = rope(ks, KH);
    for (int a = 0; a < QH; ++a) std::copy(&qr[(size_t)a * hdim()], &qr[(size_t)(a + 1) * hdim()], &wq[((size_t)a * max_count + i) * hdim()]);
    for (int a = 0; a < KH; ++a) {
      std::copy(&kr[(size_t)a * hdim()], &kr[(size_t)(a + 1) * hdim()], &wk[((size_t)a * max_count + i) * hdim()]);
      std::copy(&vs[(size_t)a * hdim()], &vs[(size_t)(a + 1) * hdim()], &wv[((size_t)a * max_count + i) * hdim()]);
    }
  }
  dx = up(h);
  uint16_t *dq = up(std::vector<uint16_t>(qn, 0xA5A5)), *dk = up(std::vector<uint16_t>(kn, 0xA5A5)), *dv = up(std::vector<uint16_t>(kn, 0xA5A5));
  uint16_t *dqw = up(qw), *dkw = up(kw);
  mlops_fbla_config cfg{1, QH, KH, n0, 0.f, 0.f, MLOPS_FBLA_3P3, cap, 0, 0};
  cfg.head_dim = hdim();
  const mlops_fbla_token tok{dx, dx + qg * hdim(), dx + (qg + 1) * hdim(), (int64_t)row, (int64_t)(qg + 2) * hdim(), (int64_t)(qg + 2) * hdim(),
                             norm ? dqw : nullptr, norm ? dkw : nullptr, eps, dfreq, 0.f, nullptr};
  cfg.tokens = 0;  // positions *length + 0 + i: n0 lives in *length
  const mlops_fbla_status st = mlops_fbla_qkv_prefill_at(&cfg, len, cnt, max_count, &tok, dq, dk, dv, 0);
  if (st) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
  CK(cudaDeviceSynchronize());
  long diff = 0;
  const auto cmp = [&](const uint16_t *d, const std::vector<uint16_t> &want) {
    std::vector<uint16_t> got(want.size());
    CK(cudaMemcpy(got.data(), d, got.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) diff += got[i] != want[i];
  };
  cmp(dq, wq); cmp(dk, wk); cmp(dv, wv);
  // the items describe the same pass: ranges that cover what it wrote, inside their arguments
  mlops_fbla_items pass[2];
  const int np = mlops_fbla_qkv_prefill_at_items(&cfg, len, cnt, max_count, &tok, dq, dk, dv, pass, 2);
  long bad_ranges = np != 1;
  for (int it = 0; np == 1 && it < pass[0].items; ++it) {
    mlops_fbla_item_range rg[16];
    const int nr = mlops_fbla_item_access(pass, 1, 0, it, rg, 16);
    bad_ranges += nr <= 0 || nr > 16;
    for (int q = 0; q < nr && q < 16; ++q) {
      const long long end = rg[q].offset + (long long)(rg[q].rows - 1) * rg[q].stride + rg[q].bytes;
      const long long size = rg[q].arg == MLOPS_FBLA_ARG_Q ? (long long)qn * 2 : rg[q].arg == MLOPS_FBLA_ARG_K || rg[q].arg == MLOPS_FBLA_ARG_V ? (long long)kn * 2
                           : rg[q].arg == MLOPS_FBLA_ARG_TQ || rg[q].arg == MLOPS_FBLA_ARG_TK || rg[q].arg == MLOPS_FBLA_ARG_TV ? (long long)max_count * row * 2
                           : 1ll << 40;
      bad_ranges += rg[q].offset < 0 || end > size;
    }
  }
  const bool ok = diff == 0 && bad_ranges == 0;
  char dims[16] = "";
  if (hdim() != 128) snprintf(dims, sizeof dims, " D=%d", hdim());
  say("[%s] qkv_prefill_at%s heads %d/%d positions %d + %d of %d %s: elements differing %ld, bad ranges %ld\n", ok ? "PASS" : "FAIL", dims, QH, KH, n0, count, max_count,
         norm ? "q/k norm" : "no norm", diff, bad_ranges);
  for (void *x : {(void *)len, (void *)cnt, (void *)dnorm, (void *)dro, (void *)dfreq, (void *)dx, (void *)dq, (void *)dk, (void *)dv, (void *)dqw, (void *)dkw})
    cudaFree(x);
  return !ok;
}

// Every case is a job on a pool of threads (the host models dominate); a job's flags (strided units, images) are its own.
// Batch rows of different lengths (cfg.length_stride = 1): the step (qkv_at or append_at, then decode_at) over the batch against
//  - each row run alone (batch 1, its own cache, the row's length): q and the caches bit for bit, the attention output within the regrouping of its sums (the decode's
//    CTAs per KV head follow from the batch: the wave is filled by batch * kv_heads heads, so the alone row sums in another order): relative to the row's norm;
//  - each row run in a batch of B copies of itself (the same lengths in every row, so the same CTAs per head and the same order of every sum): bit for bit, outputs, q and
//    caches -- what a row gets does not depend on the other rows' lengths.
__global__ void advance_rows(int *length, int n) { if (threadIdx.x < n) ++length[threadIdx.x]; }

static int run_batch_lengths(int cb, int fb, int QH, int KH, std::vector<int> n0s, int steps, bool via_qkv, unsigned seed) {
  ExclusiveGpu exclusive;  // (the calls' once-per-thread setup)
  const int hd = hdim(), B = (int)n0s.size(), cap = *std::max_element(n0s.begin(), n0s.end()) + steps + 100, qg = QH / KH;
  const size_t heads = (size_t)B * KH, cg = (cap + G - 1) / G, row = (size_t)KH * (qg + 2) * hd, uc = 8u * H() * 2 * cb * 256, uf = 8u * H() * 2 * fb * 256, um = 512 * H();
  const mlops_fbla_format fmt = cb == 3 ? MLOPS_FBLA_3P3 : MLOPS_FBLA_4P2;
  std::mt19937 r(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  float vmax = 0.f;  // the largest |value| of the case's inputs: a bound of |V|, and the attention output is a convex combination of V
  auto randn = [&](size_t n, float sd) { std::vector<uint16_t> v(n); for (auto &x : v) { x = f2b(sd * n01(r)); vmax = std::max(vmax, fabsf(b2f(x))); } return v; };
  auto zeros = [&](size_t bytes) { void *p; CK(cudaMalloc(&p, bytes)); CK(cudaMemset(p, 0, bytes)); return p; };
  // a cache of `h` KV heads; rows of the batched one are views at KV head b * KH
  struct Store { uint8_t *c, *f; uint16_t *m, *e; size_t h; };
  auto make = [&](size_t h) { return Store{(uint8_t *)zeros(h * cg * uc), (uint8_t *)zeros(h * cg * uf), (uint16_t *)zeros(h * cg * 2 * um), (uint16_t *)zeros(4 * h * G * DT * 2), h}; };
  auto view = [&](const Store &s, size_t b) {
    const size_t h0 = b * KH, plane = s.h * G * DT;
    return mlops_fbla_cache{s.c + h0 * cg * uc, s.f + h0 * cg * uf, s.m + h0 * cg * um, s.e + h0 * G * DT, s.e + plane + h0 * G * DT,
                            s.e + 2 * plane + h0 * G * DT, s.e + 3 * plane + h0 * G * DT, nullptr};
  };
  const Store whole = make(heads);
  std::vector<Store> alone, copies;  // alone[b]: row b by itself; copies[b]: a batch of B rows, each row b's
  for (int b = 0; b < B; ++b) { alone.push_back(make(KH)); copies.push_back(make(heads)); }
  mlops_fbla_config one{1, QH, KH, 0, 0.f, 1e-3f, fmt, cap, 0, 0}, all{B, QH, KH, 0, 0.f, 1e-3f, fmt, cap, 0, 0};
  one.head_dim = all.head_dim = hd;
  all.length_stride = 1;
  for (int b = 0; b < B; ++b) {  // each row's prompt, the same in all of them
    if (!n0s[b]) continue;
    const std::vector<uint16_t> kv = randn(2 * (size_t)KH * n0s[b] * hd, 2.f);
    uint16_t *d = up(kv);
    mlops_fbla_config c = one;
    std::vector<mlops_fbla_cache> targets = {view(whole, b), view(alone[b], 0)};
    for (int x = 0; x < B; ++x) targets.push_back(view(copies[b], x));
    for (mlops_fbla_cache &t : targets)
      if (mlops_fbla_prefill(&c, n0s[b], nullptr, d, d + (size_t)KH * n0s[b] * hd, &t, nullptr, 0)) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); }
    CK(cudaDeviceSynchronize());
    cudaFree(d);
  }
  std::vector<float> freq(4 * (hd / 2));
  for (int i = 0; i < hd / 2; ++i) {  // mlops_rope_freq of theta 1e6
    const double f = pow(1e6, -2.0 * i / hd) / (2 * M_PI), g = fmod(65536.0 * f, 1.0);
    freq[4 * i] = (float)f; freq[4 * i + 1] = (float)(f - (float)f);
    freq[4 * i + 2] = (float)g; freq[4 * i + 3] = (float)(g - (float)g);
  }
  float *dfreq = up(freq);
  uint16_t *dqw = up(randn(hd, 0.5f)), *dkw = up(randn(hd, 0.5f)), *dqkv, *dk, *dv, *dq, *dqo, *dout;
  CK(cudaMalloc(&dqkv, B * row * 2)); CK(cudaMalloc(&dk, heads * hd * 2)); CK(cudaMalloc(&dv, heads * hd * 2));
  CK(cudaMalloc(&dq, (size_t)B * QH * hd * 2)); CK(cudaMalloc(&dqo, (size_t)B * QH * hd * 2)); CK(cudaMalloc(&dout, (size_t)B * QH * hd * 2));
  uint16_t *rqo = (uint16_t *)zeros((size_t)B * QH * hd * 2), *rout = (uint16_t *)zeros((size_t)B * QH * hd * 2);
  // the copies' inputs and outputs: copy b is a batch of B rows, each row b's
  std::vector<uint16_t *> cqkv(B), ck(B), cv(B), cq(B), cqo(B), cout(B);
  std::vector<int *> clen(B);
  for (int b = 0; b < B; ++b) {
    CK(cudaMalloc(&cqkv[b], B * row * 2)); CK(cudaMalloc(&ck[b], heads * hd * 2)); CK(cudaMalloc(&cv[b], heads * hd * 2));
    CK(cudaMalloc(&cq[b], (size_t)B * QH * hd * 2)); cqo[b] = (uint16_t *)zeros((size_t)B * QH * hd * 2); cout[b] = (uint16_t *)zeros((size_t)B * QH * hd * 2);
    clen[b] = up(std::vector<int>(B, n0s[b]));
  }
  int *dlen = up(n0s), *rlen = up(n0s);  // the batch's lengths; the rows' own, in the same array (row b at b)
  mlops_fbla_config lc = all, rc = one;
  lc.tokens = rc.tokens = cap;
  const size_t sz = mlops_fbla_decode_scratch_bytes(&lc), rsz = mlops_fbla_decode_scratch_bytes(&rc);
  void *scratch, *rscratch;
  CK(cudaMalloc(&scratch, sz)); CK(cudaMalloc(&rscratch, rsz));
  CK(cudaMemset(scratch, 0xFF, sz)); CK(cudaMemset(rscratch, 0xFF, rsz));  // (no initial contents required)
  mlops_fbla_cache wc = view(whole, 0);
  const mlops_fbla_token tok{dqkv, dqkv + qg * hd, dqkv + (qg + 1) * hd, (int64_t)row, (int64_t)(qg + 2) * hd, (int64_t)(qg + 2) * hd, dqw, dkw, 1e-6f, dfreq, 0.f, dqo};
  long differ = 0, copies_differ = 0;
  const double sqrt_n = sqrt((double)(*std::max_element(n0s.begin(), n0s.end()) + steps));  // (the longest sum)
  double worst_share = 0;  // the largest distance from the row alone, as a share of what the noise allows
  auto fail_if = [&](int status) { if (status) { fprintf(stderr, "%s\n", mlops_fbla_last_error()); exit(1); } };
  auto host16 = [&](const uint16_t *p, size_t n) { std::vector<uint16_t> v(n); CK(cudaMemcpy(v.data(), p, n * 2, cudaMemcpyDeviceToHost)); return v; };
  for (int s = 0; s < steps; ++s) {
    const std::vector<uint16_t> h = randn(B * row, 2.f), kh = randn(heads * hd, 2.f), vh = randn(heads * hd, 2.f), qh = randn((size_t)B * QH * hd, 1.5f);
    CK(cudaMemcpy(dqkv, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice));
    const double atol = 1.05 * sqrt(2.0) * ldexp(1.0, -24) * sqrt_n * vmax;  // (the inputs of this step are drawn: vmax holds them and the earlier ones)
    mlops_fbla_config step = all, rstep = one, dec = all, rdec = one;
    dec.tokens = rdec.tokens = 1;  // *length does not yet count the appended token
    if (via_qkv) fail_if(mlops_fbla_qkv_at(&step, dlen, &tok, &wc, 0));
    else fail_if(mlops_fbla_append_at(&step, dlen, dk, dv, &wc, 0));
    fail_if(mlops_fbla_decode_at(&dec, dlen, via_qkv ? dqo : dq, &wc, dout, scratch, sz, 0));
    for (int b = 0; b < B; ++b) {
      mlops_fbla_cache a = view(alone[b], 0);
      const mlops_fbla_token t1{dqkv + b * row, dqkv + b * row + qg * hd, dqkv + b * row + (qg + 1) * hd, (int64_t)row, (int64_t)(qg + 2) * hd, (int64_t)(qg + 2) * hd,
                                dqw, dkw, 1e-6f, dfreq, 0.f, rqo + (size_t)b * QH * hd};
      if (via_qkv) fail_if(mlops_fbla_qkv_at(&rstep, rlen + b, &t1, &a, 0));
      else fail_if(mlops_fbla_append_at(&rstep, rlen + b, dk + (size_t)b * KH * hd, dv + (size_t)b * KH * hd, &a, 0));
      fail_if(mlops_fbla_decode_at(&rdec, rlen + b, via_qkv ? rqo + (size_t)b * QH * hd : dq + (size_t)b * QH * hd, &a, rout + (size_t)b * QH * hd, rscratch, rsz, 0));
      // the batch of copies of row b: its inputs in every row
      std::vector<uint16_t> uh(B * row), uk(heads * hd), uv(heads * hd), uq((size_t)B * QH * hd);
      for (int x = 0; x < B; ++x) {
        std::copy_n(h.begin() + b * row, row, uh.begin() + x * row);
        std::copy_n(kh.begin() + (size_t)b * KH * hd, (size_t)KH * hd, uk.begin() + (size_t)x * KH * hd);
        std::copy_n(vh.begin() + (size_t)b * KH * hd, (size_t)KH * hd, uv.begin() + (size_t)x * KH * hd);
        std::copy_n(qh.begin() + (size_t)b * QH * hd, (size_t)QH * hd, uq.begin() + (size_t)x * QH * hd);
      }
      CK(cudaMemcpy(cqkv[b], uh.data(), uh.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ck[b], uk.data(), uk.size() * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(cv[b], uv.data(), uv.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(cq[b], uq.data(), uq.size() * 2, cudaMemcpyHostToDevice));
      mlops_fbla_cache u = view(copies[b], 0);
      const mlops_fbla_token tu{cqkv[b], cqkv[b] + qg * hd, cqkv[b] + (qg + 1) * hd, (int64_t)row, (int64_t)(qg + 2) * hd, (int64_t)(qg + 2) * hd, dqw, dkw, 1e-6f, dfreq, 0.f, cqo[b]};
      if (via_qkv) fail_if(mlops_fbla_qkv_at(&step, clen[b], &tu, &u, 0));
      else fail_if(mlops_fbla_append_at(&step, clen[b], ck[b], cv[b], &u, 0));
      fail_if(mlops_fbla_decode_at(&dec, clen[b], via_qkv ? cqo[b] : cq[b], &u, cout[b], scratch, sz, 0));
      advance_rows<<<1, 32>>>(clen[b], B);
    }
    advance_rows<<<1, 32>>>(dlen, B);
    advance_rows<<<1, 32>>>(rlen, B);
    CK(cudaDeviceSynchronize());
    const size_t rn = (size_t)QH * hd;  // a row of the outputs
    const std::vector<uint16_t> o = host16(dout, B * rn), ro = host16(rout, B * rn), oq = host16(dqo, B * rn), roq = host16(rqo, B * rn);
    for (int b = 0; b < B; ++b) {
      // against the row alone: q bit for bit. The attention output cannot be: the alone row's decode splits a KV head over other CTAs (they follow from the batch), so its
      // float sums run in another order. What two orders of a sum of n products of |terms| <= A may differ by is the rounding noise of the sums, u sqrt(n) A each (u = 2^-24,
      // the random walk of n roundings; A = the largest |V|: the output is a convex combination of V), sqrt(2) of that between the two, and 5% over it; the BF16 output adds
      // the one ulp that a value on the edge of a rounding takes (2^-7 of it, at most).  An element near zero is thereby compared in the noise's units, not its own.
      for (size_t i = b * rn; i < (b + 1) * rn; ++i) {
        const double x = b2f(o[i]), y = b2f(ro[i]), allowed = ldexp(std::max(fabs(x), fabs(y)), -7) + atol;
        worst_share = std::max(worst_share, fabs(x - y) / allowed);
        if (fabs(x - y) > allowed) { say("  step %d: the attention output of row %d differs from the row alone at element %zu: %g against %g (allowed %.2e)\n", s, b, i - b * rn, x, y, allowed); ++differ; break; }
      }
      if (via_qkv && !std::equal(oq.begin() + b * rn, oq.begin() + (b + 1) * rn, roq.begin() + b * rn)) { say("  step %d: q of row %d differs from the row alone\n", s, b); ++differ; }
      // against a batch of copies of the row: every row of it, bit for bit
      const std::vector<uint16_t> uo = host16(cout[b], B * rn), uqo = host16(cqo[b], B * rn);
      for (int x = 0; x < B; ++x) {
        if (!std::equal(o.begin() + b * rn, o.begin() + (b + 1) * rn, uo.begin() + x * rn)) { say("  step %d: the attention output of row %d differs from the batch of its copies (row %d)\n", s, b, x); ++copies_differ; }
        if (via_qkv && !std::equal(oq.begin() + b * rn, oq.begin() + (b + 1) * rn, uqo.begin() + x * rn)) { say("  step %d: q of row %d differs from the batch of its copies (row %d)\n", s, b, x); ++copies_differ; }
      }
    }
  }
  long bytes = 0;  // the caches after the last token, row by row: against the row alone and against every row of its copies
  auto host = [&](const void *p, size_t n) { std::vector<uint8_t> v(n); CK(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost)); return v; };
  for (int b = 0; b < B; ++b) {
    const mlops_fbla_cache w = view(whole, b);
    std::vector<mlops_fbla_cache> refs = {view(alone[b], 0)};
    for (int x = 0; x < B; ++x) refs.push_back(view(copies[b], x));
    for (const mlops_fbla_cache &a : refs) {
      const struct { const void *x, *y; size_t n; } parts[] = {{w.coarse, a.coarse, KH * cg * uc}, {w.fine, a.fine, KH * cg * uf}, {w.meta, a.meta, KH * cg * um * 2},
          {w.exact_sink_k, a.exact_sink_k, (size_t)KH * G * DT * 2}, {w.exact_sink_v, a.exact_sink_v, (size_t)KH * G * DT * 2},
          {w.exact_open_k, a.exact_open_k, (size_t)KH * G * DT * 2}, {w.exact_open_v, a.exact_open_v, (size_t)KH * G * DT * 2}};
      for (const auto &p : parts) bytes += host(p.x, p.n) != host(p.y, p.n);
    }
  }
  std::vector<int> lens(B);
  CK(cudaMemcpy(lens.data(), dlen, B * 4, cudaMemcpyDeviceToHost));
  bool lens_ok = true;
  for (int b = 0; b < B; ++b) lens_ok &= lens[b] == n0s[b] + steps;
  const bool ok = differ == 0 && copies_differ == 0 && bytes == 0 && lens_ok;
  std::string rows;
  for (int n : n0s) rows += (rows.empty() ? "" : ",") + std::to_string(n);
  say("[%s] per-row lengths %d+%d%s B=%d heads %d/%d lengths %s + %d steps (%s): outputs differing %ld (from the batch of copies: %ld; furthest from the row alone %.2f of the noise's allowance), cache parts differing %ld\n", ok ? "PASS" : "FAIL", cb, fb,
      hd != 128 ? (" D=" + std::to_string(hd)).c_str() : "", B, QH, KH, rows.c_str(), steps, via_qkv ? "qkv_at" : "append_at", differ, copies_differ, worst_share, bytes);
  for (const Store &s : [&] { std::vector<Store> v = alone; v.insert(v.end(), copies.begin(), copies.end()); v.push_back(whole); return v; }())
    for (void *p : {(void *)s.c, (void *)s.f, (void *)s.m, (void *)s.e}) cudaFree(p);
  for (void *p : {(void *)dfreq, (void *)dqw, (void *)dkw, (void *)dqkv, (void *)dk, (void *)dv, (void *)dq, (void *)dqo, (void *)dout, (void *)rqo, (void *)rout,
                  (void *)dlen, (void *)rlen, scratch, rscratch}) cudaFree(p);
  for (int b = 0; b < B; ++b)
    for (void *p : {(void *)cqkv[b], (void *)ck[b], (void *)cv[b], (void *)cq[b], (void *)cqo[b], (void *)cout[b], (void *)clen[b]}) cudaFree(p);
  return !ok;
}

int main() {
  std::vector<std::function<int()>> jobs;
  int dim = 128, hdv = 0;  // the head dimension of the jobs added next: the build's, and the caller's rows' (0: the build's)
  const auto add = [&](std::function<int()> fn, bool strided = false, bool images = false) {
    const int d = dim, h = hdv;
    jobs.push_back([=] { g_strided = strided; g_images = images; DT = d; HD = h; const int f = fn(); HD = 0; return f; });
  };
  const bool tc = tc_prefill();
  for (int fmt = 0; fmt < 2; ++fmt) {
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    add([=] { return run_out_layout(cb, fb, 4, 2, 0, 200, 300, 21); });
    add([=] { return run_out_layout(cb, fb, 16, 8, 1000, 100, 160, 22); });
    add([=] { return run_out_layout(cb, fb, 6, 2, 129, 1, 64, 23); });
    add([=] { return run_out_layout(cb, fb, 32, 8, 300, 17, 40, 24); });
  }
  for (int fmt = 0; fmt < 2; ++fmt) {
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    for (bool qkv : {true, false}) {
      add([=] { return run_batch_lengths(cb, fb, 8, 2, {127, 255, 1000}, 6, qkv, 31); });  // GQA 4; rows closing a group at different steps
      add([=] { return run_batch_lengths(cb, fb, 2, 2, {1, 300}, 5, qkv, 32); });          // MHA
      add([=] { return run_batch_lengths(cb, fb, 16, 2, {2000, 129, 4000, 63}, 4, qkv, 33); });  // GQA 8: virtual KV heads
      add([=] { return run_batch_lengths(cb, fb, 16, 2, {2000}, 4, qkv, 34); });                  // (one row: the batched run is the row's own)
    }
  }
  for (bool norm : {true, false}) {
    add([=] { return run_qkv_chunk(2, 2, 0, 37, 40, norm, 11); });
    add([=] { return run_qkv_chunk(16, 8, 1000, 64, 64, norm, 12); });
    add([=] { return run_qkv_chunk(32, 8, 129, 1, 24, norm, 13); });
    add([=] { return run_qkv_chunk(6, 2, 4097, 9, 40, norm, 14); });
  }
  for (int fmt = 0; fmt < 2; ++fmt) {
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    add([=] { return run(cb, fb, 1, 2, 2, 384, 1e-2f, 1); });      // MHA, one closed group
    add([=] { return run(cb, fb, 1, 4, 2, 1000, 3e-3f, 2); });     // GQA 2, open group of 104 tokens
    add([=] { return run(cb, fb, 2, 8, 2, 4096, 1e-3f, 3); });     // GQA 4, batch 2
    add([=] { return run(cb, fb, 1, 16, 8, 20000, 3e-4f, 4); });   // Qwen3 geometry, long context
    add([=] { return run(cb, fb, 1, 4, 2, 2048, 0.f, 5); });       // format default tau
    add([=] { return run(cb, fb, 1, 4, 2, 2048, 1e30f, 6); });     // nothing refined
    add([=] { return run(cb, fb, 1, 4, 2, 2048, 1e-30f, 7); });    // everything refined
    add([=] { return run(cb, fb, 1, 4, 2, 3000, 1e-3f, 8, 8192); });  // a cache laid out for 8192 tokens, 3000 filled
    add([=] { return run(cb, fb, 1, 4, 2, 262144, 1e-4f, 9); });   // 256K
    add([=] { return run(cb, fb, 1, 8, 2, 2048, 1e30f, 10); });    // GQA 4, nothing refined
    add([=] { return run(cb, fb, 1, 8, 2, 2048, 1e-30f, 11); });   // GQA 4, everything refined
    add([=] { return run(cb, fb, 1, 32, 8, 20000, 3e-4f, 12); });  // GQA 4, Llama-3-8B geometry
    // ratios beyond 4: virtual KV heads of 4, 2 or 1 queries
    add([=] { return run(cb, fb, 1, 16, 2, 3000, 1e-3f, 13); });   // GQA 8 (2 x 4), Qwen3-32B / Llama-3-70B
    add([=] { return run(cb, fb, 2, 32, 2, 2048, 1e-3f, 14); });   // GQA 16 (4 x 4), batch 2
    add([=] { return run(cb, fb, 1, 10, 2, 3000, 1e-3f, 15); });   // GQA 5 (5 x 1), Qwen3-14B
    add([=] { return run(cb, fb, 1, 14, 2, 3000, 1e-3f, 16); });   // GQA 7 (7 x 1), Qwen2.5-7B
    add([=] { return run(cb, fb, 1, 12, 2, 2048, 1e-3f, 17); });   // GQA 6 (3 x 2)
    add([=] { return run(cb, fb, 1, 64, 8, 20000, 3e-4f, 18); });  // GQA 8, 8 KV heads, long context
  }
  for (int pass = 0; pass < (tc ? 4 : 2); ++pass) {  // tensor cores: without and with persistent images
    const int fmt = pass % 2, cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    const bool im = pass >= 2;
    add([=] { return run_prefill(cb, fb, 1, 2, 2, 100, 21, {100}); }, false, im);                 // inside the first group
    add([=] { return run_prefill(cb, fb, 1, 4, 2, 1000, 22, {1000}); }, false, im);               // one chunk, open group of 104
    add([=] { return run_prefill(cb, fb, 2, 8, 2, 2048, 23, {300, 212, 128, 1, 1407}); }, false, im);  // chunk edges on and off groups
    add([=] { return run_prefill(cb, fb, 1, 16, 8, 4096, 24, {1024, 1024, 2048}); }, false, im);  // Qwen3 geometry
    add([=] { return run_prefill(cb, fb, 1, 2, 2, 3000, 25, {1500, 1500}); }, false, im);         // MHA, two chunks
    add([=] { return run_prefill(cb, fb, 1, 8, 2, 3000, 26, {700, 2300}); }, false, im);          // GQA 4
    add([=] { return run_prefill(cb, fb, 1, 4, 2, 8177, 28, {6000, 2100, 77}); }, false, im);     // short chunks on a long stream (split-K)
    add([=] { return run_prefill(cb, fb, 1, 16, 2, 3000, 29, {1100, 1900}); }, false, im);         // GQA 8
    add([=] { return run_prefill(cb, fb, 1, 6, 2, 2000, 30, {700, 1300}); }, false, im);           // GQA 3 (the ratio at run time)
    add([=] { return run_prefill(cb, fb, 1, 32, 2, 1500, 31, {700, 800}); }, false, im);           // GQA 16
    add([=] { return run_prefill(cb, fb, 1, 10, 2, 2000, 32, {900, 1100}); }, false, im);          // GQA 5
    add([=] { return run_prefill(cb, fb, 1, 2, 2, 2000, 27, {1, 1, 254, 1744}, true); }, false, im);  // append only
    add([=] { return run_prefill_at(cb, fb, 1, 2, 2, 100, {100, 100}, 61); }, false, im);           // inside the first group
    add([=] { return run_prefill_at(cb, fb, 1, 4, 2, 1000, {300, 212, 128, 1, 1407}, 62); }, false, im);  // chunk edges on and off groups
    add([=] { return run_prefill_at(cb, fb, 2, 8, 2, 2048, {512, 512, 700, 330}, 63); }, false, im);     // GQA 4, batch 2, the last chunk short
    add([=] { return run_prefill_at(cb, fb, 1, 8, 2, 2048, {512, 512, 700, 330}, 68); }, false, im);    // GQA 4, batch 1
    add([=] { return run_prefill_at(cb, fb, 2, 8, 4, 2048, {512, 512, 700, 330}, 69); }, false, im);    // GQA 2, batch 2
    add([=] { return run_prefill_at(cb, fb, 1, 16, 8, 1024, {1024, 2048}, 64); }, false, im);       // Qwen3 geometry, the prompt over groups
    add([=] { return run_prefill_at(cb, fb, 1, 10, 2, 120, {100, 100}, 65); }, false, im);          // GQA 5
    add([=] { return run_prefill_at(cb, fb, 1, 2, 2, 2000, {1, 1, 254, 1744}, 66, true); }, false, im);  // append only
  }
  for (int fmt = 0; fmt < 2; ++fmt) {  // the length in device memory: across group edges, the sink's end, GQA 1 / 2 / 4;
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;  // tau as the decode cases of the same geometry (4, 3, 1)
    add([=] { return run_device_length(cb, fb, 1, 16, 8, 120, 280, 3e-4f, 41); });
    add([=] { return run_device_length(cb, fb, 2, 8, 2, 1, 300, 1e-3f, 42); });
    add([=] { return run_device_length(cb, fb, 1, 2, 2, 1000, 150, 1e-2f, 43); });
    add([=] { return run_device_length(cb, fb, 1, 16, 2, 120, 280, 1e-3f, 45); });  // GQA 8: virtual heads at the device length
    add([=] { return run_device_length(cb, fb, 1, 10, 2, 120, 150, 1e-3f, 46); });  // GQA 5
  }
  for (int fmt = 0; fmt < 2; ++fmt) {  // the fused step input: across group edges, from the sink, GQA 1 / 2 / 4, norm or not
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    add([=] { return run_qkv(cb, fb, 1, 32, 8, 120, 280, true, 51); });
    add([=] { return run_qkv(cb, fb, 2, 8, 2, 0, 300, true, 52); });
    add([=] { return run_qkv(cb, fb, 1, 2, 2, 1000, 150, false, 53); });
  }
  for (int fmt = 0; fmt < 2; ++fmt) {  // strided: the layers' groups side by side, the cache's units where the strides put them
    const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
    add([=] { return run(cb, fb, 2, 8, 2, 4096, 1e-3f, 3); }, true);
    add([=] { return run(cb, fb, 1, 16, 8, 20000, 3e-4f, 4); }, true);
    add([=] { return run(cb, fb, 1, 4, 2, 3000, 1e-3f, 8, 8192); }, true);
    for (int images = 0; images < (tc ? 2 : 1); ++images) {
      add([=] { return run_prefill(cb, fb, 2, 8, 2, 2048, 23, {300, 212, 128, 1, 1407}); }, true, images);
      add([=] { return run_prefill(cb, fb, 1, 16, 8, 4096, 24, {1024, 1024, 2048}); }, true, images);
      add([=] { return run_prefill(cb, fb, 1, 4, 2, 8177, 28, {6000, 2100, 77}); }, true, images);
    }
    add([=] { return run_prefill_at(cb, fb, 1, 4, 2, 1000, {300, 212, 128, 1, 1407}, 67); }, true);
    add([=] { return run_device_length(cb, fb, 1, 16, 8, 120, 280, 3e-4f, 44); }, true);
    add([=] { return run_qkv(cb, fb, 1, 32, 8, 120, 280, true, 54); }, true);
  }
  // The other head dimensions. A job has the build's dimension (`dim`, a multiple of 128: halves that share the softmax) and the channels of the caller's rows (`hdv`;
  // 0: the build's own, else a multiple of 8, at most 128 below the build's, the cache's channels past it 0). Three tiers: 256 and the sizes a model has (every kind of
  // case: decode over caches the host packs, in every geometry class, the prefill, the device length, the rows' lengths, the output layout, the fused step input), the rest
  // of the multiples of 8 (a cheap one of each, for the mappings that depend on the size: the lanes past the head, the last 16-channel slice of the merge, the rotation's pairs).
  const auto suite = [&](int dp, int hd, int tier) {  // tier 0: the build's own dimension, 1: a size with every kind of case, 2: the cheap sweep
    dim = dp;
    hdv = hd == dp ? 0 : hd;
    const unsigned s = 100 * (unsigned)(hd / 8);  // (seeds differ by size)
    const bool tcw = tc_prefill(dp);
    for (int fmt = 0; fmt < 2; ++fmt) {
      const int cb = fmt ? 4 : 3, fb = fmt ? 2 : 3;
      if (tier == 2) {
        add([=] { return run(cb, fb, 1, 4, 2, 1000, 3e-3f, s + 1); });                   // GQA 2, open group of 104 tokens
        add([=] { return run(cb, fb, 2, 8, 2, 2048, 1e-3f, s + 2); });                   // GQA 4, batch 2
        add([=] { return run_prefill(cb, fb, 1, 4, 2, 1000, s + 3, {1000}); });
        add([=] { return run_prefill(cb, fb, 1, 2, 2, 1000, s + 4, {1, 1, 254, 744}, true); }, false, false);  // append only
        add([=] { return run_qkv(cb, fb, 1, 8, 2, 120, 150, true, s + 5); });
        continue;
      }
      add([=] { return run(cb, fb, 1, 2, 2, 384, 1e-2f, s + 1); });      // MHA, one closed group
      add([=] { return run(cb, fb, 1, 4, 2, 1000, 3e-3f, s + 2); });     // GQA 2, open group of 104 tokens
      add([=] { return run(cb, fb, 2, 8, 2, 4096, 1e-3f, s + 3); });     // GQA 4 (2 x 2 at 256), batch 2
      add([=] { return run(cb, fb, 1, 16, 8, 20000, 3e-4f, s + 4); });   // Qwen3 geometry, long context
      add([=] { return run(cb, fb, 1, 4, 2, 2048, 0.f, s + 5); });       // format default tau
      add([=] { return run(cb, fb, 1, 4, 2, 2048, 1e30f, s + 6); });     // nothing refined
      add([=] { return run(cb, fb, 1, 4, 2, 2048, 1e-30f, s + 7); });    // everything refined
      add([=] { return run(cb, fb, 1, 4, 2, 3000, 1e-3f, s + 8, 8192); });  // a cache laid out for 8192 tokens, 3000 filled
      add([=] { return run(cb, fb, 1, 8, 2, 2048, 1e-30f, s + 9); });    // GQA 4, everything refined
      add([=] { return run(cb, fb, 1, 16, 2, 3000, 1e-3f, s + 10); });   // GQA 8
      add([=] { return run(cb, fb, 1, 10, 2, 3000, 1e-3f, s + 11); });   // GQA 5 (5 x 1)
      add([=] { return run(cb, fb, 1, 12, 2, 2048, 1e-3f, s + 12); });   // GQA 6 (3 x 2)
      add([=] { return run(cb, fb, 2, 8, 2, 4096, 1e-3f, s + 3); }, true);   // strided
      add([=] { return run(cb, fb, 1, 4, 2, 3000, 1e-3f, s + 8, 8192); }, true);
      for (int images = 0; images < (tcw ? 2 : 1); ++images) {  // the prefill (tensor cores where the card has them, with and without persistent images)
        const bool im = images;
        add([=] { return run_prefill(cb, fb, 1, 2, 2, 100, s + 21, {100}); }, false, im);                    // inside the first group
        add([=] { return run_prefill(cb, fb, 1, 4, 2, 1000, s + 22, {1000}); }, false, im);                  // one chunk, open group of 104
        add([=] { return run_prefill(cb, fb, 2, 8, 2, 2048, s + 23, {300, 212, 128, 1, 1407}); }, false, im);  // chunk edges on and off groups
        add([=] { return run_prefill(cb, fb, 1, 16, 8, 4096, s + 24, {1024, 1024, 2048}); }, false, im);    // Qwen3 geometry
        add([=] { return run_prefill(cb, fb, 1, 8, 2, 3000, s + 26, {700, 2300}); }, false, im);            // GQA 4
        add([=] { return run_prefill(cb, fb, 1, 16, 2, 3000, s + 29, {1100, 1900}); }, false, im);          // GQA 8
        add([=] { return run_prefill(cb, fb, 1, 6, 2, 2000, s + 30, {700, 1300}); }, false, im);            // GQA 3
        add([=] { return run_prefill(cb, fb, 1, 2, 2, 2000, s + 27, {1, 1, 254, 1744}, true); }, false, im);  // append only
        add([=] { return run_prefill_at(cb, fb, 1, 4, 2, 1000, {300, 212, 128, 1, 1407}, s + 62); }, false, im);  // chunk edges on and off groups
        add([=] { return run_prefill_at(cb, fb, 2, 8, 2, 2048, {512, 512, 700, 330}, s + 63); }, false, im);   // GQA 4, batch 2
        add([=] { return run_prefill_at(cb, fb, 1, 2, 2, 2000, {1, 1, 254, 1744}, s + 66, true); }, false, im);  // append only
      }
      add([=] { return run_prefill_at(cb, fb, 1, 4, 2, 1000, {300, 212, 128, 1, 1407}, s + 67); }, true);
      // the device length (decode_at, append_at in a graph), the batch rows' own lengths, the token-major output: the same as the 128-channel cases
      add([=] { return run_device_length(cb, fb, 1, 16, 8, 120, 280, 3e-4f, s + 41); });
      add([=] { return run_device_length(cb, fb, 2, 8, 2, 1, 300, 1e-3f, s + 42); });
      add([=] { return run_device_length(cb, fb, 1, 10, 2, 120, 150, 1e-3f, s + 46); });  // GQA 5
      add([=] { return run_device_length(cb, fb, 1, 16, 8, 120, 280, 3e-4f, s + 44); }, true);
      if (tier == 0) {  // (the rest of the 128-channel cases, for the build's own dimension)
        add([=] { return run_device_length(cb, fb, 1, 2, 2, 1000, 150, 1e-2f, s + 43); });
        add([=] { return run_device_length(cb, fb, 1, 16, 2, 120, 280, 1e-3f, s + 45); });  // GQA 8: virtual heads at the device length
      }
      for (bool qkv : {true, false}) {
        add([=] { return run_batch_lengths(cb, fb, 8, 2, {127, 255, 1000}, 6, qkv, s + 31); });  // GQA 4; rows closing a group at different steps
        add([=] { return run_batch_lengths(cb, fb, 16, 2, {2000, 129, 4000, 63}, 4, qkv, s + 33); });  // GQA 8: virtual KV heads
        if (tier == 0) {
          add([=] { return run_batch_lengths(cb, fb, 2, 2, {1, 300}, 5, qkv, s + 32); });          // MHA
          add([=] { return run_batch_lengths(cb, fb, 16, 2, {2000}, 4, qkv, s + 34); });           // (one row: the batched run is the row's own)
        }
      }
      add([=] { return run_out_layout(cb, fb, 4, 2, 0, 200, 300, s + 21); });
      add([=] { return run_out_layout(cb, fb, 16, 8, 1000, 100, 160, s + 22); });
      if (tier == 0) {
        add([=] { return run_out_layout(cb, fb, 6, 2, 129, 1, 64, s + 23); });
        add([=] { return run_out_layout(cb, fb, 32, 8, 300, 17, 40, s + 24); });
      }
      // the fused step input: across group edges, from the sink, GQA 1 / 2 / 4, norm or not
      add([=] { return run_qkv(cb, fb, 1, 32, 8, 120, 280, true, s + 51); });
      add([=] { return run_qkv(cb, fb, 2, 8, 2, 0, 300, true, s + 52); });
      add([=] { return run_qkv(cb, fb, 1, 2, 2, 1000, 150, false, s + 53); });
    }
    for (bool norm : {true, false}) {  // a prefill chunk's inputs
      if (tier == 2) { if (norm) add([=] { return run_qkv_chunk(6, 2, 129, 9, 40, true, s + 6); }); continue; }
      add([=] { return run_qkv_chunk(2, 2, 0, 37, 40, norm, s + 11); });
      add([=] { return run_qkv_chunk(16, 8, 1000, 64, 64, norm, s + 12); });
      add([=] { return run_qkv_chunk(6, 2, 4097, 9, 40, norm, s + 14); });
      add([=] { return run_qkv_chunk(32, 8, 129, 1, 24, norm, s + 13); });
    }
    dim = 128;
    hdv = 0;
  };
  // the dimensions of the library (the build's own: every kind of case), then the sizes a head has in the models (every kind), then every other multiple of 8
  // that a build holds
  for (const int d : {256})
    if (mlops_fbla_head_dim_supported(d)) suite(d, d, 0);
  for (const int hd : {8, 16, 32, 64, 72, 80, 96, 120, 136, 192, 248})
    if (mlops_fbla_head_dim_supported(hd)) suite(hd <= 128 ? 128 : 256, hd, 1);
  for (int hd = 8; hd < 256; hd += 8) {
    const bool listed = hd == 8 || hd == 16 || hd == 32 || hd == 64 || hd == 72 || hd == 80 || hd == 96 || hd == 120 || hd == 136 || hd == 192 || hd == 248 || hd == 128;
    if (!listed && mlops_fbla_head_dim_supported(hd)) suite(hd <= 128 ? 128 : 256, hd, 2);
  }
  std::vector<std::string> reports(jobs.size());
  std::vector<int> failed(jobs.size(), 0);
  std::vector<double> secs(jobs.size(), 0.0);
  std::atomic<size_t> next{0};
  const auto worker = [&] {
    CK(cudaFree(nullptr));
    for (size_t i; (i = next++) < jobs.size();) {
      report_sink = &reports[i];
      const auto t0 = std::chrono::steady_clock::now();
      gpu_lock.lock_shared();
      failed[i] = jobs[i]();
      gpu_lock.unlock_shared();
      secs[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      report_sink = nullptr;
    }
  };
  std::vector<std::thread> pool;
  const size_t threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), jobs.size());
  for (size_t t = 0; t < threads; ++t) pool.emplace_back(worker);
  for (std::thread &t : pool) t.join();
  int f = 0;
  for (size_t i = 0; i < jobs.size(); ++i) {
    fputs(reports[i].c_str(), stdout);
    f += failed[i];
  }
  if (getenv("MLOPS_TEST_TIMES")) {  // the slowest jobs: where the wall time goes
    std::vector<size_t> order(jobs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return secs[a] > secs[b]; });
    double total = 0;
    for (double x : secs) total += x;
    fprintf(stderr, "jobs %zu, %.1f s of work\n", jobs.size(), total);
    for (size_t k = 0; k < 10 && k < order.size(); ++k)
      fprintf(stderr, "%7.1f s  %.*s", secs[order[k]], (int)reports[order[k]].find('\n') + 1, reports[order[k]].c_str());
  }
  printf(f ? "\n%d FAILED\n" : "\nall passed\n", f);
  return f != 0;
}
