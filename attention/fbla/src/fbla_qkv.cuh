// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// The new token's attention inputs, one pass per KV head (mlops_fbla_qkv_at): q and k optionally RMS-normalized,
// then RoPE-rotated (rope.cuh); q is written for decode, k and v appended to the cache (close_group first).
#ifndef MLOPS_FBLA_QKV_CUH
#define MLOPS_FBLA_QKV_CUH

#include "fbla_prefill.cuh"
#include "../../../positional/rope/src/rope.cuh"

namespace mlops_fbla_detail {

struct QkvArgs {
  PrefillArgs p;  // the cache, the device length, n0 (the offset), count 1, hs / gs, batch and heads
  const uint16_t *q, *k, *v;
  int batch_stride, q_group_stride, kv_group_stride;  // (elements; qkv_args checks that they fit)
  const uint16_t *q_norm, *k_norm;
  float eps, att;
  const mlops_rope_detail::Freq *freq;  // DT / 2 pairs: the whole head, half split
  uint16_t *q_out;                      // [batch, q_heads, DT]
  FastDiv kv;                           // / kv_heads
};

struct QkvSmem {
  uint8_t code[2][G][D];  // close_group's
  float4 cs[DT / 2];      // the token's (cos, sin, cos, sin) of every pair
};

// One head of hd channels of a row (hd <= DT, a multiple of 8; rotate-half over the whole head: pair p = elements p, p + hd / 2): lane l holds the elements 2 l,
// 2 l + 1 (+ 64 j) of each half of the head, 2 H each, those past the head 0: y[2 j + i] is the first half's, y[2 H + 2 j + i] the second's. RMSNorm (NORM):
// s = sum of squares of the whole head (the lane's elements in order, xor butterfly 16 .. 1), r = 1 / sqrt(s / hd + eps), y = bf16(bf16(x r) w), then the
// rotation rounded once to BF16. For hd = DT = 128 these are the four elements 2 l, 2 l + 1, 64 + 2 l, 65 + 2 l.
template <bool NORM, class Pos = Grid>
__device__ __forceinline__ void norm_rope(const uint16_t *x, const uint16_t *w, float eps, const float4 *cs, int lane, int hd, uint16_t (&y)[4 * H]) {
  const int M = hd / 2;  // pairs
  float v[4 * H];
  bool on[H];  // the lane's chunk j of the first half is in the head (the second half's is then too: M is a multiple of 4)
#pragma unroll
  for (int j = 0; j < H; ++j) {
    on[j] = 64 * j + 2 * lane < M;
    const uint32_t lo = on[j] ? InputLoad<Pos>::get(reinterpret_cast<const uint32_t *>(x) + 32 * j + lane) : 0u,
                   hi = on[j] ? InputLoad<Pos>::get(reinterpret_cast<const uint32_t *>(x + M) + 32 * j + lane) : 0u;
    v[2 * j] = bf16((uint16_t)lo); v[2 * j + 1] = bf16((uint16_t)(lo >> 16));
    v[2 * H + 2 * j] = bf16((uint16_t)hi); v[2 * H + 2 * j + 1] = bf16((uint16_t)(hi >> 16));
  }
  if (NORM) {
    float s = __fmul_rn(v[0], v[0]);
#pragma unroll
    for (int i = 1; i < 4 * H; ++i) s = __fmaf_rn(v[i], v[i], s);
#pragma unroll
    for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    const float r = __frsqrt_rn(__fadd_rn(__fmul_rn(s, 1.f / (float)hd), eps));
#pragma unroll
    for (int j = 0; j < H; ++j) {
      const uint32_t wl = on[j] ? reinterpret_cast<const uint32_t *>(w)[32 * j + lane] : 0u, wh = on[j] ? reinterpret_cast<const uint32_t *>(w + M)[32 * j + lane] : 0u;
      const float wv[4] = {bf16((uint16_t)wl), bf16((uint16_t)(wl >> 16)), bf16((uint16_t)wh), bf16((uint16_t)(wh >> 16))};
      const int at[4] = {2 * j, 2 * j + 1, 2 * H + 2 * j, 2 * H + 2 * j + 1};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[at[i]] = bf16(to_bf16(__fmul_rn(bf16(to_bf16(__fmul_rn(v[at[i]], r))), wv[i])));
    }
  }
#pragma unroll
  for (int j = 0; j < H; ++j)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float y1 = 0.f, y2 = 0.f;
      if (on[j]) mlops_rope_detail::rotate_exact(v[2 * j + i], v[2 * H + 2 * j + i], cs[64 * j + 2 * lane + i], y1, y2);
      y[2 * j + i] = to_bf16(y1);
      y[2 * H + 2 * j + i] = to_bf16(y2);
    }
}

// KV head bh (batch row bh / kv_heads) of the token at position *length + n0.  Tasks: the q heads of the KV head, k,
// v -- task t on warp t mod (threads / 32).
template <int CB, int FB, bool NORM, int T, class Pos = Grid>
__device__ __forceinline__ void qkv_item(const QkvArgs &a, int bh, QkvSmem &sm) {
  const int pos = n0_of<Pos>(a.p, bh), lane = Pos::tid() & 31, warp = Pos::tid() >> 5;
  const int b = a.kv.div(bh), kh = bh - b * a.p.kv_heads, qg = a.p.qg;
  for (int i = Pos::tid(); i < a.p.hd / 2; i += T) {
    float c, s;
    mlops_rope_detail::angle_cos_sin(pos, a.freq[i], a.att, c, s);
    sm.cs[i] = make_float4(c, s, c, s);
  }
  if (pos > 0 && pos % G == 0) close_group<CB, FB, T, Pos>(a.p, pos, pos / G - 1, bh, sm.code);  // (CTA-uniform)
  __syncthreads();  // the factors; the closed group's rows read before the window is rewritten

  const size_t eh = (size_t)bh * G * DT;
  const int row = pos % G;  // in the open window (the sink too below 128)
  for (int t = warp; t < qg + 2; t += T / 32) {
    if (t < qg) {
      const int hd = a.p.hd;
      const uint16_t *x = a.q + (int64_t)b * a.batch_stride + kh * a.q_group_stride + (size_t)t * hd;
      uint16_t y[4 * H];
      norm_rope<NORM, Pos>(x, a.q_norm, a.eps, sm.cs, lane, hd, y);
      uint32_t *o = reinterpret_cast<uint32_t *>(a.q_out + ((size_t)b * a.p.q_heads + kh * qg + t) * hd);
#pragma unroll
      for (int j = 0; j < H; ++j)
        if (64 * j + 2 * lane < hd / 2) {
          o[32 * j + lane] = y[2 * j] | (uint32_t)y[2 * j + 1] << 16;
          o[hd / 4 + 32 * j + lane] = y[2 * H + 2 * j] | (uint32_t)y[2 * H + 2 * j + 1] << 16;
        }
    } else {
      const bool isk = t == qg;
      uint32_t lo[H], hi[H];
      if (isk) {
        uint16_t y[4 * H];
        norm_rope<NORM, Pos>(a.k + (int64_t)b * a.batch_stride + kh * a.kv_group_stride, a.k_norm, a.eps, sm.cs, lane, a.p.hd, y);
#pragma unroll
        for (int j = 0; j < H; ++j) {
          lo[j] = y[2 * j] | (uint32_t)y[2 * j + 1] << 16;
          hi[j] = y[2 * H + 2 * j] | (uint32_t)y[2 * H + 2 * j + 1] << 16;
        }
      } else {
        const uint32_t *x = reinterpret_cast<const uint32_t *>(a.v + (int64_t)b * a.batch_stride + kh * a.kv_group_stride);
#pragma unroll
        for (int j = 0; j < H; ++j) {
          const bool on = 64 * j + 2 * lane < a.p.hd / 2;
          lo[j] = on ? InputLoad<Pos>::get(x + 32 * j + lane) : 0u;
          hi[j] = on ? InputLoad<Pos>::get(x + a.p.hd / 4 + 32 * j + lane) : 0u;
        }
      }
      // (the windows have DT channels a row, the channels past the head stay 0)
      uint32_t *open = reinterpret_cast<uint32_t *>(const_cast<uint16_t *>(isk ? a.p.c.exact_open_k : a.p.c.exact_open_v) + eh +
                                                   (size_t)row * DT);
#pragma unroll
      for (int j = 0; j < H; ++j)
        if (64 * j + 2 * lane < a.p.hd / 2) { open[32 * j + lane] = lo[j]; open[a.p.hd / 4 + 32 * j + lane] = hi[j]; }
      if (pos < G) {
        uint32_t *sink = reinterpret_cast<uint32_t *>(const_cast<uint16_t *>(isk ? a.p.c.exact_sink_k : a.p.c.exact_sink_v) + eh +
                                                     (size_t)row * DT);
#pragma unroll
        for (int j = 0; j < H; ++j)
          if (64 * j + 2 * lane < a.p.hd / 2) { sink[32 * j + lane] = lo[j]; sink[a.p.hd / 4 + 32 * j + lane] = hi[j]; }
      }
    }
  }
  if (row == 0)  // a new group opened: its other rows cleared
    for (int e = Pos::tid(); e < 2 * (G - 1) * DT / 8; e += T) {
      const int x = e >= (G - 1) * DT / 8, r = e - x * (G - 1) * DT / 8;
      reinterpret_cast<uint4 *>(const_cast<uint16_t *>(x ? a.p.c.exact_open_v : a.p.c.exact_open_k) + eh + DT)[r] = make_uint4(0u, 0u, 0u, 0u);
    }
}

// The attention inputs of a prefill chunk (mlops_fbla_qkv_prefill_at): the projection's rows [count][row_stride], per KV head
// its q heads, k and v, become q [q_heads][count][128], k and v [kv_heads][count][128], the layout of mlops_fbla_prefill_at.
// One item per KV head and QKV_TOK positions; the position of row i is *length + n0 + i, and rows past *count are not touched.
constexpr int QKV_TOK = 8;
struct QkvChunkArgs {
  const int *length, *dcount;
  int n0, count, q_heads, kv_heads, qg, hd;  // count: the chunk's ceiling (the outputs' stride between heads); hd: the rows' channels
  const uint16_t *q, *k, *v;
  int64_t row_stride, q_group_stride, kv_group_stride;
  const uint16_t *q_norm, *k_norm;
  float eps, att;
  const mlops_rope_detail::Freq *freq;
  uint16_t *q_out, *k_out, *v_out;
};
struct QkvChunkSmem {
  float4 cs[QKV_TOK][DT / 2];  // the (cos, sin, cos, sin) of every pair of the tile's positions
};

template <bool NORM, int T, class Pos = Grid>
__device__ __forceinline__ void qkv_chunk_item(const QkvChunkArgs &a, int tile, int kh, QkvChunkSmem &sm) {
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5, base = a.length ? Pos::ro(a.length) + a.n0 : a.n0;
  const int n = a.dcount ? Pos::ro(a.dcount) : a.count, i0 = tile * QKV_TOK, rows = max(0, min(QKV_TOK, n - i0));
  const int M = a.hd / 2;  // pairs
  for (int e = Pos::tid(); e < rows * M; e += T) {
    float c, s;
    mlops_rope_detail::angle_cos_sin(base + i0 + e / M, a.freq[e % M], a.att, c, s);
    sm.cs[e / M][e % M] = make_float4(c, s, c, s);
  }
  __syncthreads();  // the factors
  // the tasks (position, q head | k | v) are independent: a warp takes every (T / 32)th, its loads overlap across tasks
  const int per = a.qg + 2;
#pragma unroll 2
  for (int task = warp; task < rows * per; task += T / 32) {
    {
      const int i = i0 + task / per, t = task % per;
      const float4 *cs = sm.cs[task / per];
      if (t < a.qg || t == a.qg) {
        const bool isq = t < a.qg;
        uint16_t y[4 * H];
        norm_rope<NORM, Pos>(isq ? a.q + i * a.row_stride + kh * a.q_group_stride + (size_t)t * a.hd : a.k + i * a.row_stride + kh * a.kv_group_stride,
                             isq ? a.q_norm : a.k_norm, a.eps, cs, lane, a.hd, y);
        uint32_t *o = reinterpret_cast<uint32_t *>(isq ? a.q_out + (((size_t)kh * a.qg + t) * a.count + i) * a.hd
                                                       : a.k_out + ((size_t)kh * a.count + i) * a.hd);
#pragma unroll
        for (int j = 0; j < H; ++j)
          if (64 * j + 2 * lane < a.hd / 2) {
            o[32 * j + lane] = y[2 * j] | (uint32_t)y[2 * j + 1] << 16;
            o[a.hd / 4 + 32 * j + lane] = y[2 * H + 2 * j] | (uint32_t)y[2 * H + 2 * j + 1] << 16;
          }
      } else {
        const uint32_t *x = reinterpret_cast<const uint32_t *>(a.v + i * a.row_stride + kh * a.kv_group_stride);
        uint32_t *o = reinterpret_cast<uint32_t *>(a.v_out + ((size_t)kh * a.count + i) * a.hd);
#pragma unroll
        for (int j = 0; j < H; ++j)
          if (64 * j + 2 * lane < a.hd / 2) {
            o[32 * j + lane] = InputLoad<Pos>::get(x + 32 * j + lane);
            o[a.hd / 4 + 32 * j + lane] = InputLoad<Pos>::get(x + a.hd / 4 + 32 * j + lane);
          }
      }
    }
  }
}

template <bool NORM>
__global__ void __launch_bounds__(2 * D) qkv_chunk_kernel(const QkvChunkArgs a) {
  __shared__ QkvChunkSmem sm;
  qkv_chunk_item<NORM, 2 * D>(a, blockIdx.x, blockIdx.y, sm);
}

template <int CB, int FB, bool NORM>
__global__ void __launch_bounds__(2 * D) qkv_kernel(const QkvArgs a) {
  __shared__ QkvSmem sm;
  qkv_item<CB, FB, NORM, 2 * D>(a, blockIdx.x, sm);
}

#ifndef __CUDACC_RTC__
template <int CB, int FB> cudaError_t launch_qkv(const QkvArgs &a, cudaStream_t stream) {
  const int heads = a.p.batch * a.p.kv_heads;
  if (a.q_norm) qkv_kernel<CB, FB, true><<<heads, 2 * D, 0, stream>>>(a);
  else qkv_kernel<CB, FB, false><<<heads, 2 * D, 0, stream>>>(a);
  return cudaGetLastError();
}

#ifdef MLOPS_FBLA_DEFINE_SHARED  // format-independent: one object
cudaError_t launch_qkv_chunk(const QkvChunkArgs &a, cudaStream_t stream) {
  const dim3 grid((a.count + QKV_TOK - 1) / QKV_TOK, a.kv_heads);
  if (a.q_norm) qkv_chunk_kernel<true><<<grid, 2 * D, 0, stream>>>(a);
  else qkv_chunk_kernel<false><<<grid, 2 * D, 0, stream>>>(a);
  return cudaGetLastError();
}
bool qkv_chunk_pass(const QkvChunkArgs &a, mlops_fbla_items &p) {
  char e[96];
  snprintf(e, sizeof e, "mlops_fbla_detail::qkv_chunk_item<%s, %d, mlops_fbla::Pos>", a.q_norm ? "true" : "false", 2 * D);
  return item_of(a.q_norm ? qkv_chunk_kernel<true> : qkv_chunk_kernel<false>, MLOPS_FBLA_ITEM_QKV_CHUNK, (a.count + QKV_TOK - 1) / QKV_TOK,
                 a.kv_heads, 1, 2 * D, (int)sizeof(QkvChunkSmem), e, a, p);
}
#endif

// (host) mlops_fbla_qkv_at as the executor's items (mlops_fbla_items.h): one item a (batch, KV head)
template <int CB, int FB>
inline int qkv_passes(const QkvArgs &a, mlops_fbla_items *p, int max) {
  if (max < 1) return -1;
  char e[96];
  snprintf(e, sizeof e, "mlops_fbla_detail::qkv_item<%d, %d, %s, %d, mlops_fbla::Pos>", CB, FB, a.q_norm ? "true" : "false",
           2 * D);
  const bool ok = item_of(a.q_norm ? qkv_kernel<CB, FB, true> : qkv_kernel<CB, FB, false>, MLOPS_FBLA_ITEM_QKV,
                          a.p.batch * a.p.kv_heads, 1, 1, 2 * D, (int)sizeof(QkvSmem), e, a, p[0]);
  return ok ? 1 : -1;
}
#endif  // !__CUDACC_RTC__

}  // namespace mlops_fbla_detail
#endif
