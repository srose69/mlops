// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// FBLA flash decoding, sm_61+: coarse, select, refine and merge launches (each kernel is described at its definition). A masked code slot is the code times 2^n
// with n fixed per accumulator, so 2^-n folds into the FP32 epilogue. Integer sums start at the bits of 1.5 * 2^23: the accumulator read as FP32 minus 1.5 * 2^23
// is the exact sum (|sum| < 2^22) without an I2F.
#ifndef MLOPS_FBLA_KERNELS_CUH
#define MLOPS_FBLA_KERNELS_CUH

#include "common.cuh"
#ifdef __CUDACC_RTC__
#include <cuda/std/cmath>
#else
#include <algorithm>
#include <cmath>
#include <cstring>
#endif

namespace mlops_fbla_detail {

// D: the width of a half of a head, the one the mappings of the kernels are made for (K: 64 channels per lane and half of the token, V: 4 channels per
// lane, 32 lanes; a record, the metadata and the query stage of 128 channels). A head of DT = MLOPS_FBLA_D channels is H = DT / D such halves that share
// the softmax: the scores of the halves add before it, its weights apply to every V half. The halves lie side by side: the record of sub-block j of half h
// is the (j H + h)-th of the group's, the group's metadata are H KiB (half h at h KiB), a BF16 row is DT channels.
constexpr int D = 128, DT = MLOPS_FBLA_D, H = DT / D, G = 128, S = 16, SBG = G / S, W = 8;
static_assert(DT % D == 0 && DT >= D, "mlops_fbla: the dimension of a build is a multiple of 128 (a head below it is a head_dim of the config: its rows have fewer channels, the cache's past it are 0)");
// (the decode kernels' per-warp slots and merge buffers grow with H: at 384 and 512 channels they pass the 48 KB of shared memory of a block on the
// architectures without larger ones; the V affine of the slots could move to registers to lift this)
static_assert(DT <= 256, "mlops_fbla: head dimensions of 128 and 256 are built (see the shared memory of SmemCoarse)");
constexpr int SLICE = 1024, MAX_SLICES = 4096;  // select pass: sub-blocks per slice; tokens <= 2^26
// CTAs per SM the decode kernels' registers are planned for: a head of one half keeps 128 registers; the codes and accumulators of each further half
// of the head need more (with 128 they spill).
constexpr int MIN_CTAS = H == 1 ? 2 : 1;
constexpr uint32_t FULL = 0xffffffffu;
constexpr uint32_t MAGIC = 0x4B400000u;         // FP32 bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.f;

__device__ __forceinline__ float ex2(float x) {  // MUFU.EX2: 2^-inf = 0
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float lg2(float x) {
  float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint32_t dp4a_su(uint32_t a, uint32_t b, uint32_t c) {  // s8 x u8
  uint32_t d; asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c) {  // u8 x u8
  uint32_t d; asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ float isum(uint32_t acc) { return __uint_as_float(acc) - MAGICF; }
__device__ __forceinline__ float max16(float x) {  // lanes l and l ^ 16 hold the same token
#pragma unroll
  for (int o = 8; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, o));
  return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, o));
  return x;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(FULL, x, o);
  return x;
}
__device__ __forceinline__ void bf16x4(uint32_t a, uint32_t b, float x[4]) {
  x[0] = __uint_as_float(a << 16); x[1] = __uint_as_float(a & 0xffff0000u);
  x[2] = __uint_as_float(b << 16); x[3] = __uint_as_float(b & 0xffff0000u);
}
// Re-read special registers: volatile, so a value derived from them is recomputed where it is used (once
// per group) instead of being kept live across the whole loop (and spilled).
__device__ __forceinline__ int tid_x() { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
__device__ __forceinline__ int ctaid_y() { int t; asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(t)); return t; }
__device__ __forceinline__ int ctaid_x() { int t; asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(t)); return t; }
// Where a work item runs: position (x, y), the x extent, tid(), and ro(p), the load of what earlier passes wrote.
// kReread: position values are re-read where used, not kept live.  Kernels use __ldg for ro; a persistent
// program supplies its own grid and an L2 ro.
struct Grid {
  template <class T> __device__ static __forceinline__ T ro(const T *p) { return __ldg(p); }
  __device__ static __forceinline__ unsigned tid() { return threadIdx.x; }  // (a persistent program's re-reads it)
  static constexpr bool kReread = false;  // the item's position kept (a persistent program's: re-read where used)
  __device__ static __forceinline__ unsigned x() { return blockIdx.x; }  // (unsigned, as blockIdx: the same arithmetic)
  __device__ static __forceinline__ unsigned y() { return blockIdx.y; }
  __device__ static __forceinline__ unsigned z() { return blockIdx.z; }
  __device__ static __forceinline__ unsigned nx() { return gridDim.x; }
  __device__ static __forceinline__ unsigned ny() { return gridDim.y; }
  __device__ static __forceinline__ unsigned nz() { return gridDim.z; }
  __device__ static __forceinline__ int x_v() { return ctaid_x(); }
  __device__ static __forceinline__ int y_v() { return ctaid_y(); }
};
// Ordinary input loads in launch kernels keep their original code generation. An executor's policy reads
// inputs produced earlier in the same launch through coherent L2, including loads the compiler could cache.
template <class Pos> struct InputLoad {
  template <class T> __device__ static __forceinline__ T get(const T *p) { return Pos::ro(p); }
};
template <> struct InputLoad<Grid> {
  template <class T> __device__ static __forceinline__ T get(const T *p) { return *p; }
};
__device__ __forceinline__ uint4 lds128v(const void *p) {  // volatile: ordered with the record loads
  uint4 v;
  asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"((uint32_t)__cvta_generic_to_shared(p)));
  return v;
}
template <class Pos> __device__ __forceinline__ uint4 ld128(const uint8_t *p) { return Pos::ro(reinterpret_cast<const uint4 *>(p)); }
// Streamed record loads, volatile: ptxas keeps them in program order with the other volatile memory
// operations (the P bytes in shared memory), so the next record's load is issued where it is written,
// right after the registers it overwrites are read, instead of being sunk to the end of the loop.
__device__ __forceinline__ uint4 ldv128(const uint8_t *p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldv64(const uint8_t *p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

// 4 channels (BF16) of the caller's row (its hd channels, the rest of the head 0) at channel ch
template <class Pos> __device__ __forceinline__ uint2 row4(const uint16_t *row, int hd, int ch) {
  return ch < hd ? Pos::ro(reinterpret_cast<const uint2 *>(row + ch)) : make_uint2(0u, 0u);
}

// ---- records (mlops_fbla.h) ---------------------------------------------------------------------
// A lane's 2 * BITS words of K or V: fixed offsets from one per-lane base, warp-wide loads of 256 or 512 bytes. V: p = record + 16 lane (128-bit words),
// p8 = record + 8 lane (3-bit low words). K by token: p = record + 16 t serves both halves' high words (+0, +256) and low words (+1024).
template <int BITS> struct Codes { uint32_t w[2 * BITS]; };
template <int BITS> __host__ __device__ constexpr int record_bytes() { return 2 * BITS * 256; }
struct Rec { const uint8_t *p, *p8; };
__device__ __forceinline__ Rec rec_at(const uint8_t *record, int lane) { return {record + 16 * lane, record + 8 * lane}; }
__device__ __forceinline__ Rec operator+(Rec r, size_t d) { return {r.p + d, r.p8 + d}; }

// K of lane (token t, half h) for the (token, half) mapping: base = record + 16 lane
template <int BITS> __device__ __forceinline__ void load_k(Codes<BITS> &c, const uint8_t *p, int lane) {
  const uint4 a = ldv128(p);
  c.w[0] = a.x; c.w[1] = a.y; c.w[2] = a.z; c.w[3] = a.w;
  if (BITS == 4) { const uint4 b = ldv128(p + 512); c.w[4] = b.x; c.w[5] = b.y; c.w[6] = b.z; c.w[7] = b.w; }
  if (BITS == 3) {  // low words of (t, h) at 1024 + 16 t + 8 h = p + 1024 - 8 h - ... relative to 16 lane
    const uint2 b = ldv64(p - 16 * lane + 1024 + 16 * (lane & 15) + 8 * (lane >> 4));
    c.w[4] = b.x; c.w[5] = b.y;
  }
}
// K of token t, both halves (coarse pass): p = record + 16 t
template <int BITS> __device__ __forceinline__ void load_k_token(Codes<BITS> (&k)[2], const uint8_t *p) {
  const uint4 a0 = ldv128(p), a1 = ldv128(p + 256);
  k[0].w[0] = a0.x; k[0].w[1] = a0.y; k[0].w[2] = a0.z; k[0].w[3] = a0.w;
  k[1].w[0] = a1.x; k[1].w[1] = a1.y; k[1].w[2] = a1.z; k[1].w[3] = a1.w;
  if (BITS == 4) {
    const uint4 b0 = ldv128(p + 512), b1 = ldv128(p + 768);
    k[0].w[4] = b0.x; k[0].w[5] = b0.y; k[0].w[6] = b0.z; k[0].w[7] = b0.w;
    k[1].w[4] = b1.x; k[1].w[5] = b1.y; k[1].w[6] = b1.z; k[1].w[7] = b1.w;
  }
  if (BITS == 3) {
    const uint4 b = ldv128(p + 1024);
    k[0].w[4] = b.x; k[0].w[5] = b.y; k[1].w[4] = b.z; k[1].w[5] = b.w;
  }
}
template <int BITS> __device__ __forceinline__ void load_v(Codes<BITS> &c, Rec r) {
  const uint4 a = ldv128(r.p + (BITS == 4 ? 1024 : 512));
  c.w[0] = a.x; c.w[1] = a.y; c.w[2] = a.z; c.w[3] = a.w;
  if (BITS == 4) { const uint4 b = ldv128(r.p + 1536); c.w[4] = b.x; c.w[5] = b.y; c.w[6] = b.z; c.w[7] = b.w; }
  if (BITS == 3) { const uint2 b = ldv64(r.p8 + 1280); c.w[4] = b.x; c.w[5] = b.y; }
}

// 3-bit slot 12 + r: two bits from W[r], one from W[4 + r / 2] (the only slots that need shifts)
__device__ __forceinline__ uint32_t split3(const Codes<3> &c, int r) {
  return ((c.w[r] >> 6) & 0x03030303u) | ((c.w[4 + (r >> 1)] >> (4 + (r & 1))) & 0x04040404u);
}

// K slot s: the four codes, times 2^n with n = 4 (4-bit, s >= 8), 3 (3-bit, 6 <= s < 12), else 0.
template <int BITS> __host__ __device__ constexpr bool k_scaled(int s) {
  return BITS == 4 ? s >= 8 : BITS == 3 ? (s >= 6 && s < 12) : false;
}
template <int BITS> __device__ __forceinline__ uint32_t k_slot(const Codes<BITS> &c, int s) {
  if constexpr (BITS == 4) return s < 8 ? c.w[s] & 0x0f0f0f0fu : c.w[s - 8] & 0xf0f0f0f0u;
  else if constexpr (BITS == 2) return (c.w[s & 3] >> (2 * (s >> 2))) & 0x03030303u;
  else return s < 6 ? c.w[s] & 0x07070707u : s < 12 ? c.w[s - 6] & 0x38383838u : split3(c, s - 12);
}
template <int BITS> __host__ __device__ constexpr float k_unscale() { return BITS == 4 ? 1.f / 16 : 1.f / 8; }

// V slot s: (channel, token quad) and the four codes, times 2^n with n fixed per channel (v_unscale).
template <int BITS> __host__ __device__ constexpr int v_channel(int s) {
  return BITS == 4 ? (s < 8 ? s % 2 : 2 + s % 2)
       : BITS == 2 ? s >> 2
       : s < 4 ? 0 : s < 6 ? 2 : s < 10 ? 1 : s < 12 ? 2 : 3;
}
template <int BITS> __host__ __device__ constexpr int v_quad(int s) {
  return BITS == 4 ? (s < 8 ? s / 2 : (s - 8) / 2)
       : BITS == 2 ? s & 3
       : s < 4 ? s : s < 6 ? s - 4 : s < 10 ? s - 6 : s < 12 ? s - 8 : s - 12;
}
template <int BITS> __device__ __forceinline__ uint32_t v_slot(const Codes<BITS> &c, int s) {
  if constexpr (BITS == 4) return s < 8 ? c.w[s] & 0x0f0f0f0fu : c.w[s - 8] & 0xf0f0f0f0u;
  else if constexpr (BITS == 2) return c.w[s & 3] & (0x03030303u << (2 * (s >> 2)));
  else return s < 6 ? c.w[s] & 0x07070707u : s < 10 ? c.w[s - 6] & 0x38383838u
            : s < 12 ? (c.w[s - 6] >> 3) & 0x07070707u : split3(c, s - 12);
}
template <int BITS> __host__ __device__ constexpr float v_unscale(int ch) {
  return BITS == 4 ? (ch < 2 ? 1.f : 1.f / 16) : BITS == 2 ? 1.f / float(1 << (2 * ch)) : ch == 1 ? 1.f / 8 : 1.f;
}

// ---- products ---------------------------------------------------------------------------------
// q-hat . codes over the lane's 64 channels, both halves added; q-hat words from the warp's stage
// ([QG][32] in shared memory: the 16 lanes of a half read the same 16 bytes, a broadcast).
template <int BITS, int QG>
__device__ __forceinline__ void qk(const uint32_t (*qs)[32], int half, const Codes<BITS> &c, float x[QG]) {
  uint32_t lo[QG], hi[QG];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) lo[qi] = hi[qi] = MAGIC;
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    uint4 q[QG];
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) q[qi] = reinterpret_cast<const uint4 *>(&qs[qi][16 * half])[v];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int s = 4 * v + e;
      const uint32_t cw = k_slot<BITS>(c, s);
#pragma unroll
      for (int qi = 0; qi < QG; ++qi) {
        const uint32_t qw = e == 0 ? q[qi].x : e == 1 ? q[qi].y : e == 2 ? q[qi].z : q[qi].w;
        if (k_scaled<BITS>(s)) hi[qi] = dp4a_su(qw, cw, hi[qi]);
        else lo[qi] = dp4a_su(qw, cw, lo[qi]);
      }
    }
  }
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    x[qi] = BITS == 2 ? isum(lo[qi]) : fmaf(isum(hi[qi]), k_unscale<BITS>(), isum(lo[qi]));
    x[qi] += __shfl_xor_sync(FULL, x[qi], 16);
  }
}

// q-hat . codes over all 128 channels of the lane's token: halves k[0], k[1] (no cross-lane sum).
template <int BITS, int QG>
__device__ __forceinline__ void qk_token(const uint32_t (*qs)[32], const Codes<BITS> (&k)[2], float x[QG]) {
  uint32_t lo[QG], hi[QG];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) lo[qi] = hi[qi] = MAGIC;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      uint4 q[QG];
#pragma unroll
      for (int qi = 0; qi < QG; ++qi) q[qi] = lds128v(&qs[qi][16 * h + 4 * v]);  // broadcast
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int s = 4 * v + e;
        const uint32_t cw = k_slot<BITS>(k[h], s);
#pragma unroll
        for (int qi = 0; qi < QG; ++qi) {
          const uint32_t qw = e == 0 ? q[qi].x : e == 1 ? q[qi].y : e == 2 ? q[qi].z : q[qi].w;
          if (k_scaled<BITS>(s)) hi[qi] = dp4a_su(qw, cw, hi[qi]);
          else lo[qi] = dp4a_su(qw, cw, lo[qi]);
        }
      }
    }
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) x[qi] = BITS == 2 ? isum(lo[qi]) : fmaf(isum(hi[qi]), k_unscale<BITS>(), isum(lo[qi]));
}

// sum_t p_t code_t of the lane's four channels (times the channel's 2^n), for every query.
template <int BITS, int QG>
__device__ __forceinline__ void pv(const uint32_t (*P)[4], const Codes<BITS> &c, float y[QG][4]) {
  uint32_t acc[QG][4];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi)
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) acc[qi][ch] = MAGIC;
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const uint32_t cw = v_slot<BITS>(c, s);
#pragma unroll
    for (int qi = 0; qi < QG; ++qi)
      acc[qi][v_channel<BITS>(s)] = dp4a_uu(P[qi][v_quad<BITS>(s)], cw, acc[qi][v_channel<BITS>(s)]);
  }
#pragma unroll
  for (int qi = 0; qi < QG; ++qi)
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) y[qi][ch] = isum(acc[qi][ch]);
}

// ---- softmax of a 16-token block --------------------------------------------------------------
// p = round(255 * 2^(s - mb)) of the lane's token (lane % 16) into the block's 16 bytes in shared memory;
// every lane then reads all 16 (one broadcast LDS.128 instead of six shuffles).
__device__ __forceinline__ void put_p(uint32_t *pb, float s, float mb, int lane) {
  const uint32_t bits = __float_as_uint(fmaf(ex2(s - mb), 255.f, MAGICF));  // low byte = round(255 p)
  asm volatile("st.volatile.shared.u8 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(pb) + (lane & 15)), "r"(bits) : "memory");
}
__device__ __forceinline__ void put_p_byte(uint32_t *pb, float s, float mb, int byte) {
  const uint32_t bits = __float_as_uint(fmaf(ex2(s - mb), 255.f, MAGICF));
  asm volatile("st.volatile.shared.u8 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(pb) + byte), "r"(bits) : "memory");
}
__device__ __forceinline__ float get_p(const uint32_t *pb, uint32_t P[4]) {
  asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(P[0]), "=r"(P[1]), "=r"(P[2]), "=r"(P[3])
               : "r"((uint32_t)__cvta_generic_to_shared(pb)) : "memory");
  uint32_t acc = MAGIC;
#pragma unroll
  for (int j = 0; j < 4; ++j) acc = dp4a_uu(P[j], 0x01010101u, acc);
  return isum(acc);  // sum p, exact
}
// FA2 online update with one 2^x: the rescale of the running sums (alpha) or the block weight (w) is 1.
__device__ __forceinline__ void online(float mb, float &m, float &alpha, float &w) {
  const float d = mb - m, e = ex2(-fabsf(d));
  const bool up = d > 0.f;
  alpha = up ? e : 1.f; w = up ? 1.f : e;
  m = fmaxf(m, mb);
}

// ---- per-group query quantization -------------------------------------------------------------
// Lane channels 4 l .. + 3: z = q step_K, q-hat = rint(z fl(127 / max|z|)), sq = max|z| sl / 127, sl = fl(scale log2 e). A coarse code c decodes to
// base + step (2^FB c + hoff): s = c0 + sq 2^FB (q-hat . c), c0 = sl q . base + sq hoff sum q-hat. The group state lives in the warp's shared slots.
// Per half of the head (index hh): the q-hat words, the V affine and the score's terms; the P bytes and the lse are the head's.
template <int QG> struct WarpSlots {
  alignas(16) uint32_t stage[H][QG][32];  // q-hat words of the group
  alignas(16) float4 vb[H][32], vs[H][32];  // the lanes' V affine of the group (coarse code -> value)
  alignas(16) uint32_t pb[QG][8];      // P bytes of the sub-block pair (16 + 16)
  alignas(16) float2 ls[QG * 8];       // the group's (m_block, sum p) per query and sub-block
};
template <int QG> struct GroupState {
  float c0[H][QG], sqc[H][QG];  // coarse score = the sum over the halves of c0 + sqc * x
  float sq[H][QG], qb[H][QG];   // full score = the sum over the halves of qb + sq * (q-hat . code) (refinement pass)
};

// km, vm: the group's K and V metadata of the lane for half hh of the head; qs: q (unscaled, DT channels), sl: fl(scale log2 e); stage, vbs, vss: the
// half's.  r = 127 / max|z| correctly
// rounded from MUFU.RCP (no IEEE-division slow path); rint(z r) is the low byte of the bits of fma(z, r, 1.5 * 2^23) (no
// F2I).  The coarse and the refinement pass both run this on the same inputs, so their q-hat agree bit for bit.
template <int CB, int FB, int QG>
__device__ __forceinline__ void setup_group(int lane, uint4 km, uint4 vm, const float (*qs)[DT], int hh, float sl, uint32_t (*stage)[32],
                                            GroupState<QG> &gs, float4 *vbs = nullptr, float4 *vss = nullptr) {
  constexpr float HOFF = .5f * ((1 << FB) - 1);
  float kb[4], ks[4];
  bf16x4(km.x, km.y, kb); bf16x4(km.z, km.w, ks);
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    const float4 q4 = reinterpret_cast<const float4 *>(qs[qi] + D * hh)[lane];
    const float qf[4] = {q4.x, q4.y, q4.z, q4.w};
    float z[4], amax = 0.f, qb = 0.f;
#pragma unroll
    for (int x = 0; x < 4; ++x) { z[x] = qf[x] * ks[x]; amax = fmaxf(amax, fabsf(z[x])); qb = fmaf(qf[x], kb[x], qb); }
    amax = warp_max(amax);
    // r = fl(127 / amax), correctly rounded (Markstein: MUFU.RCP, one reciprocal refinement, quotient and its
    // residual correction; exact for normal amax), without IEEE division's slow-path check: the q-hat codes
    // are those of the definition
    float rc;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(amax));
    rc = fmaf(fmaf(-amax, rc, 1.f), rc, rc);
    const float q0 = 127.f * rc;
    const float sq = amax * (sl * (1.f / 127.f)), r = amax > 0.f ? fmaf(fmaf(-amax, q0, 127.f), rc, q0) : 0.f;
    uint32_t bq[4];
    float qsum = 0.f;
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const float t = fmaf(z[x], r, MAGICF);  // rint(z r), one rounding; low byte = code
      bq[x] = __float_as_uint(t);
      qsum += t - MAGICF;
    }
    const uint32_t wq = prmt(prmt(bq[0], bq[1], 0x0040u), prmt(bq[2], bq[3], 0x0040u), 0x5410u);
    stage[qi][lane] = wq;
    qb = warp_sum(qb) * sl;
    gs.c0[hh][qi] = fmaf(sq * HOFF, warp_sum(qsum), qb); gs.sqc[hh][qi] = sq * (1 << FB);
    gs.sq[hh][qi] = sq; gs.qb[hh][qi] = qb;
  }
  float vb[4], vs[4];
  bf16x4(vm.x, vm.y, vb); bf16x4(vm.z, vm.w, vs);
  if (vbs) {  // coarse V value = vb * p + vs * y (vs with 2^FB and the channel's 2^-n folded in)
    vbs[lane] = make_float4(fmaf(vs[0], HOFF, vb[0]), fmaf(vs[1], HOFF, vb[1]), fmaf(vs[2], HOFF, vb[2]), fmaf(vs[3], HOFF, vb[3]));
    vss[lane] = make_float4(vs[0] * ((1 << FB) * v_unscale<CB>(0)), vs[1] * ((1 << FB) * v_unscale<CB>(1)),
                            vs[2] * ((1 << FB) * v_unscale<CB>(2)), vs[3] * ((1 << FB) * v_unscale<CB>(3)));
  }
  __syncwarp();  // the slots are read by every lane
}

// ---- BF16 groups (sink, open) -----------------------------------------------------------------
// s = sl (q . k) of the lane's token (qs: q unscaled, as the quantization takes it)
template <int QG, class Pos>
__device__ __forceinline__ void exact_scores(const uint16_t *k, int t0, int count, const float (*qs)[DT], float sl, int lane,
                                             float s[QG]) {
  const int t = lane & 15, h = lane >> 4, tok = t0 + t;
  float x[QG];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) x[qi] = 0.f;
#pragma unroll
  for (int hh = 0; hh < H; ++hh) {  // the halves of the head add into one score
    const uint4 *kp = reinterpret_cast<const uint4 *>(k + (size_t)tok * DT + D * hh + 64 * h);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const uint4 w = Pos::ro(kp + m);
      float kv[8];
      bf16x4(w.x, w.y, kv); bf16x4(w.z, w.w, kv + 4);
#pragma unroll
      for (int qi = 0; qi < QG; ++qi)
#pragma unroll
        for (int e = 0; e < 8; ++e) x[qi] = fmaf(qs[qi][D * hh + 64 * h + 8 * m + e], kv[e], x[qi]);
    }
  }
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    x[qi] += __shfl_xor_sync(FULL, x[qi], 16);
    s[qi] = tok < count ? x[qi] * sl : -INFINITY;
  }
}

template <int QG, class Pos>
__device__ __forceinline__ void exact_block(const uint16_t *ek, const uint16_t *ev, int j, int count,
                                            const float (*qs)[DT], float sl, uint32_t (*pb)[8], int lane, float m[QG],
                                            float l[QG], float o[QG][H][4]) {
  float s[QG], al[QG], w[QG];
  exact_scores<QG, Pos>(ek, j * S, count, qs, sl, lane, s);
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    const float mb = max16(s[qi]);
    online(mb, m[qi], al[qi], w[qi]);
    put_p(pb[qi], s[qi], mb, lane);
  }
  __syncwarp();
  // Query tiles of QT: each V token is loaded and widened once per tile.
  constexpr int QT = QG > 1 ? 2 : 1;
#pragma unroll
  for (int q0 = 0; q0 < QG; q0 += QT) {
    uint32_t P[QT][4];
    float sp[QT], y[QT][H][4] = {};
#pragma unroll
    for (int i = 0; i < QT; ++i) sp[i] = get_p(pb[q0 + i], P[i]);
#pragma unroll
    for (int t = 0; t < S; ++t) {
#pragma unroll
      for (int hh = 0; hh < H; ++hh) {
        float vv[4];
        const uint2 x = j * S + t < count ? Pos::ro(reinterpret_cast<const uint2 *>(ev + (size_t)(j * S + t) * DT + D * hh) + lane)
                                          : make_uint2(0u, 0u);
        bf16x4(x.x, x.y, vv);
#pragma unroll
        for (int i = 0; i < QT; ++i) {
          const float p = __uint_as_float(MAGIC | ((P[i][t >> 2] >> (8 * (t & 3))) & 255u)) - MAGICF;
#pragma unroll
          for (int c = 0; c < 4; ++c) y[i][hh][c] = fmaf(p, vv[c], y[i][hh][c]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < QT; ++i) {
      const int qi = q0 + i;
      l[qi] = fmaf(al[qi], l[qi], w[qi] * sp[i]);
#pragma unroll
      for (int hh = 0; hh < H; ++hh)
#pragma unroll
        for (int c = 0; c < 4; ++c) o[qi][hh][c] = fmaf(al[qi], o[qi][hh][c], w[qi] * y[i][hh][c]);
    }
  }
  __syncwarp();
}

// ---- coarse pass --------------------------------------------------------------------------------
// Units of a (batch, KV head): the BF16 sub-blocks (sink, open), then closed groups 1 .. groups - 2. Warp w of P W takes units w, w + P W, ...: all warps
// read one cache window and loads differ by at most one unit.
template <class Pos> __device__ __forceinline__ int units_of(const Args &a, int bh) {  // BF16 sub-blocks + closed groups of a head
  const int tokens = tokens_of<Pos>(a, bh), groups = (tokens + G - 1) / G;
  const int na = groups == 1 ? (tokens + S - 1) / S : SBG;
  const int no = groups >= 2 ? (tokens - G * (groups - 1) + S - 1) / S : 0;
  return na + no + (groups >= 3 ? groups - 2 : 0);
}

template <int QG> struct SmemCoarse {
  struct MergeStorage {
    alignas(16) float o[W][QG][DT];
    float m[W][QG], l[W][QG];
  };
  WarpSlots<QG> ws[W];
  union {
    alignas(16) float qs[W][QG][DT];  // q (unscaled), per warp
    MergeStorage merge;  // q has been consumed before the CTA reduces its output
  } u;
};

template <int QG> struct Run {  // a warp's running softmax; o: the lane's 4 channels of every half of the head
  float m[QG], l[QG], o[QG][H][4];
};

// Empty items still publish their partial: later passes and executors may read the full grid.
template <int QG, class Pos, bool Coarse>
__device__ __forceinline__ void empty_partial(const Args &a) {
  constexpr int STRIDE = DT + (Coarse ? 2 : 1);
  float *base = Coarse ? a.part : a.dpart;
  for (int i = Pos::tid(); i < QG * DT; i += 32 * W) {
    const int qi = i / DT, ch = i % DT;
    float *part = base + (((size_t)Pos::y() * QG + qi) * Pos::nx() + Pos::x()) * STRIDE;
    part[STRIDE - DT + ch] = 0.f;
    if (!ch) {
      part[0] = Coarse ? -INFINITY : 0.f;
      if constexpr (Coarse) part[1] = 0.f;
    }
  }
}

// Pair J: sub-blocks A = 2J, B = 2J + 1.  K: lane l holds token l % 16 of A (l < 16) or B, all 128 channels,
// so a score needs no cross-lane sum.  V: lane l holds channels 4 l .. + 3 of A (va) and B (vb).
// Registers just consumed are refilled from the next pair (nk, nv); (m_block, sum p) go to the warp's slots.

// The pair's records of the halves of the head h = 0 .. H - 1 are adjacent (the record of sub-block j, half h is the (j H + h)-th): kc[h], va[h], vb[h]
// are half h's codes, nk / nv the next pair's first half. A token's score is the sum over the halves.
template <int CB, int QG>
__device__ __forceinline__ void coarse_pair(Codes<CB> (&kc)[H][2], Codes<CB> (&va)[H], Codes<CB> (&vb)[H], const uint8_t *nk, Rec nv,
                                            WarpSlots<QG> &ws, const GroupState<QG> &gs, int lane, int J, Run<QG> &r) {
  constexpr int RB = record_bytes<CB>();
  const bool upper = (tid_x() & 31) >= 16;  // this lane's token is in B (re-read: not kept live)
  float x[H][QG];
#pragma unroll
  for (int hh = 0; hh < H; ++hh) qk_token<CB, QG>(ws.stage[hh], kc[hh], x[hh]);
#pragma unroll
  for (int hh = 0; hh < H; ++hh) load_k_token<CB>(kc[hh], nk + hh * RB);
  float mA[QG], mB[QG], al[QG], wA[QG], wB[QG];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    float s = fmaf(gs.sqc[0][qi], x[0][qi], gs.c0[0][qi]);
#pragma unroll
    for (int hh = 1; hh < H; ++hh) s += fmaf(gs.sqc[hh][qi], x[hh][qi], gs.c0[hh][qi]);
    const float mh = max16(s), mo = __shfl_xor_sync(FULL, mh, 16);
    mA[qi] = upper ? mo : mh; mB[qi] = upper ? mh : mo;
    const float mn = fmaxf(r.m[qi], fmaxf(mA[qi], mB[qi]));
    al[qi] = ex2(r.m[qi] - mn); wA[qi] = ex2(mA[qi] - mn); wB[qi] = ex2(mB[qi] - mn);
    r.m[qi] = mn;
    put_p_byte(ws.pb[qi], s, mh, lane);
  }
  __syncwarp();
  // P V by query pairs (QC at a time): the V codes stay, their decode repeats for QG = 4 instead of holding
  // P and y of all four queries
  constexpr int QC = QG < 2 ? QG : 2;
  float gvb[H][4], gvs[H][4];
#pragma unroll
  for (int hh = 0; hh < H; ++hh) {
    const float4 vb4 = ws.vb[hh][lane], vs4 = ws.vs[hh][lane];
    gvb[hh][0] = vb4.x; gvb[hh][1] = vb4.y; gvb[hh][2] = vb4.z; gvb[hh][3] = vb4.w;
    gvs[hh][0] = vs4.x; gvs[hh][1] = vs4.y; gvs[hh][2] = vs4.z; gvs[hh][3] = vs4.w;
  }
#pragma unroll
  for (int q0 = 0; q0 < QG; q0 += QC) {
    uint32_t PA[QC][4], PB[QC][4];
    float sA[QC], sB[QC];
#pragma unroll
    for (int j = 0; j < QC; ++j) {
      const int qi = q0 + j;
      sA[j] = get_p(ws.pb[qi], PA[j]);
      sB[j] = get_p(ws.pb[qi] + 4, PB[j]);
      if (!lane) { ws.ls[8 * qi + 2 * J] = make_float2(mA[qi], sA[j]); ws.ls[8 * qi + 2 * J + 1] = make_float2(mB[qi], sB[j]); }
    }
    float yA[H][QC][4], yB[H][QC][4];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
      pv<CB, QC>(PA, va[hh], yA[hh]);
      pv<CB, QC>(PB, vb[hh], yB[hh]);
    }
#pragma unroll
    for (int j = 0; j < QC; ++j) {
      const int qi = q0 + j;
      const float wsp = fmaf(wA[qi], sA[j], wB[qi] * sB[j]);
      r.l[qi] = fmaf(al[qi], r.l[qi], wsp);
#pragma unroll
      for (int hh = 0; hh < H; ++hh)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float t = fmaf(wA[qi], yA[hh][j][c], wB[qi] * yB[hh][j][c]);
          r.o[qi][hh][c] = fmaf(al[qi], r.o[qi][hh][c], fmaf(gvs[hh][c], t, gvb[hh][c] * wsp));
        }
    }
  }
#pragma unroll
  for (int hh = 0; hh < H; ++hh) {
    load_v<CB>(va[hh], nv + hh * RB);
    load_v<CB>(vb[hh], nv + (H + hh) * RB);
  }
  __syncwarp();  // pb is rewritten by the next pair
}

template <int CB, int FB, int QG, class Pos, bool V = false>
__device__ __forceinline__ void coarse_kernel_item(const Args &a, SmemCoarse<QG> &sm) {
  static_assert(QG <= 2, "four queries per KV head: coarse_kernel4");
  constexpr int RB = record_bytes<CB>();
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5;
  const int vh = Pos::y(), bh = V ? a.vdiv.div(vh) : vh;  // (V: the virtual head's KV head)
  const int row0_ = vh * QG, cta_ = Pos::x(), P_ = Pos::nx();
  auto row0 = [&] { return Pos::kReread ? (int)Pos::y() * QG : row0_; };  // (kReread: not kept live)
  auto cta = [&] { return Pos::kReread ? (int)Pos::x() : cta_; };
  auto P = [&] { return Pos::kReread ? (int)Pos::nx() : P_; };
  auto nw = [&] { return P() * W; };
  const int tokens = tokens_of<Pos>(a, bh), groups = (tokens + G - 1) / G;
  const int na = groups == 1 ? (tokens + S - 1) / S : SBG;          // sink sub-blocks
  const int cnt_open = groups >= 2 ? tokens - G * (groups - 1) : 0;  // open group's tokens
  const int ne = na + (cnt_open + S - 1) / S;                          // BF16 units
  const int units = ne + (groups >= 3 ? groups - 2 : 0);
  if (cta() * W >= units) {
    empty_partial<QG, Pos, true>(a);
    return;
  }
  WarpSlots<QG> &ws = sm.ws[warp];
  const float (*qs)[DT] = sm.u.qs[warp];

#pragma unroll
  for (int qi = 0; qi < QG; ++qi)  // this warp's q in shared memory
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
      const uint2 qw = row4<Pos>(a.q + (size_t)(row0() + qi) * a.hd, a.hd, D * hh + 4 * lane);
      float qf[4];
      bf16x4(qw.x, qw.y, qf);
      reinterpret_cast<float4 *>(sm.u.qs[warp][qi] + D * hh)[lane] =
          make_float4(qf[0], qf[1], qf[2], qf[3]);
    }
  __syncwarp();

  Run<QG> r;
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    r.m[qi] = -INFINITY; r.l[qi] = 0.f;
#pragma unroll
    for (int hh = 0; hh < H; ++hh)
#pragma unroll
      for (int c = 0; c < 4; ++c) r.o[qi][hh][c] = 0.f;
  }
  int u = cta() * W + warp;
  for (; u < ne; u += nw()) {
    const bool sink = u < na;
    const size_t eo = (size_t)bh * G * DT;
    exact_block<QG, Pos>((sink ? a.c.exact_sink_k : a.c.exact_open_k) + eo, (sink ? a.c.exact_sink_v : a.c.exact_open_v) + eo,
                    sink ? u : u - na, sink ? (groups == 1 ? tokens : G) : cnt_open, qs, a.scale_log2, ws.pb, lane, r.m, r.l, r.o);
  }

  if (u < units) {
    // closed groups g = 1 + u - ne, stepping by nw, as pairs of records: the cursors advance by 2 RB within a
    // group and by `step` from a group's last pair to the warp's next group; K and V of a pair have their own
    // lane bases (token-major, channel-major), every load an immediate offset from one of them
    int g = 1 + u - ne;
    // a group's records: SBG sub-blocks of H halves each (RBH bytes a sub-block); pk, pv_: the pair's first half
    constexpr int RBH = H * RB;
    const uint8_t *g0 = a.c.coarse + ((size_t)bh * a.hs + (size_t)g * a.gs) * SBG * RBH;
    const uint8_t *pk = g0 + (lane >> 4) * RBH + 16 * (lane & 15);
    Rec pv_ = rec_at(g0, lane);
    Codes<CB> kc[H][2], va[H], vb[H];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
      load_k_token<CB>(kc[hh], pk + hh * RB);
      load_v<CB>(va[hh], pv_ + hh * RB);
      load_v<CB>(vb[hh], pv_ + (H + hh) * RB);
    }
    // metadata and lse addresses are derived from g once per group (nothing but the record cursors and the
    // running softmax is carried across groups); the metadata of half hh: hh KiB into the group's
    auto meta_at = [&](int gg) {
      return reinterpret_cast<const uint8_t *>(a.c.meta) + ((size_t)(V ? a.vdiv.div(Pos::y_v()) : Pos::y_v()) * a.hs + (size_t)gg * a.gs) * (1024 * H) + 16 * (tid_x() & 31);
    };
    uint4 km[H], vm[H];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) { km[hh] = ld128<Pos>(meta_at(g) + 1024 * hh); vm[hh] = ld128<Pos>(meta_at(g) + 1024 * hh + 512); }
    GroupState<QG> gs;
    for (;;) {
#pragma unroll
      for (int hh = 0; hh < H; ++hh)
        setup_group<CB, FB, QG>(lane, km[hh], vm[hh], qs, hh, a.scale_log2, ws.stage[hh], gs, ws.vb[hh], ws.vs[hh]);
      u += nw();
      const bool more = u < units_of<Pos>(a, V ? a.vdiv.div(Pos::y()) : (int)Pos::y());  // (the head again: not kept live)
      // from the group's last pair: the warp's next group, or (after its last group) the following records,
      // which exist (at worst the open group's first two); the next group's metadata comes with them
      const size_t step = ((size_t)(more ? nw() : 1) * a.gs * SBG - (SBG - 2)) * RBH;  // from pair 3 to the next group's pair 0
      // pairs 0..2 as a loop: an unrolled group lets ptxas overlap neighbouring pairs, whose live state then
      // exceeds the register budget
#pragma unroll 1
      for (int J = 0; J < 3; ++J) {
        coarse_pair<CB, QG>(kc, va, vb, pk + 2 * RBH, pv_ + 2 * RBH, ws, gs, lane, J, r);
        pk += 2 * RBH; pv_ = pv_ + 2 * RBH;
      }
      pk += step; pv_ = pv_ + step;
      {
        const uint8_t *mn = meta_at(more ? g + nw() : g);
#pragma unroll
        for (int hh = 0; hh < H; ++hh) { km[hh] = ld128<Pos>(mn + 1024 * hh); vm[hh] = ld128<Pos>(mn + 1024 * hh + 512); }
      }
      coarse_pair<CB, QG>(kc, va, vb, pk, pv_, ws, gs, lane, 3, r);
      // lane 8 qi + j stores the group's lse of sub-block j, query qi: one 32-byte sector per query
      {
        const int l2 = tid_x() & 31, r2 = Pos::y_v() * QG;
        __syncwarp();
        if (l2 < 8 * QG) {
          const float2 e = ws.ls[l2];
          a.lse[(size_t)(r2 + (l2 >> 3)) * a.nblocks + (size_t)g * SBG + (l2 & 7)] = e.x + lg2(e.y);
        }
      }
      if (!more) break;
      g += nw();
    }
  }

  // the CTA's warps merged into one partial (m, l, o) per query
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    if (!lane) { sm.u.merge.m[warp][qi] = r.m[qi]; sm.u.merge.l[warp][qi] = r.l[qi]; }
#pragma unroll
    for (int hh = 0; hh < H; ++hh)
      *reinterpret_cast<float4 *>(&sm.u.merge.o[warp][qi][D * hh + 4 * lane]) =
          make_float4(r.o[qi][hh][0], r.o[qi][hh][1], r.o[qi][hh][2], r.o[qi][hh][3]);
  }
  __syncthreads();
  for (int i = Pos::tid(); i < QG * DT; i += blockDim.x) {
    const int qi = i / DT, ch = i - qi * DT;
    float mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < W; ++w) mx = fmaxf(mx, sm.u.merge.m[w][qi]);
    float ls = 0.f, os = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) {
      const float e = sm.u.merge.m[w][qi] == -INFINITY ? 0.f : ex2(sm.u.merge.m[w][qi] - mx);
      ls = fmaf(e, sm.u.merge.l[w][qi], ls); os = fmaf(e, sm.u.merge.o[w][qi][ch], os);
    }
    const int r0 = Pos::y_v() * QG;
    float *part = a.part + ((size_t)(r0 + qi) * Pos::nx() + Pos::x_v()) * (DT + 2);
    part[2 + ch] = os;
    if (!ch) { part[0] = mx; part[1] = ls; }
  }
}
// coarse_kernel: flash-decoding pass over the coarse records: per sub-block a DP4A QK^T chain, P quantized to u8 against the sub-block maximum, a DP4A P V chain;
// writes the closed sub-blocks' log2-mass and one (m, l, o) per CTA. No barrier or atomic in the loop.
template <int CB, int FB, int QG, bool V>
__global__ void __launch_bounds__(32 * W, MIN_CTAS) coarse_kernel(const Args a) {
  __shared__ SmemCoarse<QG> sm;
  coarse_kernel_item<CB, FB, QG, Grid, V>(a, sm);
}

// ---- coarse pass, four queries per KV head -------------------------------------------------------
// One warp serves the four queries of its KV head: every record is read and decoded once, in two halves of
// two queries over the same code registers.  The per-query state (m, l, o, c0, sq 2^FB) lives in shared slots.
struct WarpSlots4 {
  alignas(16) uint32_t stage[4][32];  // q-hat words of the group
  alignas(16) float4 vb[32], vs[32];  // the lanes' V affine of the group
  alignas(16) uint32_t pb[4][8];      // P bytes of the pair, per query
  alignas(16) float2 ls[32];          // the group's (m_block, sum p), lane 8 qi + j
  alignas(16) float2 cs[4];           // (c0, sq 2^FB) per query
  alignas(16) float2 ml[4];           // running (m, l) per query
  alignas(16) float o[4][D];          // running o per query
};
struct SmemCoarse4 {
  WarpSlots4 ws[W];
  alignas(16) float qs[4][D];  // q (the CTA's KV head: the same for every warp)
};

template <int CB>
__device__ __forceinline__ void coarse_pair4(Codes<CB> (&kc)[2], Codes<CB> &va, Codes<CB> &vb, const uint8_t *nk, Rec nv,
                                             WarpSlots4 &ws, int lane, int J) {
  constexpr int RB = record_bytes<CB>();
  const bool upper = (tid_x() & 31) >= 16;  // this lane's token is in B
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    const int q0 = 2 * h;
    float x[2];
    qk_token<CB, 2>(ws.stage + q0, kc, x);
    if (h) load_k_token<CB>(kc, nk);  // after the last half's QK: the next pair's K into the same registers
    float mA[2], mB[2], al[2], wA[2], wB[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 cs = ws.cs[q0 + j], ml = ws.ml[q0 + j];
      const float s = fmaf(cs.y, x[j], cs.x);
      const float mh = max16(s), mo = __shfl_xor_sync(FULL, mh, 16);
      mA[j] = upper ? mo : mh; mB[j] = upper ? mh : mo;
      const float mn = fmaxf(ml.x, fmaxf(mA[j], mB[j]));
      al[j] = ex2(ml.x - mn); wA[j] = ex2(mA[j] - mn); wB[j] = ex2(mB[j] - mn);
      put_p_byte(ws.pb[q0 + j], s, mh, lane);
    }
    __syncwarp();
    uint32_t PA[2][4], PB[2][4];
    float sA[2], sB[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      sA[j] = get_p(ws.pb[q0 + j], PA[j]);
      sB[j] = get_p(ws.pb[q0 + j] + 4, PB[j]);
      if (!lane) { ws.ls[8 * (q0 + j) + 2 * J] = make_float2(mA[j], sA[j]); ws.ls[8 * (q0 + j) + 2 * J + 1] = make_float2(mB[j], sB[j]); }
    }
    float yA[2][4], yB[2][4];
    pv<CB, 2>(PA, va, yA);
    pv<CB, 2>(PB, vb, yB);
    const float4 vb4 = ws.vb[lane], vs4 = ws.vs[lane];
    const float gvb[4] = {vb4.x, vb4.y, vb4.z, vb4.w}, gvs[4] = {vs4.x, vs4.y, vs4.z, vs4.w};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int qi = q0 + j;
      const float2 ml = ws.ml[qi];
      const float wsp = fmaf(wA[j], sA[j], wB[j] * sB[j]);
      float4 o = reinterpret_cast<float4 *>(ws.o[qi])[lane];
      float ov[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) ov[c] = fmaf(al[j], ov[c], fmaf(gvs[c], fmaf(wA[j], yA[j][c], wB[j] * yB[j][c]), gvb[c] * wsp));
      reinterpret_cast<float4 *>(ws.o[qi])[lane] = make_float4(ov[0], ov[1], ov[2], ov[3]);
      __syncwarp();  // every lane has read ml before lane 0 rewrites it
      if (!lane) ws.ml[qi] = make_float2(fmaxf(ml.x, fmaxf(mA[j], mB[j])), fmaf(al[j], ml.y, wsp));
    }
    __syncwarp();  // pb, ml and o are read again by the next half or pair
  }
  load_v<CB>(va, nv);
  load_v<CB>(vb, nv + RB);
}

template <int CB, int FB, class Pos, bool V = false>
__device__ __forceinline__ void coarse_kernel4_item(const Args &a, SmemCoarse4 &sm) {
  // four queries a warp keep their state in shared slots that a head of more than one half does not fit in (48 KB): the host splits such a head's
  // queries into virtual KV heads of at most two (qg_cap)
  static_assert(H == 1 || CB < 0, "coarse_kernel4: heads of 128 channels only");  // (CB: fires on instantiation only)
  constexpr int QG = 4, RB = record_bytes<CB>();
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5;
  const int vh = Pos::y(), bh = V ? a.vdiv.div(vh) : vh;  // (V: the virtual head's KV head)
  const int row0_ = vh * QG, cta_ = Pos::x(), P_ = Pos::nx();
  auto row0 = [&] { return Pos::kReread ? (int)Pos::y() * QG : row0_; };  // (kReread: not kept live)
  auto cta = [&] { return Pos::kReread ? (int)Pos::x() : cta_; };
  auto P = [&] { return Pos::kReread ? (int)Pos::nx() : P_; };
  auto nw = [&] { return P() * W; };
  const int tokens = tokens_of<Pos>(a, bh), groups = (tokens + G - 1) / G;
  const int na = groups == 1 ? (tokens + S - 1) / S : SBG;
  const int cnt_open = groups >= 2 ? tokens - G * (groups - 1) : 0;
  const int ne = na + (cnt_open + S - 1) / S, units = units_of<Pos>(a, bh);
  if (cta() * W >= units) {
    empty_partial<QG, Pos, true>(a);
    return;
  }
  WarpSlots4 &ws = sm.ws[warp];
  if (warp < QG) {  // the CTA's q
    const uint2 qw = row4<Pos>(a.q + (size_t)(row0() + warp) * a.hd, a.hd, 4 * lane);
    float qf[4];
    bf16x4(qw.x, qw.y, qf);
    reinterpret_cast<float4 *>(sm.qs[warp])[lane] =
        make_float4(qf[0], qf[1], qf[2], qf[3]);
  }
  __syncthreads();

  {  // BF16 sub-blocks with the state in registers, then into the slots
    Run<QG> r;
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) {
      r.m[qi] = -INFINITY; r.l[qi] = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) r.o[qi][0][c] = 0.f;
    }
    for (int u = cta() * W + warp; u < ne; u += nw()) {
      const bool sink = u < na;
      const size_t eo = (size_t)bh * G * D;
      exact_block<QG, Pos>((sink ? a.c.exact_sink_k : a.c.exact_open_k) + eo, (sink ? a.c.exact_sink_v : a.c.exact_open_v) + eo,
                      sink ? u : u - na, sink ? (groups == 1 ? tokens : G) : cnt_open, sm.qs, a.scale_log2, ws.pb, lane, r.m, r.l, r.o);
    }
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) {
      if (!lane) ws.ml[qi] = make_float2(r.m[qi], r.l[qi]);
      reinterpret_cast<float4 *>(ws.o[qi])[lane] = make_float4(r.o[qi][0][0], r.o[qi][0][1], r.o[qi][0][2], r.o[qi][0][3]);
    }
    __syncwarp();
  }

  int u = cta() * W + warp;
  while (u < ne) u += nw();
  if (u < units) {
    int g = 1 + u - ne;
    const uint8_t *g0 = a.c.coarse + ((size_t)bh * a.hs + (size_t)g * a.gs) * SBG * RB;
    const uint8_t *pk = g0 + (lane >> 4) * RB + 16 * (lane & 15);
    Rec pv_ = rec_at(g0, lane);
    Codes<CB> kc[2], va, vb;
    load_k_token<CB>(kc, pk);
    load_v<CB>(va, pv_);
    load_v<CB>(vb, pv_ + RB);
    auto meta_at = [&](int gg) {
      return reinterpret_cast<const uint8_t *>(a.c.meta) + ((size_t)(V ? a.vdiv.div(Pos::y_v()) : Pos::y_v()) * a.hs + (size_t)gg * a.gs) * 1024 + 16 * (tid_x() & 31);
    };
    uint4 km = ld128<Pos>(meta_at(g)), vm = ld128<Pos>(meta_at(g) + 512);
    for (;;) {
      {
        GroupState<QG> gs;
        setup_group<CB, FB, QG>(lane, km, vm, sm.qs, 0, a.scale_log2, ws.stage, gs, ws.vb, ws.vs);
        if (!lane)
#pragma unroll
          for (int qi = 0; qi < QG; ++qi) ws.cs[qi] = make_float2(gs.c0[0][qi], gs.sqc[0][qi]);
        __syncwarp();
      }
      u += nw();
      const bool more = u < units;
      const size_t step = ((size_t)(more ? nw() : 1) * a.gs * SBG - (SBG - 2)) * RB;
#pragma unroll 1
      for (int J = 0; J < 3; ++J) {
        coarse_pair4<CB>(kc, va, vb, pk + 2 * RB, pv_ + 2 * RB, ws, lane, J);
        pk += 2 * RB; pv_ = pv_ + 2 * RB;
      }
      pk += step; pv_ = pv_ + step;
      {
        const uint8_t *mn = meta_at(more ? g + nw() : g);
        km = ld128<Pos>(mn); vm = ld128<Pos>(mn + 512);
      }
      coarse_pair4<CB>(kc, va, vb, pk, pv_, ws, lane, 3);
      {
        const int l2 = tid_x() & 31, r2 = Pos::y_v() * QG;
        const float2 e = ws.ls[l2];
        a.lse[(size_t)(r2 + (l2 >> 3)) * a.nblocks + (size_t)g * SBG + (l2 & 7)] = e.x + lg2(e.y);
      }
      if (!more) break;
      g += nw();
    }
  }

  // the CTA's warps merged into one partial (m, l, o) per query, from the slots
  __syncthreads();
  for (int i = Pos::tid(); i < QG * D; i += blockDim.x) {
    const int qi = i / D, ch = i - qi * D;
    float mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < W; ++w) mx = fmaxf(mx, sm.ws[w].ml[qi].x);
    float ls = 0.f, os = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) {
      const float2 ml = sm.ws[w].ml[qi];
      const float e = ml.x == -INFINITY ? 0.f : ex2(ml.x - mx);
      ls = fmaf(e, ml.y, ls); os = fmaf(e, sm.ws[w].o[qi][ch], os);
    }
    float *part = a.part + ((size_t)(row0() + qi) * P() + cta()) * (DT + 2);
    part[2 + ch] = os;
    if (!ch) { part[0] = mx; part[1] = ls; }
  }
}
template <int CB, int FB, bool V>
__global__ void __launch_bounds__(32 * W, 2) coarse_kernel4(const Args a) {
  __shared__ SmemCoarse4 sm;
  coarse_kernel4_item<CB, FB, Grid, V>(a, sm);
}

// ---- select pass ------------------------------------------------------------------------------------
// R = log2 sum of the whole row in the partials' units (sum p): coarse partials rescaled to R sum to l = 1.
// CTA (s, head) lists slice s's refined sub-blocks in sub-block order, so the sums are timing-independent.
template <int QG, class Pos> __device__ __forceinline__ float row_r(const Args &a, int row, int lane) {
  const float *part = a.part + (size_t)row * a.ctas * (DT + 2);
  float mx = -INFINITY;
  for (int c = lane; c < a.ctas; c += 32) mx = fmaxf(mx, Pos::ro(part + (size_t)c * (DT + 2)));
  mx = warp_max(mx);
  float ls = 0.f;
  for (int c = lane; c < a.ctas; c += 32) {
    const float mc = Pos::ro(part + (size_t)c * (DT + 2));
    if (mc != -INFINITY) ls = fmaf(Pos::ro(part + (size_t)c * (DT + 2) + 1), ex2(mc - mx), ls);
  }
  return mx + lg2(warp_sum(ls));
}

template <int QG, class Pos>
__device__ __forceinline__ void select_kernel_item(const Args &a, float (&R)[QG], int (&wc)[W]) {
  constexpr int PER = SLICE / W / 32;  // sub-blocks per lane: warp w scans SLICE / W of the slice at once
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5;
  const int bh = Pos::y();
  const int row0 = bh * QG, slice = Pos::x();
  if (warp < QG) {
    const float r = row_r<QG, Pos>(a, row0 + warp, lane);
    if (!lane) { R[warp] = r; if (!slice) a.row_lse[row0 + warp] = r; }
  }
  const int lo = SBG + slice * SLICE + warp * (SLICE / W), hi = SBG * ((tokens_of<Pos>(a, a.vdiv.div(bh)) + G - 1) / G - 1);  // (bh: the virtual head)
  float x[QG][PER];  // all of the warp's loads in flight together
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int sb = lo + 32 * i + lane;
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) x[qi][i] = sb < hi ? Pos::ro(a.lse + (size_t)(row0 + qi) * a.nblocks + sb) : -INFINITY;
  }
  __syncthreads();  // R
  uint32_t bal[PER];
  int qm[PER], n = 0;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    qm[i] = 0;
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) qm[i] |= (x[qi][i] - R[qi] > a.log2_tau) << qi;
    bal[i] = __ballot_sync(FULL, qm[i] != 0);
    n += __popc(bal[i]);
  }
  if (!lane) wc[warp] = n;
  __syncthreads();
  int off = 0, total = 0;
#pragma unroll
  for (int w = 0; w < W; ++w) { off += w < warp ? wc[w] : 0; total += wc[w]; }
  int *items = a.items + ((size_t)bh * a.nslices + slice) * SLICE;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    if (qm[i]) items[off + __popc(bal[i] & ((1u << lane) - 1u))] = (lo + 32 * i + lane) << 4 | qm[i];
    off += __popc(bal[i]);
  }
  if (!Pos::tid()) a.counts[(size_t)bh * a.nslices + slice] = total;
}
// select_kernel: R = log2 of the row's coarse mass, and the sub-blocks with W_j = 2^(lse_j - R) > tau for some query of the KV head, in sub-block order per slice
template <int QG>
__global__ void __launch_bounds__(32 * W) select_kernel(const Args a) {
  __shared__ float R[QG];
  __shared__ int wc[W];
  select_kernel_item<QG, Grid>(a, R, wc);
}

// ---- refinement pass --------------------------------------------------------------------------------
// Item k of the head's list goes to warp k mod (gridDim.x W), balanced to +-1 item. Per item: both records and the group metadata, from which the coarse
// pass's q-hat is recomputed; corrections accumulate in registers. One warp builds the prefix; a single-slice list is already contiguous.
template <class Pos, int Entries>
__device__ __forceinline__ void refine_prefix(const Args &a, int vh, int (&pre)[Entries]) {
  const int lane = Pos::tid() & 31;
  if constexpr (Entries == 2) {
    if (!lane) { pre[0] = 0; pre[1] = Pos::ro(a.counts + vh); }
  } else {
    int run = 0;
    for (int s0 = 0; s0 < a.nslices; s0 += 32) {
      const int s = s0 + lane, n = s < a.nslices ? Pos::ro(a.counts + (size_t)vh * a.nslices + s) : 0;
      int x = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL, x, o); x += lane >= o ? y : 0; }
      if (s < a.nslices) pre[s] = run + x - n;
      run += __shfl_sync(FULL, x, 31);
    }
    if (!lane) pre[a.nslices] = run;
  }
}

template <int QG, int Slices = MAX_SLICES> struct SmemRefine {
  alignas(16) float qs[QG][DT];  // q
  alignas(16) uint32_t stage[W][H][QG][32];
  alignas(16) uint32_t pb[W][2][QG][4];
  int pre[Slices + 1];
  alignas(16) float o[W][QG][DT];
  float l[W][QG];
};

template <int CB, int FB, int QG, class Pos, bool V = false, int Slices = MAX_SLICES>
__device__ __forceinline__ void refine_kernel_item(const Args &a, SmemRefine<QG, Slices> &sm) {
  static_assert(QG <= 2, "four queries per KV head: refine_kernel4");
  constexpr int RC = record_bytes<CB>(), RF = record_bytes<FB>();
  constexpr float HOFF = .5f * ((1 << FB) - 1);
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5, half = lane >> 4;
  const int vh = Pos::y(), bh = V ? a.vdiv.div(vh) : vh;  // (V: the virtual head's KV head)
  const int row0_ = vh * QG, cta_ = Pos::x(), P_ = Pos::nx();
  auto row0 = [&] { return Pos::kReread ? (int)Pos::y() * QG : row0_; };  // (kReread: not kept live)
  auto cta = [&] { return Pos::kReread ? (int)Pos::x() : cta_; };
  auto P = [&] { return Pos::kReread ? (int)Pos::nx() : P_; };
  auto ns = [&] { return P() * W; };
  if constexpr (Slices == 1) {
    if (cta() * W >= Pos::ro(a.counts + vh)) {
      empty_partial<QG, Pos, false>(a);
      return;
    }
  }
  float R[QG];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) R[qi] = Pos::ro(a.row_lse + row0() + qi);

  if (warp == 1)
#pragma unroll
    for (int qi = 0; qi < QG; ++qi)
#pragma unroll
      for (int hh = 0; hh < H; ++hh) {
        const uint2 qw = row4<Pos>(a.q + (size_t)(row0() + qi) * a.hd, a.hd, D * hh + 4 * lane);
        float qf[4];
        bf16x4(qw.x, qw.y, qf);
        reinterpret_cast<float4 *>(sm.qs[qi] + D * hh)[lane] =
            make_float4(qf[0], qf[1], qf[2], qf[3]);
      }
  if (!warp) refine_prefix<Pos>(a, vh, sm.pre);
  __syncthreads();
  const int total = sm.pre[a.nslices];

  float dl[QG], dob[QG][H][4];
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    dl[qi] = 0.f;
#pragma unroll
    for (int hh = 0; hh < H; ++hh)
#pragma unroll
      for (int c = 0; c < 4; ++c) dob[qi][hh][c] = 0.f;
  }
  const size_t head = (size_t)bh * a.hs;  // in units
  const int *items = a.items + (size_t)vh * a.nslices * SLICE;
  const uint8_t *meta = reinterpret_cast<const uint8_t *>(a.c.meta) + 16 * lane;
  // software pipeline: the stream's next item (its index, records and metadata) is requested before this one
  // is computed
  struct Load { int it; Codes<CB> kc[H], vc[H]; Codes<FB> kf[H], vf[H]; uint4 km[H], vm[H]; };
  int s = 0;
  auto item_at = [&](int k) {
    if constexpr (Slices == 1) return Pos::ro(items + k);
    else {
      while (sm.pre[s + 1] <= k) ++s;
      return Pos::ro(items + (size_t)s * SLICE + (k - sm.pre[s]));
    }
  };
  auto fetch = [&](Load &L, int it) {
    const int sb = it >> 4;
    const size_t unit = head + (size_t)(sb / SBG) * a.gs, rec = (unit * SBG + sb % SBG) * H;  // (half hh: record rec + hh)
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
      const Rec cp = rec_at(a.c.coarse + (rec + hh) * RC, lane), fp = rec_at(a.c.fine + (rec + hh) * RF, lane);
      load_k<CB>(L.kc[hh], cp.p, lane); load_k<FB>(L.kf[hh], fp.p, lane);
      load_v<CB>(L.vc[hh], cp); load_v<FB>(L.vf[hh], fp);
      L.km[hh] = ld128<Pos>(meta + unit * (1024 * H) + 1024 * hh); L.vm[hh] = ld128<Pos>(meta + unit * (1024 * H) + 1024 * hh + 512);
    }
    L.it = it;
  };
  Load nx;
  int k = cta() * W + warp;
  if (k < total) fetch(nx, item_at(k));
  for (; k < total; k += ns()) {
    const Load cur = nx;
    if (k + ns() < total) fetch(nx, item_at(k + ns()));
    const int it = cur.it;
    GroupState<QG> gs;
    float xh[H][QG], xl[H][QG];
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {
      setup_group<CB, FB, QG>(lane, cur.km[hh], cur.vm[hh], sm.qs, hh, a.scale_log2, sm.stage[warp][hh], gs);
      qk<CB, QG>(sm.stage[warp][hh], half, cur.kc[hh], xh[hh]);
      qk<FB, QG>(sm.stage[warp][hh], half, cur.kf[hh], xl[hh]);
    }
    float wc[QG], wf[QG];
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) {
      float sc = fmaf(gs.sqc[0][qi], xh[0][qi], gs.c0[0][qi]);
      float sf = fmaf(gs.sq[0][qi], fmaf((float)(1 << FB), xh[0][qi], xl[0][qi]), gs.qb[0][qi]);
#pragma unroll
      for (int hh = 1; hh < H; ++hh) {  // the halves' scores add before the softmax
        sc += fmaf(gs.sqc[hh][qi], xh[hh][qi], gs.c0[hh][qi]);
        sf += fmaf(gs.sq[hh][qi], fmaf((float)(1 << FB), xh[hh][qi], xl[hh][qi]), gs.qb[hh][qi]);
      }
      const float mc = max16(sc), mf = max16(sf);
      put_p(sm.pb[warp][0][qi], sc, mc, lane);
      put_p(sm.pb[warp][1][qi], sf, mf, lane);
      const bool on = (it >> qi) & 1;  // this query's sub-block is refined
      wc[qi] = on ? ex2(mc - R[qi]) : 0.f;
      wf[qi] = on ? ex2(mf - R[qi]) : 0.f;
    }
    __syncwarp();
    uint32_t Pc[QG][4], Pf[QG][4];
    float spc[QG], spf[QG];
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) { spc[qi] = get_p(sm.pb[warp][0][qi], Pc[qi]); spf[qi] = get_p(sm.pb[warp][1][qi], Pf[qi]); }
#pragma unroll
    for (int qi = 0; qi < QG; ++qi) dl[qi] += fmaf(wf[qi], spf[qi], -wc[qi] * spc[qi]);
#pragma unroll
    for (int hh = 0; hh < H; ++hh) {  // P applies to the V of every half
      float yc[QG][4], yhf[QG][4], ylf[QG][4];
      pv<CB, QG>(Pc, cur.vc[hh], yc);
      pv<CB, QG>(Pf, cur.vc[hh], yhf);
      pv<FB, QG>(Pf, cur.vf[hh], ylf);
      float vb[4], vs[4];
      bf16x4(cur.vm[hh].x, cur.vm[hh].y, vb); bf16x4(cur.vm[hh].z, cur.vm[hh].w, vs);
#pragma unroll
      for (int qi = 0; qi < QG; ++qi)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float vhi = vs[c] * ((1 << FB) * v_unscale<CB>(c));
          const float fine = fmaf(vb[c], spf[qi], fmaf(vhi, yhf[qi][c], vs[c] * v_unscale<FB>(c) * ylf[qi][c]));
          const float coarse = fmaf(fmaf(vs[c], HOFF, vb[c]), spc[qi], vhi * yc[qi][c]);
          dob[qi][hh][c] += fmaf(wf[qi], fine, -wc[qi] * coarse);
        }
    }
    __syncwarp();  // stage and pb are rewritten by the next item
  }

  // The CTA's correction partial; the separate merge pass writes the output.
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) {
    if (!lane) sm.l[warp][qi] = dl[qi];
#pragma unroll
    for (int hh = 0; hh < H; ++hh)
      *reinterpret_cast<float4 *>(&sm.o[warp][qi][D * hh + 4 * lane]) = make_float4(dob[qi][hh][0], dob[qi][hh][1], dob[qi][hh][2], dob[qi][hh][3]);
  }
  __syncthreads();
  for (int i = Pos::tid(); i < QG * DT; i += blockDim.x) {
    const int qi = i / DT, ch = i - qi * DT;
    float os = 0.f, ls = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) { os += sm.o[w][qi][ch]; ls += sm.l[w][qi]; }
    float *dp = a.dpart + ((size_t)(row0() + qi) * P() + cta()) * (DT + 1);
    dp[1 + ch] = os;
    if (!ch) dp[0] = ls;
  }
}
// refine_kernel: the list's items, strided over the warps: the correction exact - coarse of K and V, weighted 2^(m_block - R), one correction partial per CTA
template <int CB, int FB, int QG, bool V, int Slices = MAX_SLICES>
__global__ void __launch_bounds__(32 * W, MIN_CTAS) refine_kernel(const Args a) {
  __shared__ SmemRefine<QG, Slices> sm;
  refine_kernel_item<CB, FB, QG, Grid, V, Slices>(a, sm);
}

// ---- refinement pass, four queries per KV head ---------------------------------------------------
// One warp serves all four queries of an item (its records read and decoded once), in two halves of two
// queries; the corrections and the group's per-query parameters live in the warp's shared slots.
struct RefineSlots4 {
  alignas(16) uint32_t stage[4][32];
  alignas(16) uint32_t pb[2][4][4];  // P bytes, coarse / full scores, per query
  alignas(16) float4 gq[4];          // (sq, q . base, c0, sq 2^FB) per query
  float dl[4];
  alignas(16) float o[4][D];         // corrections do per query (the final combine's buffer as well)
};
template <int Slices> struct SmemRefine4Storage {
  alignas(16) float qs[4][D];
  RefineSlots4 ws[W];
  int pre[Slices + 1];
};
using SmemRefine4 = SmemRefine4Storage<MAX_SLICES>;

template <int CB, int FB, class Pos, bool V = false, int Slices = MAX_SLICES>
__device__ __forceinline__ void refine_kernel4_item(const Args &a, SmemRefine4Storage<Slices> &sm) {
  static_assert(H == 1 || CB < 0, "refine_kernel4: heads of 128 channels only (see coarse_kernel4_item)");
  constexpr int QG = 4, RC = record_bytes<CB>(), RF = record_bytes<FB>();
  constexpr float HOFF = .5f * ((1 << FB) - 1);
  const int lane = Pos::tid() & 31, warp = Pos::tid() >> 5, half = lane >> 4;
  const int vh = Pos::y(), bh = V ? a.vdiv.div(vh) : vh;  // (V: the virtual head's KV head)
  const int row0_ = vh * QG, cta_ = Pos::x(), P_ = Pos::nx();
  auto row0 = [&] { return Pos::kReread ? (int)Pos::y() * QG : row0_; };  // (kReread: not kept live)
  auto cta = [&] { return Pos::kReread ? (int)Pos::x() : cta_; };
  auto P = [&] { return Pos::kReread ? (int)Pos::nx() : P_; };
  if constexpr (Slices == 1) {
    if (cta() * W >= Pos::ro(a.counts + vh)) {
      empty_partial<QG, Pos, false>(a);
      return;
    }
  }
  RefineSlots4 &ws = sm.ws[warp];

  if (warp < QG) {
    const uint2 qw = row4<Pos>(a.q + (size_t)(row0() + warp) * a.hd, a.hd, 4 * lane);
    float qf[4];
    bf16x4(qw.x, qw.y, qf);
    reinterpret_cast<float4 *>(sm.qs[warp])[lane] =
        make_float4(qf[0], qf[1], qf[2], qf[3]);
  }
  if (warp == QG) refine_prefix<Pos>(a, vh, sm.pre);
#pragma unroll
  for (int qi = 0; qi < QG; ++qi) reinterpret_cast<float4 *>(ws.o[qi])[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (lane < QG) ws.dl[lane] = 0.f;
  __syncthreads();
  const int total = sm.pre[a.nslices];

  const size_t head = (size_t)bh * a.hs;  // in units
  const int *items = a.items + (size_t)vh * a.nslices * SLICE;
  const uint8_t *meta = reinterpret_cast<const uint8_t *>(a.c.meta) + 16 * lane;
  struct Load { int it; Codes<CB> kc, vc; Codes<FB> kf, vf; uint4 km, vm; };
  int s = 0;
  auto item_at = [&](int k) {
    if constexpr (Slices == 1) return Pos::ro(items + k);
    else {
      while (sm.pre[s + 1] <= k) ++s;
      return Pos::ro(items + (size_t)s * SLICE + (k - sm.pre[s]));
    }
  };
  auto fetch = [&](Load &L, int it) {
    const int sb = it >> 4;
    const size_t unit = head + (size_t)(sb / SBG) * a.gs, rec = unit * SBG + sb % SBG;
    const Rec cp = rec_at(a.c.coarse + rec * RC, lane), fp = rec_at(a.c.fine + rec * RF, lane);
    load_k<CB>(L.kc, cp.p, lane); load_k<FB>(L.kf, fp.p, lane);
    load_v<CB>(L.vc, cp); load_v<FB>(L.vf, fp);
    L.km = ld128<Pos>(meta + unit * 1024); L.vm = ld128<Pos>(meta + unit * 1024 + 512);
    L.it = it;
  };
  Load nx;
  int k = cta() * W + warp;
  if (k < total) fetch(nx, item_at(k));
  for (; k < total; k += P() * W) {
    const Load cur = nx;
    if (k + P() * W < total) fetch(nx, item_at(k + P() * W));
    float vb[4], vs[4];
    bf16x4(cur.vm.x, cur.vm.y, vb); bf16x4(cur.vm.z, cur.vm.w, vs);
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      const int q0 = 2 * h;
      if (!((cur.it >> q0) & 3)) continue;  // warp-uniform: neither query of this half refines the item
      {
        GroupState<2> gs;
        setup_group<CB, FB, 2>(lane, cur.km, cur.vm, sm.qs + q0, 0, a.scale_log2, ws.stage + q0, gs);
        if (!lane)
#pragma unroll
          for (int j = 0; j < 2; ++j) ws.gq[q0 + j] = make_float4(gs.sq[0][j], gs.qb[0][j], gs.c0[0][j], gs.sqc[0][j]);
        __syncwarp();
      }
      float xh[2], xl[2];
      qk<CB, 2>(ws.stage + q0, half, cur.kc, xh);
      qk<FB, 2>(ws.stage + q0, half, cur.kf, xl);
      float wc[2], wf[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int qi = q0 + j;
        const float4 gq = ws.gq[qi];
        const float R = Pos::ro(a.row_lse + row0() + qi);
        const float sc = fmaf(gq.w, xh[j], gq.z), sf = fmaf(gq.x, fmaf((float)(1 << FB), xh[j], xl[j]), gq.y);
        const float mc = max16(sc), mf = max16(sf);
        put_p(ws.pb[0][qi], sc, mc, lane);
        put_p(ws.pb[1][qi], sf, mf, lane);
        const bool on = (cur.it >> qi) & 1;
        wc[j] = on ? ex2(mc - R) : 0.f;
        wf[j] = on ? ex2(mf - R) : 0.f;
      }
      __syncwarp();
      uint32_t Pc[2][4], Pf[2][4];
      float spc[2], spf[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) { spc[j] = get_p(ws.pb[0][q0 + j], Pc[j]); spf[j] = get_p(ws.pb[1][q0 + j], Pf[j]); }
      float yc[2][4], yhf[2][4], ylf[2][4];
      pv<CB, 2>(Pc, cur.vc, yc);
      pv<CB, 2>(Pf, cur.vc, yhf);
      pv<FB, 2>(Pf, cur.vf, ylf);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int qi = q0 + j;
        float4 o = reinterpret_cast<float4 *>(ws.o[qi])[lane];
        float ov[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float vhi = vs[c] * ((1 << FB) * v_unscale<CB>(c));
          const float fine = fmaf(vb[c], spf[j], fmaf(vhi, yhf[j][c], vs[c] * v_unscale<FB>(c) * ylf[j][c]));
          const float coarse = fmaf(fmaf(vs[c], HOFF, vb[c]), spc[j], vhi * yc[j][c]);
          ov[c] += fmaf(wf[j], fine, -wc[j] * coarse);
        }
        reinterpret_cast<float4 *>(ws.o[qi])[lane] = make_float4(ov[0], ov[1], ov[2], ov[3]);
        if (!lane) ws.dl[qi] += fmaf(wf[j], spf[j], -wc[j] * spc[j]);
      }
      __syncwarp();  // stage, pb and the slots are rewritten by the next half or item
    }
  }

  // The CTA's correction partial; the separate merge pass writes the output.
  __syncthreads();
  for (int i = Pos::tid(); i < QG * D; i += blockDim.x) {
    const int qi = i / D, ch = i - qi * D;
    float os = 0.f, ls = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) { os += sm.ws[w].o[qi][ch]; ls += sm.ws[w].dl[qi]; }
    float *dp = a.dpart + ((size_t)(row0() + qi) * P() + cta()) * (DT + 1);
    dp[1 + ch] = os;
    if (!ch) dp[0] = ls;
  }
}
template <int CB, int FB, bool V, int Slices = MAX_SLICES>
__global__ void __launch_bounds__(32 * W, 2) refine_kernel4(const Args a) {
  __shared__ SmemRefine4Storage<Slices> sm;
  refine_kernel4_item<CB, FB, Grid, V, Slices>(a, sm);
}

// ---- final combine ----------------------------------------------------------------------------------
// One CTA per (batch, KV head, query, slice of MC channels), splitting the row over SMs by channel; the grid does not depend on the context.
// Thread (g, ch) sums the partials of the CTAs g, g + MG, ...; the MU loads of a round are in flight together.
constexpr int MC = 16, MG = 16, MU = 9, MSLICES = DT / MC;
struct SmemMerge {
  float o[MG][MC], l[MG];
};
template <int QG, class Pos>
__device__ __forceinline__ void merge_kernel_item(const Args &a, SmemMerge &sm) {
  const int ch = Pos::tid() % MC, g = Pos::tid() / MC;
  const int bh = Pos::y();
  const int row = bh * QG + Pos::x() / MSLICES, col = (Pos::x() % MSLICES) * MC + ch, P = a.rctas;
  const float Rq = Pos::ro(a.row_lse + row);
  const float *part = a.part + (size_t)row * a.ctas * (DT + 2);
  const float *dp = a.dpart + (size_t)row * P * (DT + 1);
  float O = 0.f, L = 0.f;
  for (int r = g; r < max(a.ctas, P); r += MU * MG) {
    float mc[MU], lc[MU], oc[MU], ld[MU], od[MU];
#pragma unroll
    for (int u = 0; u < MU; ++u) {
      const int c = r + u * MG;
      const float *pc = part + (size_t)min(c, a.ctas - 1) * (DT + 2), *dc = dp + (size_t)min(c, P - 1) * (DT + 1);
      const float f = c < P ? 1.f : 0.f;
      mc[u] = c < a.ctas ? __ldcg(pc) : -INFINITY; lc[u] = __ldcg(pc + 1); oc[u] = __ldcg(pc + 2 + col);
      ld[u] = f * __ldcg(dc); od[u] = f * __ldcg(dc + 1 + col);
    }
#pragma unroll
    for (int u = 0; u < MU; ++u) {
      const float e = mc[u] == -INFINITY ? 0.f : ex2(mc[u] - Rq);
      L = fmaf(e, lc[u], L) + ld[u];
      O = fmaf(e, oc[u], O) + od[u];
    }
  }
  sm.o[g][ch] = O;
  if (!ch) sm.l[g] = L;
  __syncthreads();
  if (g == 0) {
    float s = 0.f, n = 0.f;
#pragma unroll
    for (int w = 0; w < MG; ++w) { s += sm.o[w][ch]; n += sm.l[w]; }
    if (col < a.hd) a.out[(size_t)row * a.hd + col] = to_bf16(__fdividef(s, n));  // (a reciprocal and a multiply: n is far from 2^126)
  }
}
// merge_kernel: coarse partials and corrections into the BF16 output
template <int QG>
__global__ void __launch_bounds__(MC * MG) merge_kernel(const Args a) {
  __shared__ SmemMerge sm;
  merge_kernel_item<QG, Grid>(a, sm);
}

// ---- launch ---------------------------------------------------------------------------------------
// CTAs per (batch, KV head): the device's resident CTAs split over the heads (persistent, one wave), at
// most bound (the scratch's partials).  The grid is a function of the device only, not of the context.
#ifndef __CUDACC_RTC__
inline int blocks_per_sm(const void *kernel) {
  static thread_local struct { const void *k; int dev, occ; } cache[64];
  static thread_local int n = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  for (int i = 0; i < n; ++i) if (cache[i].k == kernel && cache[i].dev == dev) return cache[i].occ;
  int occ = 1;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 32 * W, 0);
  if (n < 64) cache[n++] = {kernel, dev, std::max(occ, 1)};
  return std::max(occ, 1);
}
inline int per_head(const void *kernel, int bound, const Args &a) {
  int dev = 0, sms = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int heads = a.batch * a.kv_heads * a.vg, slots = blocks_per_sm(kernel) * sms;
  return std::max(1, std::min(std::max(1, slots / heads), bound));
}

struct DecodeGrid {
  int coarse, refine;
  static DecodeGrid make(const void *coarse_kernel, const void *refine_kernel, int bound, const Args &a) {
    return {per_head(coarse_kernel, bound, a), per_head(refine_kernel, bound, a)};
  }
};

// Select and merge are format-independent: one copy (MLOPS_FBLA_DEFINE_SHARED, fbla_inst.cu) is launched
// from both format objects through these host functions.  Since CUDA 12.8 a template kernel's launch stub is
// object-local (-static-global-template-stub), so the kernel itself cannot be shared.
void launch_select(const Args &a, int qg, dim3 grid, cudaStream_t stream);
void launch_merge(const Args &a, int qg, int heads, cudaStream_t stream);
#ifdef MLOPS_FBLA_DEFINE_SHARED
void launch_select(const Args &a, int qg, dim3 grid, cudaStream_t stream) {
  if (qg == 1) select_kernel<1><<<grid, 32 * W, 0, stream>>>(a);
  else if (qg == 2) select_kernel<2><<<grid, 32 * W, 0, stream>>>(a);
  else select_kernel<4><<<grid, 32 * W, 0, stream>>>(a);
}
void launch_merge(const Args &a, int qg, int heads, cudaStream_t stream) {
  const dim3 grid(qg * MSLICES, heads);
  if (qg == 1) merge_kernel<1><<<grid, MC * MG, 0, stream>>>(a);
  else if (qg == 2) merge_kernel<2><<<grid, MC * MG, 0, stream>>>(a);
  else merge_kernel<4><<<grid, MC * MG, 0, stream>>>(a);
}
#endif

// QG queries per (virtual) KV head; V: virtual heads (a.vg of them per KV head)
template <int CB, int FB, int QG, bool V, int Slices> cudaError_t launch_qg_impl(Args a, int bound, cudaStream_t stream) {
  const int heads = a.batch * a.kv_heads * a.vg;
  const void *ck, *rk;
  if constexpr (QG == 4) {
    ck = reinterpret_cast<const void *>(coarse_kernel4<CB, FB, V>);
    rk = reinterpret_cast<const void *>(refine_kernel4<CB, FB, V, Slices>);
  } else {
    ck = reinterpret_cast<const void *>(coarse_kernel<CB, FB, QG, V>);
    rk = reinterpret_cast<const void *>(refine_kernel<CB, FB, QG, V, Slices>);
  }
  const DecodeGrid grid = DecodeGrid::make(ck, rk, bound, a);
  const int p1 = grid.coarse, p2 = grid.refine;
  a.ctas = p1; a.rctas = p2;
  if constexpr (QG == 4) coarse_kernel4<CB, FB, V><<<dim3(p1, heads), 32 * W, 0, stream>>>(a);
  else coarse_kernel<CB, FB, QG, V><<<dim3(p1, heads), 32 * W, 0, stream>>>(a);
  launch_select(a, QG, dim3(a.nslices, heads), stream);
  if constexpr (QG == 4) refine_kernel4<CB, FB, V, Slices><<<dim3(p2, heads), 32 * W, 0, stream>>>(a);
  else refine_kernel<CB, FB, QG, V, Slices><<<dim3(p2, heads), 32 * W, 0, stream>>>(a);
  launch_merge(a, QG, heads, stream);
  return cudaGetLastError();
}

template <int CB, int FB, int QG, bool V> cudaError_t launch_qg(Args a, int bound, cudaStream_t stream) {
  if (a.nslices == 1) return launch_qg_impl<CB, FB, QG, V, 1>(a, bound, stream);
  return launch_qg_impl<CB, FB, QG, V, MAX_SLICES>(a, bound, stream);
}

template <int CB, int FB> cudaError_t launch(const Args &a, int bound, cudaStream_t stream) {
  const int qg = a.q_heads / a.kv_heads / a.vg;  // decode_group
  if (a.vg == 1) {
    switch (qg) {
      case 1: return launch_qg<CB, FB, 1, false>(a, bound, stream);
      case 2: return launch_qg<CB, FB, 2, false>(a, bound, stream);
      default:
        if constexpr (H == 1) return launch_qg<CB, FB, 4, false>(a, bound, stream);
        else return cudaErrorInvalidValue;  // (decode_group: a wider head takes at most two queries)
    }
  }
  switch (qg) {
    case 1: return launch_qg<CB, FB, 1, true>(a, bound, stream);
    case 2: return launch_qg<CB, FB, 2, true>(a, bound, stream);
    default:
      if constexpr (H == 1) return launch_qg<CB, FB, 4, true>(a, bound, stream);
      else return cudaErrorInvalidValue;
  }
}

// ---- the work items (mlops_fbla_items.h): the passes of a decode as the launches above run them ---------------------
// (host) one pass: the equivalent launch's kernel gives the registers and the architecture, geom[0..2] the item grid
template <class A> constexpr const char *item_args_type();
template <> constexpr const char *item_args_type<Args>() { return "mlops_fbla_detail::Args"; }
template <> constexpr const char *item_args_type<PrefillArgs>() { return "mlops_fbla_detail::PrefillArgs"; }
template <> constexpr const char *item_args_type<QkvArgs>() { return "mlops_fbla_detail::QkvArgs"; }
template <> constexpr const char *item_args_type<QkvChunkArgs>() { return "mlops_fbla_detail::QkvChunkArgs"; }

// A device argument structure as bytes with its padding zeroed: equal calls give equal bytes.
template <class T>
inline void put_args(void *blob, const T &args) {
  T copy = args;
#if defined(__has_builtin)
#if __has_builtin(__builtin_clear_padding)
  __builtin_clear_padding(&copy);
#endif
#endif
  std::memcpy(blob, &copy, sizeof copy);
}

template <class K, class A>
inline bool item_of(K kernel, int kind, int gx, int gy, int gz, int threads, int smem, const char *entry,
                    const A &a, mlops_fbla_items &p) {
  static_assert(std::is_trivially_copyable<A>::value, "an item's argument blob must be trivially copyable");
  static_assert(sizeof(A) <= MLOPS_FBLA_ITEM_ARGS_BYTES, "item argument storage is too small");
  const long long items = (long long)gx * gy * gz;
  if (gx <= 0 || gy <= 0 || gz <= 0 || items > 0x7fffffffLL) return false;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, kernel) != cudaSuccess || fa.ptxVersion <= 0) return false;
  p.kind = kind;
  p.items = (int)items;
  p.threads = threads;
  p.smem_bytes = smem;
  p.regs = fa.numRegs;
  p.arch = fa.ptxVersion;
  const int entry_chars = snprintf(p.entry, sizeof p.entry, "%s", entry);
  const int type_chars = snprintf(p.args_type, sizeof p.args_type, "%s", item_args_type<A>());
  if (entry_chars < 0 || entry_chars >= (int)sizeof p.entry || type_chars < 0 || type_chars >= (int)sizeof p.args_type)
    return false;
  p.args_bytes = sizeof(A);
  put_args(p.args.bytes, a);
  p.geom[0] = gx;
  p.geom[1] = gy;
  p.geom[2] = gz;
  return true;
}

// The Args as decode_args prepared them (a.ctas / a.rctas / a.nslices set); the pass order is the launches'.
// scratch: the call's, for the pointers' offsets within it (geom[25..30], the access ranges of mlops_fbla_item_access).
template <int CB, int FB>
inline int decode_passes(const Args &input, const void *scratch, mlops_fbla_items *p, int max) {
  if (max < 4) return -1;
  Args a = input;
  const int heads = a.batch * a.kv_heads * a.vg;
  const int qg = a.q_heads / a.kv_heads / a.vg;
  const bool v = a.vg != 1;
  char e[160];
  bool ok = true;
  for (int i = 0; i < 4; ++i) {  // the scratch's layout (mlops_fbla_item_access)
    p[i].geom[MLOPS_FBLA_GEOM_LSE] = (const char *)a.lse - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_PART] = (const char *)a.part - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_DPART] = (const char *)a.dpart - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_ROW_LSE] = (const char *)a.row_lse - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_ITEMS] = (const char *)a.items - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_COUNTS] = (const char *)a.counts - (const char *)scratch;
    p[i].geom[MLOPS_FBLA_GEOM_HEAD_STRIDE] = a.hs;
    p[i].geom[MLOPS_FBLA_GEOM_GROUP_STRIDE] = a.gs;
  }
  auto coarse_refine = [&](auto kern_c, auto kern_r, auto smem_c, auto smem_r, const char *ce, const char *re) {
    if (!a.rctas) {
      const DecodeGrid grid = DecodeGrid::make((const void *)kern_c, (const void *)kern_r, a.ctas, a);
      a.ctas = grid.coarse;
      a.rctas = grid.refine;
    }
    snprintf(e, sizeof e, "%s", ce);
    ok &= item_of(kern_c, MLOPS_FBLA_ITEM_COARSE, a.ctas, heads, 1, 32 * W, (int)smem_c, e, a, p[0]);
    snprintf(e, sizeof e, "%s", re);
    ok &= item_of(kern_r, MLOPS_FBLA_ITEM_REFINE, a.rctas, heads, 1, 32 * W, (int)smem_r, e, a, p[2]);
  };
  char ce[160], re[160];
  auto describe = [&](auto slices) {
    constexpr int NS = decltype(slices)::value;
    bool four = false;  // four queries a warp: the coarse and refine passes' own kernels (heads of 128 channels only: decode_group)
    if constexpr (H == 1) {
      four = qg == 4;
      if (four) {
        snprintf(ce, sizeof ce, "mlops_fbla_detail::coarse_kernel4_item<%d, %d, mlops_fbla::Pos, %s>", CB, FB, v ? "true" : "false");
        snprintf(re, sizeof re, "mlops_fbla_detail::refine_kernel4_item<%d, %d, mlops_fbla::Pos, %s, %d>", CB, FB, v ? "true" : "false", NS);
        if (v) coarse_refine(coarse_kernel4<CB, FB, true>, refine_kernel4<CB, FB, true, NS>, sizeof(SmemCoarse4), sizeof(SmemRefine4Storage<NS>), ce, re);
        else coarse_refine(coarse_kernel4<CB, FB, false>, refine_kernel4<CB, FB, false, NS>, sizeof(SmemCoarse4), sizeof(SmemRefine4Storage<NS>), ce, re);
      }
    }
    if (!four) {
      snprintf(ce, sizeof ce, "mlops_fbla_detail::coarse_kernel_item<%d, %d, %d, mlops_fbla::Pos, %s>", CB, FB, qg,
               v ? "true" : "false");
      snprintf(re, sizeof re, "mlops_fbla_detail::refine_kernel_item<%d, %d, %d, mlops_fbla::Pos, %s, %d>", CB, FB, qg,
               v ? "true" : "false", NS);
      if (v) {
        if (qg == 1) coarse_refine(coarse_kernel<CB, FB, 1, true>, refine_kernel<CB, FB, 1, true, NS>, sizeof(SmemCoarse<1>), sizeof(SmemRefine<1, NS>), ce, re);
        else coarse_refine(coarse_kernel<CB, FB, 2, true>, refine_kernel<CB, FB, 2, true, NS>, sizeof(SmemCoarse<2>), sizeof(SmemRefine<2, NS>), ce, re);
      } else {
        if (qg == 1) coarse_refine(coarse_kernel<CB, FB, 1, false>, refine_kernel<CB, FB, 1, false, NS>, sizeof(SmemCoarse<1>), sizeof(SmemRefine<1, NS>), ce, re);
        else coarse_refine(coarse_kernel<CB, FB, 2, false>, refine_kernel<CB, FB, 2, false, NS>, sizeof(SmemCoarse<2>), sizeof(SmemRefine<2, NS>), ce, re);
      }
    }
  };
  if (a.nslices == 1) describe(std::integral_constant<int, 1>{});
  else describe(std::integral_constant<int, MAX_SLICES>{});
  auto sel_merge = [&](auto sel, auto mrg) {
    snprintf(e, sizeof e, "mlops_fbla_detail::select_kernel_item<%d, mlops_fbla::Pos>", qg);
    ok &= item_of(sel, MLOPS_FBLA_ITEM_SELECT, a.nslices, heads, 1, 32 * W, qg * 4 + W * 4, e, a, p[1]);
    snprintf(e, sizeof e, "mlops_fbla_detail::merge_kernel_item<%d, mlops_fbla::Pos>", qg);
    ok &= item_of(mrg, MLOPS_FBLA_ITEM_MERGE, qg * MSLICES, heads, 1, MC * MG, sizeof(SmemMerge), e, a, p[3]);
  };
  if (qg == 1) sel_merge(select_kernel<1>, merge_kernel<1>);
  else if (qg == 2) sel_merge(select_kernel<2>, merge_kernel<2>);
  else sel_merge(select_kernel<4>, merge_kernel<4>);
  return ok ? 4 : -1;
}
#endif  // !__CUDACC_RTC__

}  // namespace mlops_fbla_detail
#endif
