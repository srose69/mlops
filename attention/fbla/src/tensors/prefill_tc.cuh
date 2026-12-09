// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// FBLA prefill attention on tensor cores (sm_75 .. sm_89), format-independent (the images carry full codes). CTA = one q head x the positions of one group (warp w: positions
// 16 w ..), 8 warps, two slots of shared memory. The BF16 blocks first (sink, own group; CTA barriers), then the closed groups in ascending order, group j in slot j & 1: every CTA
// of a wave reads the same image at the same time. GQA = 0: the ratio at run time. Split-K (gridDim.z > 1) for grids below a wave, merged by merge_kernel.
#ifndef MLOPS_FBLA_TENSORS_PREFILL_TC_CUH
#define MLOPS_FBLA_TENSORS_PREFILL_TC_CUH

#include "fn.cuh"
#ifdef __CUDACC_RTC__
#include <cuda/std/climits>
#else
#include <climits>
#endif

namespace mlops_fbla_detail {
namespace tc {

constexpr int NW = 8, THREADS = 32 * NW;
#ifdef MLOPS_FBLA_TC80
constexpr int SLOT = TGB;
#else
constexpr int SLOT = KT + VT;  // (sm_75: 64 KiB a block)
#endif
// the dynamic shared memory of the specialization compiled for virtual architecture ptx (x 10)
#ifdef MLOPS_FBLA_WIDE_TC
// A head of more than one half: the CTA is pairs of warps (16 rows a pair, 64 rows a CTA; the pair's first warp the first half of the group's tokens and of
// the output channels, the second warp the second): the K and the V of every half of a group are resident (a tile of 16 KB each), the KM of the next group
// (two buffers) and what the pair exchanges (the maxima of the scores, the P words). sm_80+ only (cp.async).
constexpr int OFF_K = 0, OFF_V = H * KT, OFF_KM = OFF_V + H * VT, KMBUF = H * KMB;
constexpr int OFF_MX = OFF_KM + 2 * KMBUF, OFF_PX = OFF_MX + 8 * 2 * 32 * 4, SLOTW = OFF_PX + 8 * 8 * 32 * 4;  // SLOTW: the CTA's shared memory
// the blocks of 16 positions of the packed q of a chunk of at most `count` rows (q_pack_item)
__host__ __device__ constexpr int qpack_blocks(int count) { return count / 16 + 9; }
__host__ __device__ constexpr int smem_bytes(int ptx) { return ptx >= 80 ? SLOTW : 0; }
#else
__host__ __device__ constexpr int smem_bytes(int ptx) { return 2 * (ptx >= 80 ? TGB : KT + VT); }
#endif
// sm_80+: slot = image (K, V, own VM, next group's KM). Owner warp j & 7 copies group j (cp.async) a group ahead, waits right before it and arrives on the slot's 7 pairwise
// READY barriers (ready_id); after group j the slot's EMPTY barrier: the owner of j + 2 and of j sync (the latter is about to take over the id the new owner leaves), the others
// arrive. sm_75: no cp.async, a CTA barrier a group, every thread refills; KM / VM from global, prefetched into L1.
constexpr uint32_t BAR_EMPTY = 14;  // + slot; READY: 0 .. 13
static_assert(KT + VT == 2 * 64 * 256 && SLOT % 128 == 0, "a slot holds a BF16 block's K and V");

#ifdef MLOPS_FBLA_TC80
// One warp copies image img's K, V, VM and the next image's KM (nxt; null: none) into the slot, one commit
__device__ __forceinline__ void copy_group(uint32_t slot, const uint8_t *img, const uint8_t *nxt, int lane) {
  const uint32_t d = slot + 16 * lane;
  const uint8_t *s = img + 16 * lane;
  unroll<(KT + VT) / 512>([&](auto k) { cp_async16<512 * decltype(k)::value, 512 * decltype(k)::value>(d, s); });
  cp_async16<O_VM, O_VM>(d, s);
  if (nxt) {
    cp_async16<O_KM>(d, nxt + O_KM + 16 * lane);
    if (lane < 16) cp_async16<O_KM + 512>(d, nxt + O_KM + 512 + 16 * lane);
  }
  cp_async_commit();
}
#endif

// tiles: group g of KV head bh at tiles + bh hstep + (g - toff) gstep (bytes)
template <int GQA, class Pos = Grid>
__device__ __forceinline__ void prefill_tc_item(const PrefillArgs &a, const uint8_t *tiles, size_t hstep, size_t gstep, int toff,
                                                float2 *part_ml, float *part_o, uint8_t *smem) {
#ifdef MLOPS_FBLA_TC75
  const int tid = Pos::tid(), lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t = lane & 3;
  const int bq = Pos::y(), bb = bq / a.q_heads, hq = bq - bb * a.q_heads;
  const int bh = bb * a.kv_heads + (GQA ? hq / GQA : hq / a.qg);
  const int n0 = n0_of<Pos>(a), n1 = n0 + count_of<Pos>(a), gb = n0 / G + Pos::x();  // the CTA's own group
  if (gb * G >= n1) return;  // (CTA-uniform)
  const float sl = a.scale_log2;
  const uint32_t s0 = smem_u32(smem);

  bool valid[2];
  int pos[2];
  unroll<2>([&](auto r) {
    pos[r] = gb * G + 16 * warp + g8 + 8 * r;
    valid[r] = pos[r] >= n0 && pos[r] < n1;
  });
  uint32_t q[2][16];
  {
    const uint16_t *qh = a.q + (size_t)bq * a.count * D;
    q_load<Pos>(q, qh + (size_t)min(max(pos[0] - n0, 0), a.count - 1) * D, qh + (size_t)min(max(pos[1] - n0, 0), a.count - 1) * D, t);
  }
  float o[16][4], m[2] = {static_cast<float>(-INFINITY), static_cast<float>(-INFINITY)}, l[2] = {0.f, 0.f};
  unroll<16>([&](auto n) { unroll<4>([&](auto e) { o[n][e] = 0.f; }); });

  // ---- BF16 blocks (split piece 0): the sink's two (gb > 0), the own group's first and, if a row reaches it, second
  const int z = Pos::z(), nsplit = Pos::nz();
  if (z == 0) {
    const size_t eh = (size_t)bh * G * D, ih = (size_t)bh * a.count * D;
    const uint16_t *sink_k = a.c.exact_sink_k + eh, *sink_v = a.c.exact_sink_v + eh;
    const uint16_t *open_k = a.c.exact_open_k + eh, *open_v = a.c.exact_open_v + eh;
    const uint16_t *in_k = a.k + ih, *in_v = a.v + ih;
    const int nsink = gb > 0 ? 2 : 0, nb_all = nsink + 1 + (min(n1 - 1, gb * G + G - 1) >= gb * G + 64);
    auto t0_of = [&](int nb) { return nb < nsink ? 64 * nb : gb * G + 64 * (nb - nsink); };
    auto load = [&](int nb) {  // block nb into slot nb & 1, 8 chunks a thread
      const int t0 = t0_of(nb), c = tid & 15;
      uint8_t *sl8 = smem + SLOT * (nb & 1);
      unroll<8>([&](auto k) {
        constexpr int X = decltype(k)::value >> 2;
        const int tk = (tid >> 4) + 16 * (decltype(k)::value & 3), pt = min(t0 + tk, n1 - 1);
        const uint16_t *src = token_row(X ? sink_v : sink_k, X ? open_v : open_k, X ? in_v : in_k, n0, pt) + 8 * c;
#ifdef MLOPS_FBLA_TC80
        cp_async16(smem_u32(sl8) + X * KT + bf_off(tk, c), src);
#else
        *reinterpret_cast<uint4 *>(sl8 + X * KT + bf_off(tk, c)) = Pos::ro(reinterpret_cast<const uint4 *>(src));
#endif
      });
#ifdef MLOPS_FBLA_TC80
      cp_async_commit();
#endif
    };
    load(0);
    for (int nb = 0; nb < nb_all; ++nb) {
      if (nb + 1 < nb_all) load(nb + 1);
#ifdef MLOPS_FBLA_TC80
      if (nb + 1 < nb_all) cp_async_wait<1>();
      else cp_async_wait<0>();
#endif
      __syncthreads();
      const int t0 = t0_of(nb);
      int tlim[2];
      unroll<2>([&](auto r) { tlim[r] = (valid[r] ? (nb < nsink ? INT_MAX / 2 : pos[r]) : -1) - t0; });
      if (__any_sync(FULL, tlim[0] >= 0 || tlim[1] >= 0)) {
        float s[8][4], mb[2], sp[2], w[2];
#ifdef MLOPS_FBLA_TC80
        exact_scores(s, q, s0 + SLOT * (nb & 1), lane);
#else
        exact_scores(s, q, smem + SLOT * (nb & 1), lane);
#endif
        exact_p(s, sl, tlim, t, mb, sp);
        exact_weight(mb, sp, m, l, o, w);
#ifdef MLOPS_FBLA_TC80
        exact_pv(o, s, s0 + SLOT * (nb & 1) + KT, w, lane);
#else
        exact_pv(o, s, smem + SLOT * (nb & 1) + KT, w, lane);
#endif
      }
      __syncthreads();
    }
  }

  // ---- closed groups 1 .. gb - 1, ascending; piece z: groups 1 + i0 .. i0 + ng ---------------------------------------
  const int nall = max(0, gb - 1), i0 = (int)((long long)nall * z / nsplit), ng = (int)((long long)nall * (z + 1) / nsplit) - i0;
  if (ng) {
    const uint8_t *img0 = tiles + bh * hstep + (1 + i0 - toff) * gstep;
    const uint32_t ko = k_lane_off(lane), vo = v_lane_off(lane);
    const bool on[2] = {valid[0], valid[1]};
#ifdef MLOPS_FBLA_TC80
    if (warp < min(ng, 2)) copy_group(s0 + SLOT * warp, img0 + warp * gstep, warp + 1 < ng ? img0 + (warp + 1) * gstep : nullptr, lane);
#else
    for (int i = tid; i < min(ng, 2) * SLOT / 16; i += THREADS)
      reinterpret_cast<uint4 *>(smem)[i] = Pos::ro(reinterpret_cast<const uint4 *>(img0 + (i / (SLOT / 16)) * gstep) + i % (SLOT / 16));
    __syncthreads();
    auto meta_pf = [&](int jk, int jv) {  // KM of group jk, VM of jv into L1 (6 + 4 lines)
      if (lane < 6 && jk < ng) prefetch_l1(img0 + jk * gstep + O_KM + 128 * lane);
      else if (lane >= 6 && lane < 10 && jv < ng) prefetch_l1(img0 + jv * gstep + O_VM + 128 * (lane - 6));
    };
    meta_pf(1, 0);
#endif
    uint32_t qa[4][4];
    float sq[2], qb[2];
    quantize<Pos>(q, img0 + O_KM + 48 * t, sl, qa, sq, qb);
    for (int j = 0; j < ng; ++j) {
      const uint8_t *im = img0 + j * gstep;
      const uint32_t kt = s0 + SLOT * (j & 1);
#ifdef MLOPS_FBLA_TC80
      const uint8_t *kmn = smem + SLOT * (j & 1) + O_KM, *vmj = smem + SLOT * (j & 1) + O_VM;  // (KM: stale at the last)
      if (warp == (j & 7)) {
        cp_async_wait<0>();
        warp_sync();
        unroll<7>([&](auto i) { bar_arrive<64>(7u * (j & 1) + decltype(i)::value); });
      } else {
        bar_sync<64>(ready_id(warp, j));
      }
#else
      const uint8_t *kmn = j + 1 < ng ? im + gstep + O_KM : im + O_KM, *vmj = im + O_VM;
      meta_pf(j + 2, j + 1);
#endif
      closed_group<Pos>(o, m, l, q, sl, kmn + 48 * t, vmj + 16 * t, kt, kt + O_V, ko, vo, on, qa, sq, qb);
#ifdef MLOPS_FBLA_TC80
      if (j + 2 < ng) {
        const uint32_t e = BAR_EMPTY + (j & 1);
        if (warp == ((j + 2) & 7)) {
          bar_sync<THREADS>(e);
          copy_group(kt, im + 2 * gstep, j + 3 < ng ? im + 3 * gstep : nullptr, lane);
        } else if (warp == (j & 7)) {
          bar_sync<THREADS>(e);
        } else {
          bar_arrive<THREADS>(e);
        }
      }
#else
      if (j + 1 < ng) __syncthreads();  // group j + 1 published, slot j & 1 free
      if (j + 2 < ng) {
        uint4 x[SLOT / 16 / THREADS];
        unroll<SLOT / 16 / THREADS>([&](auto k) { x[k] = Pos::ro(reinterpret_cast<const uint4 *>(im + 2 * gstep) + tid + THREADS * k); });
        unroll<SLOT / 16 / THREADS>([&](auto k) { reinterpret_cast<uint4 *>(smem + SLOT * (j & 1))[tid + THREADS * k] = x[k]; });
      }
#endif
    }
  }

  // ---- out: o / l in BF16 (lane t: channels 8 n + 2 t, + 1), or the piece's (m, l), o / l in FP32 ------------------------
  unroll<2>([&](auto r) {
    if (!valid[r]) return;
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    const int i = pos[r] - n0;
    if (nsplit == 1) {
      uint32_t *dst = reinterpret_cast<uint32_t *>(a.out + (size_t)bq * a.out_hs + (size_t)i * a.out_ts) + t;
      unroll<16>([&](auto n) { dst[4 * n] = to_bf16(o[n][2 * r] * inv) | (uint32_t)to_bf16(o[n][2 * r + 1] * inv) << 16; });
    } else {
      const size_t pr = ((size_t)z * Pos::ny() + bq) * a.count + i;  // [piece][q head][position]
      if (t == 0) part_ml[pr] = make_float2(m[r], l[r]);
      float2 *dst = reinterpret_cast<float2 *>(part_o + pr * D) + t;
      unroll<16>([&](auto n) { dst[4 * n] = make_float2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv); });
    }
  });
#endif  // MLOPS_FBLA_TC75
}
template <int GQA>
__global__ void __launch_bounds__(THREADS, 1) prefill_tc_kernel(const PrefillArgs a, const uint8_t *tiles, size_t hstep, size_t gstep, int toff,
                                                                float2 *part_ml, float *part_o) {
#ifdef MLOPS_FBLA_TC75
  extern __shared__ __align__(128) uint8_t smem[];
  prefill_tc_item<GQA, Grid>(a, tiles, hstep, gstep, toff, part_ml, part_o, smem);
#endif
}

#ifdef MLOPS_FBLA_WIDE_TC
// The attention of a head of H halves (see fn.cuh, "heads of more than one half"): a CTA is 4 pairs of warps, 64 rows; a pair has 16 rows and does the QK of
// their group once (the first warp the first 64 tokens, the second the last 64, over every half of the head: one q-hat scale for the whole head), the two
// swap the maxima and the P words through shared memory, and each does P V and the fold of its half of the output channels (half rl). x of the grid: 64 rows
// (the group x / 2, rows 64 (x % 2) ..). tiles: group g of KV head bh at tiles + bh hstep + (g - toff) gstep, the halves' images one after the other.
template <int GQA, class Pos = Grid>
__device__ __forceinline__ void prefill_tc_pair_item(const PrefillArgs &a, const uint8_t *tiles, size_t hstep, size_t gstep, int toff, float2 *part_ml,
                                                     float *part_o, const uint4 *qpack, uint8_t *smem) {
#ifdef MLOPS_FBLA_TC80
  const int tid = Pos::tid(), lane = tid & 31, warp = tid >> 5, pr = warp >> 1, rl = warp & 1, g8 = lane >> 2, t = lane & 3;
  const int bq = Pos::y(), bb = bq / a.q_heads, hq = bq - bb * a.q_heads;
  const int bh = bb * a.kv_heads + (GQA ? hq / GQA : hq / a.qg);
  const int x = Pos::x(), n0 = n0_of<Pos>(a), n1 = n0 + count_of<Pos>(a), gb = n0 / G + (x >> 1), r0 = 64 * (x & 1);
  if (gb * G + r0 >= n1) return;  // (CTA-uniform)
  const float sl = a.scale_log2;
  const uint32_t s0 = smem_u32(smem);

  bool valid[2];
  int pos[2];
  unroll<2>([&](auto r) {
    pos[r] = gb * G + r0 + 16 * pr + g8 + 8 * r;
    valid[r] = pos[r] >= n0 && pos[r] < n1;
  });
  uint32_t q[H][2][16];  // q of the pair's 16 rows, from the packed q (q_pack_item)
  {
    const uint4 *qv = qpack + (((size_t)bq * qpack_blocks(a.count) + x * 4 + pr) * H) * 8 * 32 + lane;
    unroll<H>([&](auto hh) {
      unroll<2>([&](auto r) {
        unroll<4>([&](auto m) {
          const uint4 v = Pos::ro(qv + (decltype(hh)::value * 8 + 4 * decltype(r)::value + decltype(m)::value) * 32);
          q[hh][r][4 * m] = v.x; q[hh][r][4 * m + 1] = v.y; q[hh][r][4 * m + 2] = v.z; q[hh][r][4 * m + 3] = v.w;
        });
      });
    });
  }
  float o[16][4], m[2] = {static_cast<float>(-INFINITY), static_cast<float>(-INFINITY)}, l[2] = {0.f, 0.f};
  unroll<16>([&](auto n) { unroll<4>([&](auto e) { o[n][e] = 0.f; }); });

  // ---- BF16 blocks (split piece 0): the sink's two (gb > 0), the own group's first and, for the rows 64 ..., second: the K and V of both halves of a block
  // are 4 tiles (the K and V regions), loaded by every thread, one block at a time; both warps of a pair do the scores, each the P V of its half
  const int z = Pos::z(), nsplit = Pos::nz();
  if (z == 0) {
    const size_t eh = (size_t)bh * G * DT, ih = (size_t)bh * a.count * DT;
    const uint16_t *sink_k = a.c.exact_sink_k + eh, *sink_v = a.c.exact_sink_v + eh;
    const uint16_t *open_k = a.c.exact_open_k + eh, *open_v = a.c.exact_open_v + eh;
    const uint16_t *in_k = a.k + ih, *in_v = a.v + ih;
    const int nsink = gb > 0 ? 2 : 0, nb_all = nsink + 1 + ((x & 1) && min(n1 - 1, gb * G + G - 1) >= gb * G + 64);
    auto t0_of = [&](int nb) { return nb < nsink ? 64 * nb : gb * G + 64 * (nb - nsink); };
    for (int nb = 0; nb < nb_all; ++nb) {
      __syncthreads();  // the tiles have been read
      {
        const int t0 = t0_of(nb), c = tid & 15;
        unroll<16>([&](auto k) {
          constexpr int X = decltype(k)::value >> 2, ISV = X >> 1, HH = X & 1;  // tile X: K of half 0, 1, V of half 0, 1
          const int tk = (tid >> 4) + 16 * (decltype(k)::value & 3), pt = min(t0 + tk, n1 - 1);
          const uint16_t *src = token_row(ISV ? sink_v : sink_k, ISV ? open_v : open_k, ISV ? in_v : in_k, n0, pt) + 8 * c + 128 * HH;
          cp_async16(s0 + (ISV ? OFF_V : OFF_K) + KT * HH + bf_off(tk, c), src);
        });
        cp_async_commit();
        cp_async_wait<0>();
      }
      __syncthreads();
      const int t0 = t0_of(nb);
      int tlim[2];
      unroll<2>([&](auto r) { tlim[r] = (valid[r] ? (nb < nsink ? INT_MAX / 2 : pos[r]) : -1) - t0; });
      if (__any_sync(FULL, tlim[0] >= 0 || tlim[1] >= 0)) {
        float s[8][4], mb[2], sp[2], w[2];
        exact_scores_r(s, q, s0 + OFF_K, lane);
        exact_p(s, sl, tlim, t, mb, sp);
        exact_weight(mb, sp, m, l, o, w);
        exact_pv(o, s, s0 + OFF_V + KT * rl, w, lane);
      }
    }
    __syncthreads();
  }

  // ---- closed groups 1 .. gb - 1, ascending; piece z: groups 1 + i0 .. i0 + ng ---------------------------------------
  const int nall = max(0, gb - 1), i0 = (int)((long long)nall * z / nsplit), ng = (int)((long long)nall * (z + 1) / nsplit) - i0;
  if (ng) {
    const uint8_t *img0 = tiles + bh * hstep + (1 + i0 - toff) * gstep;
    const uint32_t ko = k_lane_off(lane), vo = v_lane_off(lane);
    const bool on[2] = {valid[0], valid[1]};
    // the K of both halves of group j (4 chunks a thread and tile)
    auto issue_k = [&](int j) {
      unroll<H>([&](auto hh) {
        unroll<KT / 16 / 256>([&](auto k) {
          const int c = tid + 256 * decltype(k)::value;
          cp_async16(s0 + OFF_K + KT * decltype(hh)::value + 16 * c, img0 + j * gstep + (size_t)decltype(hh)::value * TGB + 16 * c);
        });
      });
      cp_async_commit();
    };
    // the V of both halves of group j and the KM of every half of group j + 1 (into the buffer j + 1 & 1)
    auto issue_v = [&](int j) {
      unroll<H>([&](auto hh) {
        unroll<VT / 16 / 256>([&](auto k) {
          const int c = tid + 256 * decltype(k)::value;
          cp_async16(s0 + OFF_V + VT * decltype(hh)::value + 16 * c, img0 + j * gstep + (size_t)decltype(hh)::value * TGB + O_V + 16 * c);
        });
      });
      if (j + 1 < ng && tid < H * (KMB / 16)) {
        const int hh = tid / (KMB / 16), c = tid % (KMB / 16);
        cp_async16(s0 + OFF_KM + KMBUF * ((j + 1) & 1) + KMB * hh + 16 * c, img0 + (j + 1) * gstep + (size_t)hh * TGB + O_KM + 16 * c);
      }
      cp_async_commit();
    };
    issue_k(0);
    issue_v(0);
    uint32_t qa[H][4][4];
    float sq[2], qb[2];
    {
      const uint8_t *km0[H];
      unroll<H>([&](auto hh) { km0[hh] = img0 + (size_t)decltype(hh)::value * TGB + O_KM + 48 * t; });
      quantize_r<Pos, false>(q, km0, sl, qa, sq, qb);
    }
    cp_async_wait<1>();  // K(0)
    __syncthreads();
    uint32_t *mxs = reinterpret_cast<uint32_t *>(smem + OFF_MX), *pxs = reinterpret_cast<uint32_t *>(smem + OFF_PX);
    for (int j = 0; j < ng; ++j) {
      const uint8_t *im = img0 + j * gstep;
      // QK of the warp's 64 tokens over the head; the maxima of the pair
      uint32_t acc[8][4], mx[2] = {0u, 0u};
      unroll<H>([&](auto hh) {
        constexpr int HH = decltype(hh)::value;
        qk_half_w<HH == 0, HH == H - 1, HH == H - 1>(acc, qa[HH], s0 + OFF_K + KT * HH + (KT / 2) * rl, ko, mx);
      });
      mxs[(warp * 2 + 0) * 32 + lane] = mx[0];
      mxs[(warp * 2 + 1) * 32 + lane] = mx[1];
      bar_sync<64>(1 + pr);
      mx[0] = max(mx[0], mxs[((warp ^ 1) * 2 + 0) * 32 + lane]);
      mx[1] = max(mx[1], mxs[((warp ^ 1) * 2 + 1) * 32 + lane]);
      __syncthreads();  // every warp has read the K tiles: the next group's
      if (j + 1 < ng) issue_k(j + 1);
      float nb[2], res[2], w[2], ws[2];
      uint32_t pa[4][4], rs[4], own[2][4];
      p_bias(mx, sq, nb, res);
      p128_weight(mx, sq, qb, res, on, m, l, o, w);
      p_words64(acc, sq, nb, own);
      unroll<2>([&](auto qq) { unroll<4>([&](auto i) { pxs[(warp * 8 + 4 * qq + i) * 32 + lane] = own[qq][i]; }); });
      bar_sync<64>(1 + pr);
      unroll<2>([&](auto qq) {
        unroll<4>([&](auto i) {
          pa[2 * rl + qq][i] = own[qq][i];
          pa[2 * (rl ^ 1) + qq][i] = pxs[((warp ^ 1) * 8 + 4 * qq + i) * 32 + lane];
        });
      });
      p_rowsum128(pa, rs);
      unroll<2>([&](auto r) {
        ws[r] = w[r] * (__uint_as_float(rs[2 * r]) - MAGICF);
        l[r] += ws[r];
      });
      if (j + 1 < ng) cp_async_wait<1>();  // V(j) (and the next group's KM): the K(j + 1) may be on its way
      else cp_async_wait<0>();
      __syncthreads();
      // P V and the fold of the warp's half of the channels; under it the next group's q-hat
      {
        float qp[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, am[2] = {0.f, 0.f}, rq[2];
        int zk = 0;
        const uint8_t *km[H];
        unroll<H>([&](auto hh) { km[hh] = smem + OFF_KM + KMBUF * ((j + 1) & 1) + KMB * decltype(hh)::value + 48 * t; });  // (stale at the last group)
        const uint8_t *vmj = im + (size_t)rl * TGB + O_VM + 16 * t;
        pv_group<Pos, false>(o, pa, w, ws, s0 + OFF_V + VT * rl, vo, vmj, [&](auto cb) {
          constexpr int CB = decltype(cb)::value;
          if constexpr (CB < 4) unroll<H>([&](auto hh) { quant_p1r<decltype(hh)::value, CB, Pos, true>(q, km, zk, am, qp); });
          if constexpr (CB == 4) quant_scale(zk, sl, am, qp, rq, sq, qb);
          if constexpr (CB >= 5) unroll<H>([&](auto hh) { quant_p2r<decltype(hh)::value, CB - 5, Pos, true>(q, km, zk, rq, qa[hh][CB - 5]); });
          if constexpr (CB == 7) unroll<H>([&](auto hh) { quant_p2r<decltype(hh)::value, 3, Pos, true>(q, km, zk, rq, qa[hh][3]); });
        });
      }
      cp_async_wait<0>();  // K(j + 1)
      __syncthreads();     // the V tiles have been read; K(j + 1) is in
      if (j + 1 < ng) issue_v(j + 1);
    }
  }

  // ---- out: o / l in BF16 of the warp's half (lane t: channels 128 rl + 8 n + 2 t, + 1), or the piece's (m, l), o / l in FP32 ---------------------------
  unroll<2>([&](auto r) {
    if (!valid[r]) return;
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    const int i = pos[r] - n0;
    if (nsplit == 1) {
      uint32_t *dst = reinterpret_cast<uint32_t *>(a.out + (size_t)bq * a.out_hs + (size_t)i * a.out_ts + (size_t)rl * D) + t;
      unroll<16>([&](auto n) { dst[4 * n] = to_bf16(o[n][2 * r] * inv) | (uint32_t)to_bf16(o[n][2 * r + 1] * inv) << 16; });
    } else {
      const size_t prow = ((size_t)z * Pos::ny() + bq) * a.count + i;  // [piece][q head][position]
      if (t == 0 && rl == 0) part_ml[prow] = make_float2(m[r], l[r]);  // (the same in the pair's two warps)
      float2 *dst = reinterpret_cast<float2 *>(part_o + prow * DT + (size_t)rl * D) + t;
      unroll<16>([&](auto n) { dst[4 * n] = make_float2(o[n][2 * r] * inv, o[n][2 * r + 1] * inv); });
    }
  });
#endif  // MLOPS_FBLA_TC80
}
template <int GQA>
__global__ void __launch_bounds__(THREADS, 1) prefill_tc_wide_kernel(const PrefillArgs a, const uint8_t *tiles, size_t hstep, size_t gstep, int toff,
                                                                     float2 *part_ml, float *part_o, const uint4 *qpack) {
#ifdef MLOPS_FBLA_TC80
  extern __shared__ __align__(128) uint8_t smem[];
  prefill_tc_pair_item<GQA, Grid>(a, tiles, hstep, gstep, toff, part_ml, part_o, qpack, smem);
#endif
}

// q for the wide kernel, packed by lane: block pbi of 16 positions from the first group of the chunk ((n0 / G) G + 16 pbi ..), half hh: the uint4 number
// (4 r + m) 32 + lane holds the words 4 m .. + 3 of row g + 8 r at word t (what lane (g, t) of a warp needs of its rows: fn.cuh); rows outside the chunk are 0.
// Layout [q head][block][half][8][32] uint4; the item of the CTA of a warp w in group x reads block 8 x + w.
template <class Pos = Grid>
__device__ __forceinline__ void q_pack_item(const PrefillArgs &a, uint4 *out) {
  const int bq = Pos::y() / H, hh = Pos::y() - bq * H, lane = Pos::tid() & 31, g = lane >> 2, t = lane & 3;
  const int nb = qpack_blocks(a.count), pbi = Pos::x() * 8 + (Pos::tid() >> 5);
  if (pbi >= nb) return;
  const int n0 = n0_of<Pos>(a), cnt = count_of<Pos>(a);
  const uint16_t *qh = a.q + (size_t)bq * a.count * DT;
  uint32_t w[2][16];
  unroll<2>([&](auto r) {
    const int i = (n0 / G) * G + 16 * pbi + g + 8 * r - n0;
    const bool in = i >= 0 && i < cnt;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(qh + (size_t)(in ? i : 0) * DT) + 64 * hh + t;
    unroll<16>([&](auto c) { w[r][c] = in ? InputLoad<Pos>::get(src + 4 * c) : 0u; });
  });
  uint4 *dst = out + (((size_t)bq * nb + pbi) * H + hh) * 8 * 32 + lane;
  unroll<2>([&](auto r) {
    unroll<4>([&](auto m) {
      dst[(4 * r + m) * 32] = make_uint4(w[r][4 * m], w[r][4 * m + 1], w[r][4 * m + 2], w[r][4 * m + 3]);
    });
  });
}
template <int = 0>
__global__ void __launch_bounds__(256) q_pack_kernel(const PrefillArgs a, uint4 *out) { q_pack_item<Grid>(a, out); }
#endif  // MLOPS_FBLA_WIDE_TC

// Split pieces merged: o = sum_s w_s o_s / sum_s w_s, w_s = l_s 2^(m_s - M); 8 channels a thread, nsplit <= 8
template <class Pos = Grid>
__device__ __forceinline__ void merge_item(const PrefillArgs &a, const float2 *part_ml, const float *part_o, int nsplit) {
  constexpr int MAXS = 8;
  const int heads = Pos::ny(), bq = Pos::y(), i = Pos::x() * 16 + (Pos::tid() >> 4), c = Pos::tid() & 15;
  if (i >= count_of<Pos>(a)) return;
  const size_t hs = (size_t)heads * a.count, r0 = (size_t)bq * a.count + i, o0 = (size_t)bq * a.out_hs + (size_t)i * a.out_ts;
  float2 ml[MAXS];
  unroll<MAXS>([&](auto s) { ml[s] = s < nsplit ? InputLoad<Pos>::get(part_ml + r0 + s * hs) : make_float2(-INFINITY, 0.f); });
  float M = ml[0].x;
  unroll<MAXS - 1>([&](auto s) { M = fmaxf(M, ml[s + 1].x); });
  float acc[H][8] = {}, L = 0.f;  // (the thread's 8 channels of each half of the head)
  unroll<MAXS>([&](auto s) {
    const float w = ml[s].y > 0.f ? ml[s].y * ex2(ml[s].x - M) : 0.f;
    if (w > 0.f) {
      unroll<H>([&](auto hh) {
        const float4 *p = reinterpret_cast<const float4 *>(part_o + (r0 + s * hs) * DT + D * decltype(hh)::value) + 2 * c;
        const float4 x0 = InputLoad<Pos>::get(p), x1 = InputLoad<Pos>::get(p + 1);
        const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        unroll<8>([&](auto k) { acc[hh][k] = fmaf(w, x[k], acc[hh][k]); });
      });
    }
    L += w;
  });
  const float inv = L > 0.f ? 1.f / L : 0.f;
  unroll<H>([&](auto hh) {
    uint32_t ow[4];
    unroll<4>([&](auto k) { ow[k] = to_bf16(acc[hh][2 * k] * inv) | (uint32_t)to_bf16(acc[hh][2 * k + 1] * inv) << 16; });
    reinterpret_cast<uint4 *>(a.out + o0)[16 * decltype(hh)::value + c] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  });
}
template <int = 0>
__global__ void __launch_bounds__(256) merge_kernel(const PrefillArgs a, const float2 *part_ml, const float *part_o, int nsplit) {
  merge_item<Grid>(a, part_ml, part_o, nsplit);
}

}  // namespace tc
}  // namespace mlops_fbla_detail
#endif
