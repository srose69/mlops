// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// mlops_qat_grouped_dgrad / _wgrad (include/mlops_qat_grouped.h): FP32 shared-memory tiled GEMMs, 64 x 64 tiles, 16-deep k steps, 256 threads of
// 4 x 4 outputs.  Every output is one thread's chain of FMAs over the reduction index in ascending order (zero-padded past the group's rows / n).
#include "adamw_kernels.cuh"  // quad4: the 128/64-bit loads of mlops_adamw
#include "common.cuh"
#include "mlops_qat_grouped.h"
#include <climits>

using namespace mlops_adamw_detail;

namespace {

constexpr int kTile = 64, kStep = 16, kBlock = 256;

// 4 contiguous elements starting at element index i (a multiple of 4, 16-byte aligned base) as one 128-bit (FP32) or 64-bit (BF16/FP16) load.
__device__ __forceinline__ float4 load4(const void *p, mlops_adamw_dtype dt, size_t i) {
  switch (dt) {
    case MLOPS_ADAMW_BF16: return quad4<MLOPS_ADAMW_BF16>::load(p, i / 4);
    case MLOPS_ADAMW_FP16: return quad4<MLOPS_ADAMW_FP16>::load(p, i / 4);
    default:               return quad4<MLOPS_ADAMW_FP32>::load(p, i / 4);
  }
}

// Row of a tile [rows][64 columns] filled by 16 threads at 4 contiguous elements each: columns c0 .. c0 + 3 of row base `idx0` (element index of
// column 0), valid below `limit`.  `vec`: the strides and pointers allow 16-byte loads (checked on the host); a quad cut by `limit` goes scalar.
__device__ __forceinline__ float4 load_quad(const void *p, mlops_adamw_dtype dt, size_t idx0, int c0, int limit, bool vec, bool row_ok) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (!row_ok) return v;
  if (vec && c0 + 3 < limit) return load4(p, dt, idx0 + c0);
  if (c0 < limit) v.x = mlops_adamw_load_f32(p, dt, idx0 + c0);
  if (c0 + 1 < limit) v.y = mlops_adamw_load_f32(p, dt, idx0 + c0 + 1);
  if (c0 + 2 < limit) v.z = mlops_adamw_load_f32(p, dt, idx0 + c0 + 2);
  if (c0 + 3 < limit) v.w = mlops_adamw_load_f32(p, dt, idx0 + c0 + 3);
  return v;
}

__device__ __forceinline__ float4 load_quad_f32(const float *p, size_t idx0, int c0, int limit, bool vec, bool row_ok) {
  return load_quad(p, MLOPS_ADAMW_FP32, idx0, c0, limit, vec, row_ok);
}

// A group's tiles: block x of the dgrad grid runs one row tile of the first group whose tiles contain it.
__device__ __forceinline__ bool group_row_tile(const int *seg, int groups, int &g, int &row0, int &row_end) {
  int tile = blockIdx.x;
  for (g = 0; g < groups; ++g) {
    row0 = __ldg(seg + g);
    row_end = __ldg(seg + g + 1);
    const int tiles = (row_end - row0 + kTile - 1) / kTile;
    if (tile < tiles) {
      row0 += tile * kTile;
      return true;
    }
    tile -= tiles;
  }
  return false;
}

__global__ void __launch_bounds__(kBlock) dgrad_kernel(int groups, int n, int k, const void *__restrict__ gy, mlops_adamw_dtype gy_dtype, int ldgy,
                                                       const float *__restrict__ w, int ldw, void *__restrict__ dx, mlops_adamw_dtype dx_dtype,
                                                       int ldx, const int *__restrict__ seg, int gy_col_begin, bool accumulate, bool vec) {
  __shared__ float sg[kStep][kTile + 4], sw[kStep][kTile + 4];
  int g, row0, row_end;
  if (!group_row_tile(seg, groups, g, row0, row_end)) return;
  const int j0 = blockIdx.y * kTile, tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  float acc[4][4] = {};
  for (int i0 = 0; i0 < n; i0 += kStep) {
    {  // gy tile [kTile rows][kStep]: 4 consecutive threads read one row's 16 values, 4 each (one vector load)
      const int rr = threadIdx.x / 4, kk0 = threadIdx.x % 4 * 4, r = row0 + rr;
      const float4 v = load_quad(gy, gy_dtype, (size_t)r * ldgy + gy_col_begin + i0, kk0, n - i0, vec, r < row_end);
      sg[kk0][rr] = v.x; sg[kk0 + 1][rr] = v.y; sg[kk0 + 2][rr] = v.z; sg[kk0 + 3][rr] = v.w;
    }
    {  // w tile [kStep rows of w_g][kTile columns]: 16 consecutive threads read one row, 4 columns each
      const int kk = threadIdx.x / 16, cc = threadIdx.x % 16 * 4;
      *reinterpret_cast<float4 *>(&sw[kk][cc]) =
          load_quad_f32(w, ((size_t)g * n + i0 + kk) * ldw + j0, cc, k - j0, vec, i0 + kk < n);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kStep; ++kk) {
      const float4 ga = *reinterpret_cast<const float4 *>(&sg[kk][ty * 4]), wb = *reinterpret_cast<const float4 *>(&sw[kk][tx * 4]);
      const float gv[4] = {ga.x, ga.y, ga.z, ga.w}, wv[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(gv[a], wv[b], acc[a][b]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int r = row0 + ty * 4 + a, j = j0 + tx * 4 + b;
      if (r < row_end && j < k) {
        const size_t idx = (size_t)r * ldx + j;
        const float v = accumulate ? mlops_adamw_load_f32(dx, dx_dtype, idx) + acc[a][b] : acc[a][b];
        mlops_adamw_store_f32(dx, dx_dtype, idx, v);
      }
    }
}

__global__ void __launch_bounds__(kBlock) wgrad_kernel(int n, int k, const void *__restrict__ gy, mlops_adamw_dtype gy_dtype, int ldgy,
                                                       const void *__restrict__ x, mlops_adamw_dtype x_dtype, int ldx, float *__restrict__ dw,
                                                       int lddw, const int *__restrict__ seg, int gy_col_begin, bool vec) {
  __shared__ float sg[kStep][kTile + 4], sx[kStep][kTile + 4];
  const int g = blockIdx.y, ti = (n + kTile - 1) / kTile;
  const int i0 = blockIdx.x % ti * kTile, j0 = blockIdx.x / ti * kTile, tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int r_begin = __ldg(seg + g), r_end = __ldg(seg + g + 1);
  float acc[4][4] = {};
  for (int r0 = r_begin; r0 < r_end; r0 += kStep) {
    {  // 16 consecutive threads read one row of gy / x, 4 columns each (one vector load)
      const int kk = threadIdx.x / 16, cc = threadIdx.x % 16 * 4, r = r0 + kk;
      *reinterpret_cast<float4 *>(&sg[kk][cc]) = load_quad(gy, gy_dtype, (size_t)r * ldgy + gy_col_begin + i0, cc, n - i0, vec, r < r_end);
      *reinterpret_cast<float4 *>(&sx[kk][cc]) = load_quad(x, x_dtype, (size_t)r * ldx + j0, cc, k - j0, vec, r < r_end);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kStep; ++kk) {
      const float4 ga = *reinterpret_cast<const float4 *>(&sg[kk][ty * 4]), xb = *reinterpret_cast<const float4 *>(&sx[kk][tx * 4]);
      const float gv[4] = {ga.x, ga.y, ga.z, ga.w}, xv[4] = {xb.x, xb.y, xb.z, xb.w};
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(gv[a], xv[b], acc[a][b]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int i = i0 + ty * 4 + a, j = j0 + tx * 4 + b;
      if (i < n && j < k) dw[((size_t)g * n + i) * lddw + j] = acc[a][b];
    }
}

bool aligned16(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

bool dense_dtype(mlops_adamw_dtype t) { return t == MLOPS_ADAMW_BF16 || t == MLOPS_ADAMW_FP16 || t == MLOPS_ADAMW_FP32; }

}  // namespace

extern "C" mlops_adamw_status mlops_qat_grouped_dgrad(int groups, int n, int k, int rows, const void *gy, mlops_adamw_dtype gy_dtype, int ldgy,
                                                      const float *w, int ldw, void *dx, mlops_adamw_dtype dx_dtype, int ldx, const int *seg,
                                                      cudaStream_t stream) {
  if (!gy || !w || !dx || !seg) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad: null pointer argument");
  if (groups < 0 || n < 0 || k < 0 || rows < 0) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad: negative size");
  if (!dense_dtype(gy_dtype) || !dense_dtype(dx_dtype))
    return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad: gy and dx must be BF16, FP16 or FP32");
  if (ldgy < n || ldw < k || ldx < k) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad: a row stride is below its row length");
  if (groups == 0 || n == 0 || k == 0 || rows == 0) return MLOPS_ADAMW_OK_();
  const long long tiles = (long long)((rows + kTile - 1) / kTile + groups);
  if (tiles > INT_MAX) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad: too many rows");
  dgrad_kernel<<<dim3((unsigned)tiles, (unsigned)((k + kTile - 1) / kTile)), kBlock, 0, stream>>>(groups, n, k, gy, gy_dtype, ldgy, w, ldw, dx,
                                                                                                  dx_dtype, ldx, seg, 0, false,
                                                                                                  ldgy % 4 == 0 && ldw % 4 == 0 && aligned16(gy) && aligned16(w));
  MLOPS_ADAMW_CUDA_CHECK(cudaGetLastError());
  return MLOPS_ADAMW_OK_();
}

extern "C" mlops_adamw_status mlops_qat_grouped_wgrad(int groups, int n, int k, int rows, const void *gy, mlops_adamw_dtype gy_dtype, int ldgy,
                                                      const void *x, mlops_adamw_dtype x_dtype, int ldx, float *dw, int lddw, const int *seg,
                                                      cudaStream_t stream) {
  if (!gy || !x || !dw || !seg) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad: null pointer argument");
  if (groups < 0 || n < 0 || k < 0 || rows < 0) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad: negative size");
  if (!dense_dtype(gy_dtype) || !dense_dtype(x_dtype))
    return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad: gy and x must be BF16, FP16 or FP32");
  if (ldgy < n || ldx < k || lddw < k) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad: a row stride is below its row length");
  if (groups == 0 || n == 0 || k == 0) return MLOPS_ADAMW_OK_();
  const long long tiles = (long long)((n + kTile - 1) / kTile) * ((k + kTile - 1) / kTile);
  if (tiles > INT_MAX || groups > 65535) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad: n * k or groups too large");
  wgrad_kernel<<<dim3((unsigned)tiles, (unsigned)groups), kBlock, 0, stream>>>(n, k, gy, gy_dtype, ldgy, x, x_dtype, ldx, dw, lddw, seg, 0,
                                                                         ldgy % 4 == 0 && ldx % 4 == 0 && aligned16(gy) && aligned16(x));
  MLOPS_ADAMW_CUDA_CHECK(cudaGetLastError());
  return MLOPS_ADAMW_OK_();
}

// Single-group, partial-output-row products. Only the kernels read seg[group:group+2].
// The original full APIs above keep their signatures, layouts and rounding behavior.
extern "C" mlops_adamw_status mlops_qat_grouped_dgrad_chunk(int group, int col_begin, int n, int k, int rows,
    const void *gy, mlops_adamw_dtype gy_dtype, int ldgy, const float *w, int ldw,
    float *dx, int ldx, const int *seg, cudaStream_t stream) {
  if (!gy || !w || !dx || !seg || group < 0 || col_begin < 0 || n < 0 || k < 0 || rows < 0 ||
      col_begin > ldgy || n > ldgy - col_begin || ldw < k || ldx < k || !dense_dtype(gy_dtype))
    return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_dgrad_chunk: invalid pointer, size, stride or dtype");
  if (n == 0 || k == 0 || rows == 0) return MLOPS_ADAMW_OK_();
  const long long tiles = ((long long)rows + kTile - 1) / kTile + 1;
  dgrad_kernel<<<dim3((unsigned)tiles, (unsigned)(((long long)k + kTile - 1) / kTile)), kBlock, 0, stream>>>(
      1, n, k, gy, gy_dtype, ldgy, w, ldw, dx, MLOPS_ADAMW_FP32, ldx, seg + group, col_begin, true,
      ldgy % 4 == 0 && ldw % 4 == 0 && col_begin % 4 == 0 && aligned16(gy) && aligned16(w));
  MLOPS_ADAMW_CUDA_CHECK(cudaGetLastError());
  return MLOPS_ADAMW_OK_();
}

extern "C" mlops_adamw_status mlops_qat_grouped_wgrad_chunk(int group, int col_begin, int n, int k, int rows,
    const void *gy, mlops_adamw_dtype gy_dtype, int ldgy, const void *x, mlops_adamw_dtype x_dtype, int ldx,
    float *dw, int lddw, const int *seg, cudaStream_t stream) {
  if (!gy || !x || !dw || !seg || group < 0 || col_begin < 0 || n < 0 || k < 0 || rows < 0 ||
      col_begin > ldgy || n > ldgy - col_begin || ldx < k || lddw < k || !dense_dtype(gy_dtype) || !dense_dtype(x_dtype))
    return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad_chunk: invalid pointer, size, stride or dtype");
  if (n == 0 || k == 0) return MLOPS_ADAMW_OK_();
  const long long tiles = (((long long)n + kTile - 1) / kTile) * (((long long)k + kTile - 1) / kTile);
  if (tiles > INT_MAX) return MLOPS_ADAMW_FAIL(MLOPS_ADAMW_INVALID_VALUE, "mlops_qat_grouped_wgrad_chunk: n * k too large");
  wgrad_kernel<<<dim3((unsigned)tiles, 1), kBlock, 0, stream>>>(
      n, k, gy, gy_dtype, ldgy, x, x_dtype, ldx, dw, lddw, seg + group, col_begin,
      ldgy % 4 == 0 && ldx % 4 == 0 && col_begin % 4 == 0 && aligned16(gy) && aligned16(x));
  MLOPS_ADAMW_CUDA_CHECK(cudaGetLastError());
  return MLOPS_ADAMW_OK_();
}
