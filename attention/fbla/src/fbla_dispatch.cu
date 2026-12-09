// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// The public names of the library: every call goes to the implementation built for cfg->head_dim (0 is 128). The implementation of a dimension is
// fbla.cu and fbla_inst.cu compiled with -DMLOPS_FBLA_D=n (fbla_dim.h), its names suffixed _dn. A work item carries its dimension in head_dim.
#include "../../include/mlops_fbla.h"
#include "../../include/mlops_fbla_items.h"
#include <cstdio>
#include <cstring>

// the dimensions of this build of the library (the Makefile writes fbla_dims.h and compiles an implementation for each of them)
#if defined(__has_include)
#if __has_include("fbla_dims.h")
#include "fbla_dims.h"
#endif
#endif
#ifndef MLOPS_FBLA_DIMS
#define MLOPS_FBLA_DIMS(X, ...) X(128, __VA_ARGS__)
#endif

#define MLOPS_FBLA_DECL_(d, fn) extern "C" decltype(fn) fn##_d##d;
#define MLOPS_FBLA_ENTRY_(d, fn) fn##_d##d,
#define MLOPS_FBLA_DIM_(d, unused) d,

#define MLOPS_FBLA_IMPLEMENTATIONS(fn) \
  MLOPS_FBLA_DIMS(MLOPS_FBLA_DECL_, fn)

namespace {

constexpr int dims[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_DIM_, 0)};
constexpr int n_dims = (int)(sizeof dims / sizeof dims[0]);

thread_local int last_dim = 0;       // the dimension of the last call, 0: the error is this file's
thread_local char error_buf[160] = {0};

// the build for a head of hd channels (a multiple of 8): the smallest dimension of dims that holds it and is at most 128 channels wider (a head is a
// multiple of 128 channels in the cache, the channels past hd zero), or -1
int build_of(int head_dim) {
  const int hd = head_dim == 0 ? 128 : head_dim;
  int best = -1;
  if (hd >= 8 && hd % 8 == 0)
    for (int i = 0; i < n_dims; ++i)
      if (dims[i] >= hd && dims[i] - 128 < hd && (best < 0 || dims[i] < dims[best])) best = i;
  return best;
}

// the index of the build of a call in dims, or -1 (the error is set)
int index_of(int head_dim) {
  const int i = build_of(head_dim);
  if (i >= 0) { last_dim = dims[i]; return i; }
  last_dim = 0;
  std::snprintf(error_buf, sizeof error_buf, "head_dim %d: a multiple of 8 up to a dimension this build of the library has, at most 128 below it:", head_dim);
  size_t n = std::strlen(error_buf);
  for (int j = 0; j < n_dims && n + 8 < sizeof error_buf; ++j) n += (size_t)std::snprintf(error_buf + n, sizeof error_buf - n, " %d", dims[j]);
  return -1;
}

}  // namespace

extern "C" int mlops_fbla_head_dim_supported(int head_dim) { return build_of(head_dim) >= 0; }

MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_decode_scratch_bytes)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_decode)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_images_bytes)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_cache_sizes)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_decode_scratch_bytes_for)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_prefill)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_prefill_at)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_decode_at)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_append_at)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_qkv_at)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_qkv_prefill_at)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_prefill_at_items)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_append_at_items)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_decode_at_items)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_qkv_at_items)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_qkv_prefill_at_items)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_item_call)
MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_item_access)

MLOPS_FBLA_IMPLEMENTATIONS(mlops_fbla_last_error)

namespace {
const decltype(&mlops_fbla_last_error) mlops_fbla_last_error_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_last_error)};
const decltype(&mlops_fbla_decode_scratch_bytes) mlops_fbla_decode_scratch_bytes_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_decode_scratch_bytes)};
const decltype(&mlops_fbla_decode) mlops_fbla_decode_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_decode)};
const decltype(&mlops_fbla_images_bytes) mlops_fbla_images_bytes_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_images_bytes)};
const decltype(&mlops_fbla_cache_sizes) mlops_fbla_cache_sizes_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_cache_sizes)};
const decltype(&mlops_fbla_decode_scratch_bytes_for) mlops_fbla_decode_scratch_bytes_for_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_decode_scratch_bytes_for)};
const decltype(&mlops_fbla_prefill) mlops_fbla_prefill_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_prefill)};
const decltype(&mlops_fbla_prefill_at) mlops_fbla_prefill_at_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_prefill_at)};
const decltype(&mlops_fbla_decode_at) mlops_fbla_decode_at_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_decode_at)};
const decltype(&mlops_fbla_append_at) mlops_fbla_append_at_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_append_at)};
const decltype(&mlops_fbla_qkv_at) mlops_fbla_qkv_at_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_qkv_at)};
const decltype(&mlops_fbla_qkv_prefill_at) mlops_fbla_qkv_prefill_at_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_qkv_prefill_at)};
const decltype(&mlops_fbla_prefill_at_items) mlops_fbla_prefill_at_items_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_prefill_at_items)};
const decltype(&mlops_fbla_append_at_items) mlops_fbla_append_at_items_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_append_at_items)};
const decltype(&mlops_fbla_decode_at_items) mlops_fbla_decode_at_items_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_decode_at_items)};
const decltype(&mlops_fbla_qkv_at_items) mlops_fbla_qkv_at_items_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_qkv_at_items)};
const decltype(&mlops_fbla_qkv_prefill_at_items) mlops_fbla_qkv_prefill_at_items_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_qkv_prefill_at_items)};
const decltype(&mlops_fbla_item_call) mlops_fbla_item_call_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_item_call)};
const decltype(&mlops_fbla_item_access) mlops_fbla_item_access_table[] = {MLOPS_FBLA_DIMS(MLOPS_FBLA_ENTRY_, mlops_fbla_item_access)};
}  // namespace

extern "C" size_t mlops_fbla_decode_scratch_bytes(const mlops_fbla_config *cfg) {
  if (!cfg) return 0;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return 0;
  return mlops_fbla_decode_scratch_bytes_table[i](cfg);
}

extern "C" mlops_fbla_status mlops_fbla_decode(const mlops_fbla_config *cfg, const uint16_t *q, const mlops_fbla_cache *cache, uint16_t *output, void *scratch, size_t scratch_bytes, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_decode_table[i](cfg, q, cache, output, scratch, scratch_bytes, stream);
}

extern "C" size_t mlops_fbla_images_bytes(const mlops_fbla_config *cfg) {
  if (!cfg) return 0;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return 0;
  return mlops_fbla_images_bytes_table[i](cfg);
}

extern "C" int mlops_fbla_cache_sizes(const mlops_fbla_config *cfg, mlops_fbla_sizes *out) {
  if (!cfg) return 0;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return 0;
  return mlops_fbla_cache_sizes_table[i](cfg, out);
}

extern "C" size_t mlops_fbla_decode_scratch_bytes_for(const mlops_fbla_config *cfg, int per_head) {
  if (!cfg) return 0;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return 0;
  return mlops_fbla_decode_scratch_bytes_for_table[i](cfg, per_head);
}

extern "C" mlops_fbla_status mlops_fbla_prefill(const mlops_fbla_config *cfg, int count, const uint16_t *q, const uint16_t *k, const uint16_t *v, const mlops_fbla_cache *cache, uint16_t *output, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_prefill_table[i](cfg, count, q, k, v, cache, output, stream);
}

extern "C" mlops_fbla_status mlops_fbla_prefill_at(const mlops_fbla_config *cfg, const int *length, const int *count, int max_count, const uint16_t *q, const uint16_t *k, const uint16_t *v, const mlops_fbla_cache *cache, uint16_t *output, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_prefill_at_table[i](cfg, length, count, max_count, q, k, v, cache, output, stream);
}

extern "C" mlops_fbla_status mlops_fbla_decode_at(const mlops_fbla_config *cfg, const int *length, const uint16_t *q, const mlops_fbla_cache *cache, uint16_t *output, void *scratch, size_t scratch_bytes, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_decode_at_table[i](cfg, length, q, cache, output, scratch, scratch_bytes, stream);
}

extern "C" mlops_fbla_status mlops_fbla_append_at(const mlops_fbla_config *cfg, const int *length, const uint16_t *k, const uint16_t *v, const mlops_fbla_cache *cache, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_append_at_table[i](cfg, length, k, v, cache, stream);
}

extern "C" mlops_fbla_status mlops_fbla_qkv_at(const mlops_fbla_config *cfg, const int *length, const mlops_fbla_token *token, const mlops_fbla_cache *cache, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_qkv_at_table[i](cfg, length, token, cache, stream);
}

extern "C" mlops_fbla_status mlops_fbla_qkv_prefill_at(const mlops_fbla_config *cfg, const int *length, const int *count, int max_count, const mlops_fbla_token *token, uint16_t *q_out, uint16_t *k_out, uint16_t *v_out, cudaStream_t stream) {
  if (!cfg) return MLOPS_FBLA_INVALID_VALUE;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return MLOPS_FBLA_INVALID_VALUE;
  return mlops_fbla_qkv_prefill_at_table[i](cfg, length, count, max_count, token, q_out, k_out, v_out, stream);
}

extern "C" int mlops_fbla_prefill_at_items(const mlops_fbla_config *cfg, const int *length, const int *count, int max_count, const uint16_t *q, const uint16_t *k, const uint16_t *v, const mlops_fbla_cache *cache, uint16_t *output, mlops_fbla_items *passes, int max) {
  if (!cfg) return -1;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return -1;
  const int n = mlops_fbla_prefill_at_items_table[i](cfg, length, count, max_count, q, k, v, cache, output, passes, max);
  for (int j = 0; j < n && j < max; ++j) passes[j].head_dim = dims[i];
  return n;
}

extern "C" int mlops_fbla_append_at_items(const mlops_fbla_config *cfg, const int *length, const uint16_t *k, const uint16_t *v, const mlops_fbla_cache *cache, mlops_fbla_items *passes, int max) {
  if (!cfg) return -1;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return -1;
  const int n = mlops_fbla_append_at_items_table[i](cfg, length, k, v, cache, passes, max);
  for (int j = 0; j < n && j < max; ++j) passes[j].head_dim = dims[i];
  return n;
}

extern "C" int mlops_fbla_decode_at_items(const mlops_fbla_config *cfg, const int *length, const uint16_t *q, const mlops_fbla_cache *cache, uint16_t *output, void *scratch, size_t scratch_bytes, int per_head, mlops_fbla_items *passes, int max) {
  if (!cfg) return -1;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return -1;
  const int n = mlops_fbla_decode_at_items_table[i](cfg, length, q, cache, output, scratch, scratch_bytes, per_head, passes, max);
  for (int j = 0; j < n && j < max; ++j) passes[j].head_dim = dims[i];
  return n;
}

extern "C" int mlops_fbla_qkv_at_items(const mlops_fbla_config *cfg, const int *length, const mlops_fbla_token *token, const mlops_fbla_cache *cache, mlops_fbla_items *passes, int max) {
  if (!cfg) return -1;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return -1;
  const int n = mlops_fbla_qkv_at_items_table[i](cfg, length, token, cache, passes, max);
  for (int j = 0; j < n && j < max; ++j) passes[j].head_dim = dims[i];
  return n;
}

extern "C" int mlops_fbla_qkv_prefill_at_items(const mlops_fbla_config *cfg, const int *length, const int *count, int max_count, const mlops_fbla_token *token, uint16_t *q_out, uint16_t *k_out, uint16_t *v_out, mlops_fbla_items *passes, int max) {
  if (!cfg) return -1;
  const int i = index_of(cfg->head_dim);
  if (i < 0) return -1;
  const int n = mlops_fbla_qkv_prefill_at_items_table[i](cfg, length, count, max_count, token, q_out, k_out, v_out, passes, max);
  for (int j = 0; j < n && j < max; ++j) passes[j].head_dim = dims[i];
  return n;
}

extern "C" int mlops_fbla_item_call(const mlops_fbla_items *p, char *out, size_t capacity) {
  if (!p) return -1;
  const int i = index_of(p->head_dim);
  if (i < 0) return -1;
  return mlops_fbla_item_call_table[i](p, out, capacity);
}

extern "C" int mlops_fbla_item_access(const mlops_fbla_items *passes, int npasses, int pass, int item, mlops_fbla_item_range *ranges, int max) {
  const int i = index_of(passes && pass >= 0 && pass < npasses ? passes[pass].head_dim : 0);
  if (i < 0) return -1;
  return mlops_fbla_item_access_table[i](passes, npasses, pass, item, ranges, max);
}

extern "C" const char *mlops_fbla_status_string(mlops_fbla_status status) {
  switch (status) {
    case MLOPS_FBLA_OK: return "ok";
    case MLOPS_FBLA_INVALID_VALUE: return "invalid value";
    case MLOPS_FBLA_CUDA_ERROR: return "cuda error";
    default: return "unknown";
  }
}

extern "C" const char *mlops_fbla_last_error(void) {
  const int d = last_dim;
  if (d == 0) return error_buf;
  for (int i = 0; i < n_dims; ++i) {
    if (dims[i] == d) return mlops_fbla_last_error_table[i]();
  }
  return error_buf;
}
