// SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
// Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
// The head dimension of one build of the implementation. Every translation unit of the implementation is compiled once per supported
// dimension (-DMLOPS_FBLA_D=n, default 128) with its names suffixed, so that the objects of different dimensions meet in no symbol;
// fbla_dispatch.cu has the public names and calls the one of cfg->head_dim. An executor that compiles the entries of the work items
// (mlops_fbla_items.h) includes this header with the same -DMLOPS_FBLA_D as the item's head_dim.
#ifndef MLOPS_FBLA_DIM_H
#define MLOPS_FBLA_DIM_H

#ifndef MLOPS_FBLA_D
#define MLOPS_FBLA_D 128
#endif

#define MLOPS_FBLA_CAT_(a, b) a##b
#define MLOPS_FBLA_CAT(a, b) MLOPS_FBLA_CAT_(a, b)
#define MLOPS_FBLA_SFX(name) MLOPS_FBLA_CAT(name, MLOPS_FBLA_CAT(_d, MLOPS_FBLA_D))

#define mlops_fbla_detail MLOPS_FBLA_SFX(mlops_fbla_detail)

// the public functions of this dimension (only where the implementation defines them)
#ifdef MLOPS_FBLA_IMPL
#define mlops_fbla_decode_scratch_bytes MLOPS_FBLA_SFX(mlops_fbla_decode_scratch_bytes)
#define mlops_fbla_decode_scratch_bytes_for MLOPS_FBLA_SFX(mlops_fbla_decode_scratch_bytes_for)
#define mlops_fbla_decode MLOPS_FBLA_SFX(mlops_fbla_decode)
#define mlops_fbla_images_bytes MLOPS_FBLA_SFX(mlops_fbla_images_bytes)
#define mlops_fbla_cache_sizes MLOPS_FBLA_SFX(mlops_fbla_cache_sizes)
#define mlops_fbla_prefill MLOPS_FBLA_SFX(mlops_fbla_prefill)
#define mlops_fbla_prefill_at MLOPS_FBLA_SFX(mlops_fbla_prefill_at)
#define mlops_fbla_decode_at MLOPS_FBLA_SFX(mlops_fbla_decode_at)
#define mlops_fbla_append_at MLOPS_FBLA_SFX(mlops_fbla_append_at)
#define mlops_fbla_qkv_at MLOPS_FBLA_SFX(mlops_fbla_qkv_at)
#define mlops_fbla_qkv_prefill_at MLOPS_FBLA_SFX(mlops_fbla_qkv_prefill_at)
#define mlops_fbla_prefill_at_items MLOPS_FBLA_SFX(mlops_fbla_prefill_at_items)
#define mlops_fbla_append_at_items MLOPS_FBLA_SFX(mlops_fbla_append_at_items)
#define mlops_fbla_decode_at_items MLOPS_FBLA_SFX(mlops_fbla_decode_at_items)
#define mlops_fbla_qkv_at_items MLOPS_FBLA_SFX(mlops_fbla_qkv_at_items)
#define mlops_fbla_qkv_prefill_at_items MLOPS_FBLA_SFX(mlops_fbla_qkv_prefill_at_items)
#define mlops_fbla_item_call MLOPS_FBLA_SFX(mlops_fbla_item_call)
#define mlops_fbla_item_access MLOPS_FBLA_SFX(mlops_fbla_item_access)
#define mlops_fbla_status_string MLOPS_FBLA_SFX(mlops_fbla_status_string)
#define mlops_fbla_last_error MLOPS_FBLA_SFX(mlops_fbla_last_error)
#endif  // MLOPS_FBLA_IMPL

#endif
