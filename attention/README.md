# mlops-attention

FBLA (Flash Block Attention) - compressed-KV FlashAttention prefill and decode for NVIDIA GPUs sm_61 .. sm_90 (DP4A; the prefill on tensor cores on sm_75 .. sm_89): a C API
([`include/`](include)) and a PyTorch package, `mlops.attention`. Every closed 128-token group is a 6-bit
per-channel affine quantization split into an always-read coarse plane and a selectively read fine plane;
the attention-sink group and the open group remain BF16. The format, arithmetic, kernels and full
measurements: [fbla/README.md](fbla/README.md).

| mode | coarse plane | fine plane | default refinement test | Qwen3-0.6B WikiText-2 loss vs BF16 SDPA (decode kernel) |
|---|---:|---:|---:|---:|
| `3+3` | 3 bits | 3 bits | `W_j > 3e-4` | +0.0013 (within noise) |
| `4+2` | 4 bits | 2 bits | `W_j > 1e-3` | +0.0014 (within noise) |

Here `W_j` is a 16-token block's normalized coarse-softmax mass. Decode reads the coarse planes and refines
only the blocks above the threshold; prefill, compute-bound, reads the full codes. One packed record is shared
by all 1, 2 or 4 query heads of a KV head.

## Install

Needs PyTorch (a CUDA build), the CUDA toolkit and a GPU sm_61 or newer. Nothing is downloaded.

```sh
pip install --no-index -f . mlops-attention     # from a release, beside the wheel
./setup.sh attention                            # from the sources (the mlops root)
```

The build targets the visible GPUs, or `MLOPS_ARCHS="61 89"`; other variables:
[`../build/torch_ext.py`](../build/torch_ext.py).

## Python

```python
import torch
from mlops.attention import append, decode, empty, encode, prefill
from mlops.positional import RoPE                # mlops-positional, installed on its own

rope = RoPE(128, base=1e6)                       # Qwen3's rotary embedding

# One layer.  q / k / v: after the projections (and Qwen3's q / k norm), [batch, heads, n, 128] BF16.
cache = empty(1, 8, 65536, mode="4+2")           # laid out for 65,536 tokens; the mode is fixed here
q, k = rope(q, k, layout="bhsd")                 # the prompt at positions 0 .. n - 1
y = prefill(q, k, v, cache)                      # [1, 16, n, 128]; call it per chunk for a long prompt

q1, k1 = rope(q1, k1, layout="bhsd", offset=t)   # a new token at position t: [1, 16, 1, 128], [1, 8, 1, 128]
append(cache, k1, v1)                            # the cache grows in place
y1 = decode(q1[:, :, 0], cache)                  # [1, 16, 128]
y1 = decode(q1[:, :, 0], cache, tau=1e-4)        # more refinement

cache = encode(k_all, v_all, mode="3+3", capacity=65536)  # or a cache from dense K / V
```

* **`encode(k, v, mode="3+3", capacity=None)`** takes BF16 `[batch, kv_heads, tokens, head_dim]` tensors (128 by default, see [Head dimensions](#head-dimensions)) and
  produces the documented packed cache. `mode` is `"3+3"` or `"4+2"`. `capacity` fixes the per-head strides
  for a growing cache; an inference engine normally writes this layout directly instead of repacking a dense
  cache.
* **`append(cache, k, v)`** adds `[batch, kv_heads, n, head_dim]` tokens in place, up to `capacity`. A full open group
  is quantized when the next token arrives, exactly as `encode` would; the result decodes bit-for-bit like a
  fresh `encode` of the same tokens.
* **`decode(q, cache, scale=0, tau=0)`** takes one BF16 query per query head, `[batch, q_heads, head_dim]`
  (`q_heads` a multiple of `kv_heads`). Zero scale means `1 / sqrt(head_dim)`; zero tau selects the mode's
  default. Scratch is allocated once per device and number of KV heads, then reused.
* **`empty(batch, kv_heads, capacity, mode="3+3", device="cuda", head_dim=128)`** is a zero-filled cache of 0 tokens. On the GPUs whose
  prefill runs on tensor cores it also holds the closed groups' attention images (34 KB per group and KV head and half of the head,
  `cache.images`), so that a chunked prefill builds each group's image once; the cache is otherwise the
  documented packed layout.
* **`prefill(q, k, v, cache, scale=0)`** appends the chunk's K / V like `append` and returns the causal
  attention of its queries over the whole cache (position `tokens + i` reads tokens `0 .. tokens + i`). Closed
  groups are read through the full 6-bit codes: prefill is compute-bound, so every block is refined (`decode`
  with `tau` -> 0) and both modes give the same output. On sm_75 .. sm_89 it runs on tensor cores, with one
  softmax block of 128 tokens a closed group (its output differs from `decode`'s, whose blocks have 16, within
  the BF16 rounding of the output); elsewhere on DP4A, with blocks of 16 as in decode. One streaming kernel, no
  score matrix, no scratch.
* The first 128 tokens and the currently open 128-token group are exact BF16. Closed groups use one BF16 base
  and step per channel and tensor, with a 6-bit code. Bases round down and steps round up, so all source values
  are representable without clipping.

## Quality and speed

On Qwen3-0.6B (WikiText-2, 16K contexts, 11,264 scored tokens, BF16 loss 2.784) both modes are within the noise
of BF16 attention (decode: 3+3 +0.0013, 4+2 +0.0014; tensor-core prefill -0.0013), as are llama.cpp's `q8_0` at
8.5 bits per element (+0.0011) and KIVI-4 (+0.0010); `q4_0` costs +0.20. On Qwen3-8B the cache is within ±0.002
of exact attention. Against flash-attn 2 on an L40S, decode is 2 .. 4.5× and tensor-core prefill 1.3 .. 1.9×
faster (an empty cache excepted: [docs/overview.md](docs/overview.md#performance)). On a GTX 1080 (Qwen3
geometry):

| | FBLA | baseline |
|---|---:|---:|
| decode, 16K context | 163 .. 193 us on random data, 102 .. 104 us at Qwen3's refinement rates | PyTorch BF16 SDPA 6.8 ms (35–42×) |
| decode, 256K context | 0.8 .. 1.0 ms on random data | PyTorch SDPA: out of memory |
| decode, 1M context | 5.2 ms, 249 GB/s (88 % of a device copy) | |
| prefill attention | 8.0 equivalent FP32 TFLOPS (4+2, 64K context) | PyTorch FP32 SDPA 2× slower (Qwen3 data) |
| Qwen3-8B-NVFP4 end to end, 16K context | 361 tokens/s prefill, 29.5 decode | llama.cpp 192 / 20.0 (KV `q8_0`) |

Full tables, methodology and the token-level comparison: [docs/overview.md](docs/overview.md); against
llama.cpp: [docs/llamacpp-compare.md](docs/llamacpp-compare.md); results by GPU:
[benches/table.md](benches/table.md), controlled runs with [`bench/run_bench.sh`](bench/run_bench.sh).

## Samples

| sample | what it shows |
|---|---|
| [`01_decode.py`](samples/01_decode.py) | `encode` and `decode`: shapes, the refinement threshold, error against exact attention, storage |
| [`02_streaming.py`](samples/02_streaming.py) | one preallocated cache for a whole generation: `prefill` of the prompt in chunks, then `append` + `decode` per token; checks both against exact attention and that the cache decodes exactly like a fresh encode |
| [`03_transformers.py`](samples/03_transformers.py) | FBLA inside a Hugging Face model through `AttentionInterface`: FBLA prefill and decode; greedy generation and teacher-forced KL against SDPA |
| [`04_generate.py`](samples/04_generate.py) | a complete generator without transformers' model: Qwen3 / Qwen2 / Llama from safetensors (BF16, or NVFP4 from ModelOpt such as `nvidia/Qwen3-8B-NVFP4`), RoPE from `mlops.positional`, NVFP4 linear layers (NVFP4EffMA), FBLA prefill + decode, layers streamed from host memory when the GPU is small; streamed text, tokens/s and cache size, `--attn sdpa` as the baseline |

Where it plugs in: FBLA replaces the KV cache and the attention over it. The attention function receives
q, k, v after the projections, the q / k norm and RoPE; prefill calls `prefill(q, k, v, cache)` on an `empty`
cache (or runs ordinary attention and writes the prompt's K / V with `encode`), every decode step appends the new
token's K / V with `append(cache, k, v)` and calls `decode(q, cache)`. Every cache write runs on the GPU
(`mlops_fbla_prefill`), and no BF16 cache is kept; an inference engine can also write the layout of
`mlops_fbla.h` from its own kernels.

## C / C++

[`include/mlops_fbla.h`](include/mlops_fbla.h) (all of the package: `mlops_attention.h`) specifies the cache
layout and API. `mlops_fbla_decode` takes raw device pointers, explicit scratch and a `cudaStream_t`, and
returns a status; `mlops_fbla_last_error()` describes failures. Scratch needs no initialization and is reusable
across calls and context lengths that fit it. `mlops_fbla_prefill` appends a chunk (and with q attends its
queries) on the same cache and needs no scratch. `mlops_fbla_decode_at` and `mlops_fbla_append_at` read the cache's
length from device memory: their launches do not depend on it, so a CUDA graph or a program queued ahead of the host
replays them as the cache grows. `mlops_fbla_prefill_at` is the prefill the same way: the chunk's start and count in
device memory, every launch sized by the chunk's ceiling alone (where the prefill runs on tensor cores its q non-null
needs the cache's `tc_images`, as `empty` above allocates). `head_stride` / `group_stride` place each (KV head, group) unit of the cache anywhere
in its arrays -- e.g. every layer's groups side by side, so a cache mapped group by group as it grows (virtual memory)
grows at one end. `mlops_fbla_cache_sizes` gives the bytes of every allocation of a cache for a configuration (planes,
metadata, the four exact planes, the tensor-core images), strides included.

[`include/mlops_fbla_items.h`](include/mlops_fbla_items.h) describes the same operations as passes of CTA-sized
work items. A plan supplies each pass's device entry, argument blob, grid, shared storage and register usage;
`mlops_fbla_item_access` reports its read/write ranges. Device-dependent positions use conservative envelopes,
which may overlap between items. An executor establishes release/acquire ordering and supplies a position policy
whose `ro` reads mutable inputs through coherent L2. Tensor-core split partials belong to the executor; the header
documents their sizes and entry arguments. `per_head = 0` describes decode with the ordinary API's occupancy;
a positive value fixes the number of coarse/refine CTAs per virtual KV head, and `mlops_fbla_decode_scratch_bytes_for`
sizes the scratch for it.

The entries are in `mlops_fbla_items.cuh`; compile them for the plan's `compute_<arch>` with C++17, ahead of time with
nvcc (`-gencode arch=compute_<arch>,code=sm_<the device's>`) or at run time with NVRTC (`--device-as-default-execution-space`).
An executor that generates its kernels' source may take each item's statements from `mlops_fbla_item_call`; one compiled
ahead of time calls the entries itself with the arguments by kind the header lists. The headers require the CUDA
toolkit's `include/` (CUDA 13 also `include/cccl`). `make install` includes the complete device-header tree under `include/mlops/` and a top-level
`mlops_fbla_items.cuh`, so installed consumers do not need a source checkout.

Decode refinement entries include their prefix capacity as the final template argument: `1` when
`Args.nslices == 1`, otherwise `MAX_SLICES`. Use `SmemRefine<QG, capacity>` or
`SmemRefine4Storage<capacity>` for their shared storage; `tests/test_items.cu` demonstrates executor generation.

## Build and test

```sh
make lib                # out/libmlops_attention.a: every architecture sm_61..sm_90
make test               # float64 API tests and bit-for-bit NVRTC item execution
./out/test_items --publication  # producer/consumer CTAs, with a deliberately primed readonly cache
./out/test_items --bench        # short decode passes: full grid, three persistent CTAs, one persistent CTA
MLOPS_BENCH_SHORT=1 MLOPS_BENCH_REPS=100 ./out/bench_fbla  # complete decode, 16..1024 tokens
make bench              # uncontrolled local run: 36 rows, traffic and NVML clocks
bench/run_bench.sh      # controlled board run; writes benches/<gpu>.md and benches/table.md
make install PREFIX=..  # headers, library, pkg-config file
pytest python/tests     # record layout, kernel vs model, capacity and exact-attention distance
```

Tests and benchmark use GPU `GPU` (default 0) and build for its architecture. Kernel formats are separate
objects compiled in parallel (`JOBS`); toolchain and architecture selection:
[`../build/arch.mk`](../build/arch.mk).

The item tests cover both formats, GQA 1/2/4/5/8, batch, strided caches and token inputs, chunk ceilings,
append-only operation, TC split/merge, multi-slice decode, and query/truncation of plans and access ranges.
They compare outputs and caches bit for bit, validate every range against its allocation, and check stores
against the declared ranges, including individual-item runs. Scalar dependencies are checked explicitly as well:
store coverage cannot detect a missing length/count read. `--bad-count` and `--omit-count-range` are negative
controls and must fail.
`--readonly-control` enables publication with deliberately incoherent input loads: a mismatch demonstrates the
problem, while exit 77 means no stale read was observed on that run and establishes no coherence guarantee.

## Head dimensions

The format's unit is a half of 128 channels. A head of 256 channels is two halves that share the softmax: a group's records are `k` of each sub-block's (the record of
sub-block j, half h is the (j k + h)-th), its metadata `k` KiB (half h at h KiB), the windows (sink, open group) hold the build's channels a row. q is quantized per
half; the scores of the halves add before the softmax and its weights apply to the V of every half. (The tensor-core prefill of 256 channels quantizes q once for the
whole head: its outputs agree with the decode's within the format's error, not bit for bit.)

`mlops_fbla_config.head_dim` is the channels of the rows of q, k, v and the output (0 is 128). The library has the dimensions of `DIMS` (default `128`;
`make lib DIMS="128 256"`, or `DIMS="128 256" ./setup.sh attention`): the build for a head is the multiple of 128 that holds it, and it serves every multiple of 8 up to it and
above the previous build. So `DIMS="128 256"` takes 8, 16, .. 256; a head is 8 .. 128 on the 128-build, 136 .. 256 on the 256-build (`mlops_fbla_head_dim_supported` tells
which). A head below its build's dimension needs no padding by the caller: its rows are `head_dim` channels, the library keeps the cache's channels past it 0 (the cache
is the build's size: 64 and 80 take a 128-channel cache, 192 a 256-channel one) and the softmax scale default is `1 / sqrt(head_dim)`. `scale` is the model's otherwise.

Builds of 384 and 512 channels do not exist: the decode's per-warp slots grow with the number of halves and pass the 48 KB of shared memory of a block on the
architectures without a larger one (`fbla_kernels.cuh`). A head of 256 takes at most two queries a warp (a ratio of 4 query heads to a KV head runs as two virtual KV heads),
and its tensor-core prefill is for sm_80 .. sm_89 (the DP4A prefill runs on every other card; `MLOPS_FBLA_TC_WIDE=0` forces it). Python: `mlops.attention.head_dim_supported(hd)`,
`empty(..., head_dim=hd)`; `encode` and the calls take the head dimension from the tensors. `bench_fbla` per head dimension: `MLOPS_BENCH_HD=128,256`.

## License

GNU AGPL v3 with the Linking and Attribution Exception ([NOTICE](../NOTICE)).
