# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
"""torch.optim front ends of the two kernels (``AdamW``: mlops_adamw; ``AdamWQAT``: mlops_adamw_qat, QATLinear's NVFP4 weights only), the NVFP4 layer
``QATLinear``, ``split_params(model)`` -> (dense parameters, QAT parameters) and ``to_e4m3(q)`` (export); each class is described at its definition.
Use: ``dense, qat = split_params(model); opt = AdamW(dense, lr=1e-3); opt_qat = AdamWQAT(qat, lr=1e-3, weight_decay=0.1)``, then step both after backward()."""
import warnings
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from . import _C

_DENSE = (torch.bfloat16, torch.float16, torch.float32)
_ACTS = ("exact", "int8", "nvfp4", "auto")
_FP8_MAX = {torch.float8_e5m2: 57344.0, torch.float8_e4m3fn: 448.0}
_SCALE_DTYPES = ("e4m3", "ue5m3")


def _fp8_encode(grad: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """(grad * s rounded to ``dtype``, 1 / s as a float32 scalar tensor on grad's device), s mapping the tensor's amax to the format's maximum. The
    scale stays on the device: nothing is read back, so the backward that calls this can be captured in a CUDA graph."""
    amax = grad.abs().amax()
    s = torch.where(amax > 0, _FP8_MAX[dtype] / amax, torch.ones_like(amax))
    return (grad * s).to(dtype), 1.0 / s


def _flat(q):
    """An nvfp4effma.NVFP4Tensor as the extension takes it."""
    return q.data, q.scales.view(torch.uint8), q.global_scale, q.flags, q.scale_max


def to_e4m3(q):
    """``q``, an nvfp4effma.NVFP4Tensor with UE5M3 block scales, as the same values bit for bit with E4M3 scales: the NVFP4 of Transformer Engine,
    cuBLASLt's FP4 GEMM and ModelOpt. If a value would change, ``q`` is returned unchanged, still UE5M3, with a warning: check ``.ue5m3`` on the result.
    E4M3 tensors are returned as they are."""
    # the formats share their 3 mantissa bits, so dividing a row's scales and multiplying its global by one power of two -- the one putting the row's largest
    # scale (the tensor's, for a per-tensor global) in E4M3's top binade -- is exact for every scale it leaves at 2^-6 or above, and for smaller ones on
    # E4M3's subnormal grid; a value changes when a row's scales grew apart in training by more than E4M3 spans (about 16 binades)
    if not q.ue5m3:
        return q
    import nvfp4effma
    from .reference import dec_ue5m3
    lin = q.with_scale_layout(False)
    rows, nb = q.rows, q.cols // 16
    s = dec_ue5m3(lin.scales.view(torch.uint8).reshape(-1, lin.scales.shape[-1])[:rows, :nb])
    top = s.amax(1) if q.per_row else s.amax().expand(rows)
    m, e = torch.frexp(top)                                            # top = m 2^e, m in [0.5, 1)
    j = torch.where(top > 0, torch.where(m <= 0.875, e - 9, e - 8), torch.zeros_like(e))  # 448 = 0.875 2^9
    s2 = torch.ldexp(s, -j[:, None].float())
    e8 = s2.to(torch.float8_e4m3fn)
    if not torch.equal(e8.float(), s2):
        return _not_e4m3(q, "its block scales grew apart in training by more binades than E4M3 spans")
    jg = (j if q.per_row else j[:1]).float()
    old = q.scale_max or 114688
    new = old if old in (256, 448) else 448                            # new / old: 1 or 2^-8, exact
    g = q.global_scale if q.global_scale is not None else torch.ones(1, device=s.device)
    g = torch.ldexp(g, jg) * (new / old) if q.global_is_amax else torch.ldexp(g, jg)
    kw = dict(amax=g) if q.global_is_amax else dict(global_scale=g)
    out = nvfp4effma.NVFP4Tensor(q.data.reshape(rows, -1), e8, scale_max=new if q.global_is_amax else 0, cols=q.cols,
                                 **kw).with_scale_layout(q.swizzled)
    if not torch.equal(out.dequantize(torch.float32), q.dequantize(torch.float32)):
        return _not_e4m3(q, "the global would be rounded")
    return out


def _not_e4m3(q, why: str):
    warnings.warn(f"to_e4m3: kept as is, with UE5M3 block scales -- NOT E4M3: {why}. E4M3 would change the "
                  f"weights; nvfp4effma runs it as it is, Blackwell's native NVFP4 cannot.", stacklevel=3)
    return q


def _scale_dtype(scale_dtype: Optional[str], four_over_six: Optional[str]) -> str:
    """None -> UE5M3, or E4M3 with 4over6 (Transformer Engine's 4over6 is an E4M3 recipe)."""
    if scale_dtype is None:
        return "e4m3" if four_over_six else "ue5m3"
    if scale_dtype not in _SCALE_DTYPES:
        raise ValueError(f"scale_dtype must be 'e4m3' or 'ue5m3', got {scale_dtype!r}")
    if scale_dtype == "ue5m3" and four_over_six:
        raise ValueError("four_over_six needs E4M3 scales (scale_dtype='e4m3' or None)")
    return scale_dtype


def _init_qat(w: torch.Tensor, state: torch.Tensor, four_over_six: Optional[str], scale_dtype: str):
    """The NVFP4 weight of a QAT state: ``w`` quantized by nvfp4effma.quantize (1x16 blocks, E4M3 or UE5M3
    scales, amax global: Transformer Engine's current scaling, optionally 4over6), then ``state`` initialized
    from ``w`` and it (mlops_adamw_qat_init_quantized). The NVFP4 tensor is part of the state from then on."""
    import nvfp4effma
    w = w.contiguous()
    q = nvfp4effma.quantize(w, four_over_six=four_over_six, scale_dtype=scale_dtype)
    _C.qat_init_quantized(w, state, *_flat(q))
    return q


class _QATParameterType(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, nn.Parameter) and getattr(obj, "_mlops_qat", False)


class QATParameter(metaclass=_QATParameterType):
    """Handle of an NVFP4 weight for autograd and torch.optim: a plain ``nn.Parameter`` (not a subclass, so torch.compile traces it as the tensor it is)
    of shape [out, in], float32, one element of storage (zero strides), marked as a handle (``isinstance(p, QATParameter)`` tells); the weight itself is
    ``.layer``'s NVFP4 tensor. dL/dq for the dequantized weight is ``.grad`` (float32) or, for an FP8 ``grad_dtype``, ``.grad_fp8`` = (FP8 bytes,
    grad_scale: a float32 scalar tensor on the device): torch refuses an FP8 ``.grad`` on a float32 tensor."""

    @staticmethod
    def placeholder(rows: int, cols: int, device) -> nn.Parameter:
        p = nn.Parameter(torch.zeros(1, device=device).expand(rows, cols), requires_grad=True)
        p._mlops_qat, p.grad_fp8 = True, None
        return p


def _act_mode(act: str, rows: int) -> str:
    """The activation format nvfp4effma.linear uses for ``act`` on ``rows`` rows ("auto": exact for up to AUTO_EXACT_MAX_ROWS rows, int8 beyond)."""
    import nvfp4effma
    return ("exact" if rows <= nvfp4effma.AUTO_EXACT_MAX_ROWS else "int8") if act == "auto" else act


class _NVFP4LinearFn(torch.autograd.Function):
    """y = A(x) @ q.T, q the NVFP4 weight, A(x) the activations as the GEMM reads them: x itself ("exact", W4A16, in x's dtype), int8 with an FP32
    scale per 16 values ("int8", W4A8) or NVFP4 ("nvfp4", W4A4). Backward exact for that product: grad_q = gy.T @ A(x); grad_x = gy @ q, straight
    through A. A(x) is what is kept for the backward (4 / 2 / 1.25 / 0.5625 B per value)."""

    @staticmethod
    def forward(ctx, x, handle, layer):
        import nvfp4effma
        w = layer.nvfp4_weight()
        x2 = x.reshape(-1, layer.in_features).contiguous()
        mode = _act_mode(layer.act, x2.shape[0])
        if mode == "exact":
            y = nvfp4effma.linear(x2, w, act="exact")
            ctx.save_for_backward(x2)
        elif mode == "int8":
            # nvfp4effma.linear(act="int8") in two calls, so the quantized activations can be kept
            xq = nvfp4effma.quantize_int8(x2)
            y = nvfp4effma.linear(xq, w)
            ctx.save_for_backward(xq.data, xq.scales)
        else:
            ctx.xq = nvfp4effma.quantize(x2)
            y = nvfp4effma.linear(ctx.xq, w, out_dtype=x.dtype)
        ctx.mode, ctx.layer, ctx.x_shape, ctx.x_dtype = mode, layer, x.shape, x.dtype
        return y.reshape(*x.shape[:-1], layer.out_features)

    @staticmethod
    def backward(ctx, gy):
        layer = ctx.layer
        n, k = layer.out_features, layer.in_features
        gy2 = gy.reshape(-1, n).float()
        chunk_rows = layer.backward_chunk_rows
        chunked = chunk_rows is not None and n > chunk_rows
        grad_q = gx = None
        if ctx.needs_input_grad[1]:
            if ctx.mode == "exact":
                (x2,) = ctx.saved_tensors
                xa = x2.float()
            elif ctx.mode == "int8":
                xq, xs = ctx.saved_tensors
                xa = (xq.float().view(-1, k // 16, 16) * xs.view(-1, k // 16, 1)).view(-1, k)
            else:
                xa = ctx.xq.dequantize(torch.float32)
                ctx.xq = None  # assignment, not del: Dynamo (torch.compile fullgraph) does not trace __delattr__ on a ctx
            grad_q = _linear_wgrad(layer, gy2, xa, chunk_rows) if chunked else _deliver_grad(layer, gy2.t() @ xa)
            del xa
        if ctx.needs_input_grad[0]:
            if chunked:
                # Split the reduction over output rows, but accumulate in FP32 and cast only once.
                # addmm_ avoids a second full [tokens, in_features] temporary per chunk.
                for start in range(0, n, chunk_rows):
                    end = min(start + chunk_rows, n)
                    q = layer._nvfp4_weight_rows(slice(start, end)).dequantize(torch.float32)
                    if start == 0:
                        gx = gy2[:, start:end] @ q
                    else:
                        gx.addmm_(gy2[:, start:end], q)
                    del q
            else:
                gx = gy2 @ layer.nvfp4_weight().dequantize(torch.float32)
            gx = gx.reshape(ctx.x_shape).to(ctx.x_dtype)
        return gx, grad_q, None


def _l2_chunk_rows(device, in_features):
    """``backward_chunk_rows="auto"``: the rows of a dequantized FP32 chunk [rows, in_features] that fill half of the GPU's L2 (a multiple of 16, the block
    size; the other half holds the gy / x tiles and the products). The chunk is then written once and read back from L2, not DRAM, by every token tile of the
    dgrad GEMM that reuses it. Static device data: nothing is read back. 256 for a layer not on a CUDA device."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return 256
    l2 = torch.cuda.get_device_properties(dev).L2_cache_size
    return max(16, l2 // 2 // (4 * in_features) // 16 * 16)


def _linear_wgrad(layer, gy, xa, chunk_rows):
    """Bound FP32 weight-gradient scratch to output-row chunks (the dense result, if requested, is unavoidable).

    FP8 uses two GEMM passes: first find ONE global amax of the accumulated gradient, then recompute and encode
    directly into the final FP8 storage. This keeps _deliver_grad semantics: add the OLD decoded FP8 gradient
    in FP32 before computing the new scale, not a scale per chunk or an unquantized microbatch sum. The old
    bytes are never overwritten while either pass reads them. All scale arithmetic stays on the device.
    """
    n, k = layer.out_features, layer.in_features
    if layer.grad_dtype is None:
        grad = torch.empty((n, k), dtype=torch.float32, device=gy.device)
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            grad[start:end] = gy[:, start:end].t() @ xa
        return grad

    old = layer.weight.grad_fp8

    def accumulated_chunk(start, end):
        grad = gy[:, start:end].t() @ xa
        if old is not None:
            g8, gs = old
            grad += g8[start:end].float() * gs
        return grad

    amax = torch.zeros((), dtype=torch.float32, device=gy.device)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        grad = accumulated_chunk(start, end)
        amax = torch.maximum(amax, grad.abs().amax())
        del grad
    # Keep exactly _fp8_encode's scale formula (including zero / nonfinite behavior).
    s = torch.where(amax > 0, _FP8_MAX[layer.grad_dtype] / amax, torch.ones_like(amax))
    encoded = torch.empty((n, k), dtype=layer.grad_dtype, device=gy.device)
    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        grad = accumulated_chunk(start, end)
        encoded[start:end] = (grad * s).to(layer.grad_dtype)
        del grad
    layer.weight.grad_fp8 = encoded, 1.0 / s
    return None


class QATLinear(nn.Module):
    """Bias-free linear layer with an NVFP4 weight [out_features, in_features] trained by AdamWQAT; in_features a multiple of 64 (NVFP4EffMA's GEMM).
    The weight is initialized from ``weight`` if given (any dense dtype, not kept), else from N(0, init_std^2); the output has x's dtype. Forward is
    NVFP4EffMA's GEMM, backward uses FP32 products of its operands. ``backward_chunk_rows`` (opt-in, default None; "auto": a chunk that fits half of the GPU's L2) bounds dequantized weight and
    weight-gradient scratch along output rows; None uses the original full-matrix backward. Chunking changes dgrad's summation order
    (not bit-identical); GEMM tiling may also change last-bit wgrad rounding. FP8 gradients require two wgrad passes for one global scale.
    Saved activations, their FP32 backward decode and the FP32 input gradient are not chunked. The NVFP4 tensor and optimizer state
    are module buffers (``state_dict`` saves them)."""

    def __init__(self, in_features: int, out_features: int, weight: Optional[torch.Tensor] = None,
                 init_std: float = 0.02, four_over_six: Optional[str] = None, scale_dtype: Optional[str] = None,
                 grad_dtype: Optional[torch.dtype] = None, act: str = "exact", device="cuda",
                 backward_chunk_rows: Optional[int] = None):
        super().__init__()
        if in_features % 64:
            raise ValueError(f"in_features ({in_features}) must be a multiple of 64 (NVFP4EffMA's GEMM)")
        # act: how the activations enter the GEMM, as in nvfp4effma.linear -- "exact" (W4A16, x in its own bfloat16 / float16 / float32), "int8"
        # (W4A8, DP4A from sm_61), "nvfp4" (W4A4) or "auto" (exact up to 2 rows, int8 beyond)
        if act not in _ACTS:
            raise ValueError(f"act must be one of {_ACTS}, got {act!r}")
        self.act = act
        if backward_chunk_rows == "auto":
            backward_chunk_rows = _l2_chunk_rows(device, in_features)
        if backward_chunk_rows is not None and (type(backward_chunk_rows) is not int or backward_chunk_rows < 1):
            raise ValueError(f"backward_chunk_rows must be a positive integer, 'auto' or None, got {backward_chunk_rows!r}")
        self.backward_chunk_rows = backward_chunk_rows
        # grad_dtype: None (float32 weight.grad) or torch.float8_e5m2 / torch.float8_e4m3fn (weight.grad_fp8, amax-scaled)
        if grad_dtype is not None and grad_dtype not in _FP8_MAX:
            raise ValueError(f"grad_dtype must be None, torch.float8_e5m2 or torch.float8_e4m3fn, got {grad_dtype}")
        # four_over_six: None / "mae" / "mse", Transformer Engine's 4over6 scale selection for the initial quantization
        if four_over_six not in (None, "mae", "mse"):
            raise ValueError(f"four_over_six must be None, 'mae' or 'mse', got {four_over_six!r}")
        self.in_features, self.out_features, self.grad_dtype = in_features, out_features, grad_dtype
        # scale_dtype: the block scales, "ue5m3" (unsigned, 2^-17 .. 114688: every block scale can grow 256x during training) or "e4m3" (NVFP4 as
        # Transformer Engine stores it: 8x, then the block's largest weights saturate); None is "ue5m3", or "e4m3" with four_over_six (an E4M3 recipe).
        scale_dtype = _scale_dtype(scale_dtype, four_over_six)
        # the two train bit-identically until an E4M3 scale would leave its range; to_e4m3 converts for export; the format is saved with state_dict
        # (the nvfp4_format buffer; checkpoints without it are E4M3)
        dev = torch.device(device)
        if weight is None:
            weight = torch.empty(out_features, in_features, device=dev).normal_(std=init_std)
        if tuple(weight.shape) != (out_features, in_features):
            raise ValueError(f"weight must be [{out_features}, {in_features}], got {tuple(weight.shape)}")
        # zeros, not empty: the kernel's scratch and padding bytes are saved with state_dict and must be deterministic
        state = torch.zeros(_C.qat_state_bytes(out_features, in_features), dtype=torch.uint8, device=dev)
        q = _init_qat(weight.to(dev), state, four_over_six, scale_dtype)
        self.register_buffer("nvfp4_data", q.data)
        self.register_buffer("nvfp4_scales", q.scales.view(torch.uint8))
        # the amax as 4 bytes: a module dtype cast (model.half()) must not touch it
        self.register_buffer("nvfp4_amax", q.global_scale.view(torch.uint8))
        self.register_buffer("qat_state", state)
        # (UE5M3?, scale_max): how the bytes decode, saved with them; read back on load
        self.register_buffer("nvfp4_format", torch.tensor([scale_dtype == "ue5m3", q.scale_max], dtype=torch.int32,
                                                          device=dev))
        self._scale_max, self.scale_dtype = q.scale_max, scale_dtype
        self.weight = QATParameter.placeholder(out_features, in_features, dev)
        self.weight.layer = self

    def _apply(self, fn, recurse=True):
        # buffers follow device moves (uint8: dtype casts leave them alone); the weight stays a float32
        # one-element placeholder whatever fn did to it
        super()._apply(fn, recurse)
        self.weight.data = torch.zeros(1, device=self.nvfp4_data.device).expand(self.out_features, self.in_features)
        if self.weight.grad_fp8 is not None:
            g8, gs = self.weight.grad_fp8
            self.weight.grad_fp8 = (g8.to(self.nvfp4_data.device), gs.to(self.nvfp4_data.device) if torch.is_tensor(gs) else gs)
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        for name, buf in self._buffers.items():  # the weight is these buffers; the placeholder is not saved
            destination[prefix + name] = buf if keep_vars else buf.detach()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "nvfp4_data" in state_dict and prefix + "nvfp4_format" not in state_dict:
            # a checkpoint from before UE5M3: E4M3 scales, scale_max as this layer's 4over6 setting has it
            state_dict[prefix + "nvfp4_format"] = torch.tensor([0, 0 if self.scale_dtype == "ue5m3" else self._scale_max],
                                                               dtype=torch.int32)
        w = self._parameters.pop("weight")
        try:
            super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        finally:
            self._parameters["weight"] = w
        ue, smax = self.nvfp4_format.tolist()
        self.scale_dtype, self._scale_max = ("ue5m3" if ue else "e4m3"), smax

    def nvfp4_weight(self):
        """The NVFP4 tensor the forward reads (views of this module's buffers)."""
        return self._nvfp4_weight_rows(slice(None))

    def _nvfp4_weight_rows(self, rows):
        # QAT weights have linear block scales and one tensor-global amax. Slice BOTH packed arrays,
        # retaining that amax and the scale recipe: re-quantizing a slice would change the weight.
        import nvfp4effma
        return nvfp4effma.NVFP4Tensor(self.nvfp4_data[rows], self.nvfp4_scales[rows],
                                      amax=self.nvfp4_amax.view(torch.float32), scale_max=self._scale_max,
                                      ue5m3=self.scale_dtype == "ue5m3")

    def dequantized(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """The weight as a dense ``[out_features, in_features]`` tensor of ``dtype`` (the NVFP4 values, rounded once), for a layer whose weight a
        dense computation uses (e.g. an elementwise function of it): its gradient goes to the NVFP4 weight like ``forward``'s (``AdamWQAT``)."""
        return _DequantizeFn.apply(self.weight, self, dtype)

    def _flat(self):
        return _flat(self.nvfp4_weight())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _NVFP4LinearFn.apply(x, self.weight, self)

    def extra_repr(self):
        g = "" if self.grad_dtype is None else f", grad_dtype={self.grad_dtype}"
        s = ", UE5M3 scales" if self.scale_dtype == "ue5m3" else ""
        return f"in_features={self.in_features}, out_features={self.out_features}, NVFP4{s}, act={self.act}{g}"


class _DequantizeFn(torch.autograd.Function):
    """w = the dequantized NVFP4 weight; the gradient of w is the gradient of the NVFP4 weight, as for ``QATLinear.forward``."""

    @staticmethod
    def forward(ctx, handle, layer, dtype):
        ctx.layer = layer
        return layer.nvfp4_weight().dequantize(dtype)

    @staticmethod
    def backward(ctx, gw):
        return _deliver_grad(ctx.layer, gw.float().contiguous()), None, None


class _GroupedNVFP4LinearFn(torch.autograd.Function):
    """y_g = A(x)_g @ q_g.T for every group g (the rows seg[g]:seg[g + 1]) in one launch of nvfp4effma.grouped_linear, q_g the NVFP4 weight of group g,
    A(x) the activations as the GEMM reads them (as in ``_NVFP4LinearFn``: x itself, int8 or NVFP4). Backward exact for that product, group by group,
    on the device (mlops_qat_grouped_dgrad / _wgrad): grad_q_g = gy_g.T @ A(x)_g, grad_x_g = gy_g @ q_g, straight through A. The row counts stay on the
    device in both directions: no host synchronization, so forward and backward can be captured in a CUDA graph."""

    @staticmethod
    def forward(ctx, x, handle, layer, seg):
        import nvfp4effma
        w = layer.nvfp4_weight()
        x2 = x.reshape(-1, layer.in_features).contiguous()
        mode = "int8" if layer.act == "auto" else layer.act  # the groups' row counts are not known on the host
        if mode == "exact":
            y = nvfp4effma.grouped_linear(x2, w, seg, layer.groups, act="exact")
            ctx.save_for_backward(x2, seg)
        elif mode == "int8":
            xq = nvfp4effma.quantize_int8(x2)
            y = nvfp4effma.grouped_linear(xq, w, seg, layer.groups)
            ctx.save_for_backward(xq.data, xq.scales, seg)
        else:
            ctx.xq = nvfp4effma.quantize(x2)
            y = nvfp4effma.grouped_linear(ctx.xq, w, seg, layer.groups, out_dtype=x.dtype)
            ctx.save_for_backward(seg)
        ctx.mode, ctx.layer, ctx.x_shape, ctx.x_dtype = mode, layer, x.shape, x.dtype
        return y.reshape(*x.shape[:-1], layer.group_out_features)

    @staticmethod
    def backward(ctx, gy):
        layer = ctx.layer
        g, n, k = layer.groups, layer.group_out_features, layer.in_features
        gy2 = gy.reshape(-1, n).contiguous()
        c = layer.backward_chunk_rows
        chunked = c is not None and layer.out_features > c
        grad_q = gx = None
        if ctx.needs_input_grad[1]:
            if ctx.mode == "exact":
                xa, seg = ctx.saved_tensors
            elif ctx.mode == "int8":
                xq, xs, seg = ctx.saved_tensors
                xa = (xq.float().view(-1, k // 16, 16) * xs.view(-1, k // 16, 1)).view(-1, k)
            else:
                (seg,) = ctx.saved_tensors
                xa = ctx.xq.dequantize(torch.float32)
                ctx.xq = None  # assignment, not del: Dynamo (torch.compile fullgraph) does not trace __delattr__ on a ctx
            grad_q = (_grouped_wgrad(layer, gy2, xa, seg, c) if chunked else
                      _deliver_grad(layer, torch.ops.mlops_optim.grouped_wgrad(gy2, xa, seg, g)))
            del xa
        else:
            seg = ctx.saved_tensors[-1]
        if ctx.needs_input_grad[0]:
            if chunked:
                gx = torch.zeros((gy2.shape[0], k), dtype=torch.float32, device=gy.device)
                for group, start, end, offset in _grouped_chunks(layer, c):
                    q = layer._nvfp4_weight_rows(slice(start, end)).dequantize(torch.float32)
                    # One group's output columns, device segment boundaries, no zero-padded weight or gy.
                    torch.ops.mlops_optim.grouped_dgrad_chunk(gy2, q, seg, group, offset, gx)
                    del q
                gx = gx.to(ctx.x_dtype)
            else:
                q = layer.nvfp4_weight().dequantize(torch.float32)
                gx = torch.ops.mlops_optim.grouped_dgrad(gy2, q, seg, g, ctx.x_dtype)
            gx = gx.reshape(ctx.x_shape)
        return gx, grad_q, None, None


def _grouped_chunks(layer, chunk_rows):
    # Only static weight dimensions are inspected on the host. Each chunk is a contiguous slice of
    # the STACKED weight and belongs to one group; even groups with no tokens follow the same schedule.
    n = layer.group_out_features
    for group in range(layer.groups):
        for offset in range(0, n, chunk_rows):
            start = group * n + offset
            yield group, start, group * n + min(offset + chunk_rows, n), offset


def _grouped_wgrad(layer, gy, xa, seg, chunk_rows):
    n, k = layer.out_features, layer.in_features
    old = layer.weight.grad_fp8

    def accumulated_chunk(group, start, end, offset):
        grad = torch.ops.mlops_optim.grouped_wgrad_chunk(gy, xa, seg, group, offset, end - start)
        if layer.grad_dtype is not None and old is not None:
            g8, gs = old
            grad += g8[start:end].float() * gs
        return grad

    if layer.grad_dtype is None:
        grad = torch.empty((n, k), dtype=torch.float32, device=gy.device)
        for args in _grouped_chunks(layer, chunk_rows):
            _, start, end, _ = args
            grad[start:end] = accumulated_chunk(*args)
        return grad

    # As for _linear_wgrad: reduce ALL groups/chunks before encoding ANY chunk; preserve old bytes
    # until both passes finish. Empty groups still contribute their accumulated OLD gradients.
    amax = torch.zeros((), dtype=torch.float32, device=gy.device)
    for args in _grouped_chunks(layer, chunk_rows):
        grad = accumulated_chunk(*args)
        amax = torch.maximum(amax, grad.abs().amax())
        del grad
    s = torch.where(amax > 0, _FP8_MAX[layer.grad_dtype] / amax, torch.ones_like(amax))
    encoded = torch.empty((n, k), dtype=layer.grad_dtype, device=gy.device)
    for args in _grouped_chunks(layer, chunk_rows):
        _, start, end, _ = args
        grad = accumulated_chunk(*args)
        encoded[start:end] = (grad * s).to(layer.grad_dtype)
        del grad
    layer.weight.grad_fp8 = encoded, 1.0 / s
    return None


def _deliver_grad(layer, grad_q):
    """grad_q as the layer's optimizer takes it: float32 as it is, or encoded into FP8 (``weight.grad_fp8``, summed over backwards)."""
    if layer.grad_dtype is None:
        return grad_q
    h = layer.weight
    if h.grad_fp8 is not None:
        g8, gs = h.grad_fp8
        grad_q += g8.float() * gs
    h.grad_fp8 = _fp8_encode(grad_q, layer.grad_dtype)
    return None


class QATGroupedLinear(QATLinear):
    """``groups`` bias-free NVFP4 linear layers (mixture-of-experts weights) in one: the weights ``[groups, out_features, in_features]`` are
    stored stacked as one NVFP4 tensor ``[groups * out_features, in_features]`` with one amax and one AdamWQAT state, trained in place like
    ``QATLinear`` (same buffers, ``state_dict``, ``AdamWQAT``). ``forward(x, seg)``: ``x`` ``[rows, in_features]`` grouped by layer, the rows of
    layer ``g`` being ``seg[g]:seg[g + 1]`` (``seg``: int32 ``[groups + 1]`` on the device, ``seg[0] = 0``, ``seg[groups] == rows``); the forward is
    one launch of nvfp4effma.grouped_linear; backward uses grouped FP32 kernels, none reading the counts on the host (no
    synchronization: the layer can be captured in a CUDA graph). ``act`` as for ``QATLinear`` (``"auto"`` is ``"int8"``: the groups' row counts are not
    known on the host). ``backward_chunk_rows`` as for ``QATLinear``: at most that many stacked weight rows of scratch,
    one group at a time; FP8 uses two passes and ONE global scale across all groups. None retains the full backward. ``weight`` (optional): ``[groups, out_features, in_features]`` or stacked, any dense dtype. in_features a multiple of 64."""

    def __init__(self, groups: int, in_features: int, out_features: int, weight: Optional[torch.Tensor] = None,
                 init_std: float = 0.02, four_over_six: Optional[str] = None, scale_dtype: Optional[str] = None,
                 grad_dtype: Optional[torch.dtype] = None, act: str = "int8", device="cuda",
                 backward_chunk_rows: Optional[int] = None):
        if groups < 1:
            raise ValueError(f"groups must be positive, got {groups}")
        if weight is not None:
            if weight.numel() != groups * out_features * in_features:
                raise ValueError(f"weight must hold {groups} x [{out_features}, {in_features}], got {tuple(weight.shape)}")
            weight = weight.reshape(groups * out_features, in_features)
        super().__init__(in_features, groups * out_features, weight=weight, init_std=init_std, four_over_six=four_over_six,
                         scale_dtype=scale_dtype, grad_dtype=grad_dtype, act=act, device=device, backward_chunk_rows=backward_chunk_rows)
        self.groups, self.group_out_features = groups, out_features

    def forward(self, x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        if seg.dtype != torch.int32 or seg.shape != (self.groups + 1,):
            raise ValueError(f"seg must be an int32 tensor [{self.groups + 1}], got {seg.dtype} {tuple(seg.shape)}")
        return _GroupedNVFP4LinearFn.apply(x, self.weight, self, seg)

    def extra_repr(self):
        return f"groups={self.groups}, " + super().extra_repr().replace(f"out_features={self.out_features}", f"out_features={self.group_out_features}")


def split_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[QATParameter]]:
    """(dense parameters, QAT parameters) of a model, each parameter once."""
    dense, qat, seen = [], [], set()
    for p in model.parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (qat if isinstance(p, QATParameter) else dense).append(p)
    return dense, qat


def _check_betas(lr, betas, eps, weight_decay):
    if lr < 0 or eps < 0 or weight_decay < 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
        raise ValueError(f"invalid hyperparameters: lr={lr}, betas={betas}, eps={eps}, weight_decay={weight_decay}")


class AdamW(torch.optim.Optimizer):
    """AdamW (decoupled weight decay) on dense CUDA parameters: bfloat16 / float16 / float32 parameters and
    gradients, FP32 moments, one fused mlops_adamw call per parameter. NVFP4 weights (QATParameter) are
    refused: they belong to AdamWQAT."""

    def __init__(self, params: Iterable, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def add_param_group(self, param_group: dict):
        super().add_param_group(param_group)  # the checks run here, so later add_param_group calls get them too
        g = self.param_groups[-1]
        try:
            _check_betas(g["lr"], g["betas"], g["eps"], g["weight_decay"])
        except ValueError:
            self.param_groups.pop()
            raise
        for p in g["params"]:
            if isinstance(p, QATParameter):
                self.param_groups.pop()
                raise TypeError("AdamW: an NVFP4 QATParameter belongs to AdamWQAT (see split_params)")
            if not p.is_cuda or p.dtype not in _DENSE or not p.is_contiguous():
                self.param_groups.pop()
                raise TypeError(f"AdamW: parameters must be contiguous CUDA bfloat16 / float16 / float32 tensors, "
                                f"got {p.dtype} on {p.device}{'' if p.is_contiguous() else ' (non-contiguous)'}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("AdamW: sparse gradients are not supported")
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.contiguous_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32, memory_format=torch.contiguous_format)
                st["step"] += 1
                grad = p.grad if p.grad.dtype in _DENSE else p.grad.float()
                torch.ops.mlops_optim.adamw(p, grad.contiguous(), st["exp_avg"], st["exp_avg_sq"], g["lr"], b1, b2, g["eps"],
                         g["weight_decay"], st["step"], True, 1.0)
        return loss


class AdamWQAT(torch.optim.Optimizer):
    """mlops_adamw_qat on the NVFP4 weights of QATLinear layers (QATParameter): no master copy, 5 B of state per weight + 8 per 16-weight block, kept in
    the layer's buffers. Gradients: ``p.grad`` (float32) or ``p.grad_fp8`` = (float8_e5m2 / float8_e4m3fn bytes, grad_scale) from an FP8 ``grad_dtype``.
    ``scale_z``: significance and CUSUM threshold of the block-scale moves, in null std devs; ``seed``: the stochastic-rounding stream. Dense, CPU, sparse or non-NVFP4 parameters, amsgrad, maximize, foreach are refused."""

    def __init__(self, params: Iterable, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-12, weight_decay: float = 1e-2, scale_z: float = 3.0, seed: int = 0):
        self.seed = seed
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, scale_z=scale_z))

    def add_param_group(self, param_group: dict):
        super().add_param_group(param_group)
        g = self.param_groups[-1]
        try:
            _check_betas(g["lr"], g["betas"], g["eps"], g["weight_decay"])
        except ValueError:
            self.param_groups.pop()
            raise
        if not 0 < g["scale_z"] < 5.0:
            self.param_groups.pop()
            raise ValueError(f"scale_z must be in (0, 5), got {g['scale_z']}")
        for p in g["params"]:
            if not isinstance(p, QATParameter):
                self.param_groups.pop()
                raise TypeError(f"AdamWQAT: only NVFP4 weights of QATLinear layers (QATParameter); a dense "
                                f"{p.dtype} parameter {tuple(p.shape)} belongs to AdamW (see split_params)")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        k = 0
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                k += 1  # a stochastic-rounding stream per parameter, by its position in the optimizer
                if p.grad is not None and p.grad_fp8 is not None:
                    raise RuntimeError("AdamWQAT: both .grad and .grad_fp8 are set on one QATParameter")
                if p.grad is not None:
                    if p.grad.is_sparse or p.grad.dtype != torch.float32:
                        raise TypeError(f"AdamWQAT: .grad must be a dense float32 tensor, got {p.grad.dtype}"
                                        f"{' (sparse)' if p.grad.is_sparse else ''}")
                    grad, grad_scale = p.grad, 1.0
                elif p.grad_fp8 is not None:
                    grad, grad_scale = p.grad_fp8
                else:
                    continue
                st = self.state[p]
                st["step"] = st.get("step", 0) + 1
                layer = p.layer
                torch.ops.mlops_optim.qat_step(grad.contiguous(), layer.qat_state, *layer._flat(), lr=g["lr"], beta1=b1, beta2=b2,
                            eps=g["eps"], weight_decay=g["weight_decay"], step=st["step"],
                            grad_scale=float(grad_scale), scale_z=g["scale_z"],
                            seed=(self.seed + 0x9E3779B9 * k) & 0xFFFFFFFF)
        return loss

    def zero_grad(self, set_to_none: bool = True):
        super().zero_grad(set_to_none)
        for g in self.param_groups:
            for p in g["params"]:
                p.grad_fp8 = None
