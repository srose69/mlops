# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
"""CPU regression tests of the real Python QATLinear / QATGroupedLinear backward with a mocked NVFP4 backend.

Only the extension/quantizer/GEMM are replaced, NOT backward, FP8 encoding or autograd. No CUDA build
or nvfp4effma installation is needed: python -m pytest python/tests/test_qat_backward_cpu.py
The mock decodes packed E2M1 bytes, block scales and tensor amax; it is not a CUDA kernel test.
"""
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten


class MockNVFP4Tensor:
    decoded_rows = []

    def __init__(self, data, scales, *, amax, scale_max, ue5m3):
        assert data.dtype == torch.uint8 and data.ndim == 2
        assert scales.dtype == torch.uint8 and scales.shape == (data.shape[0], data.shape[1] // 8)
        assert amax.dtype == torch.float32 and amax.numel() == 1
        self.data, self.scales, self.global_scale = data, scales, amax
        self.scale_max, self.ue5m3 = scale_max, ue5m3

    def dequantize(self, dtype):
        if not torch._dynamo.is_compiling():
            type(self).decoded_rows.append(self.data.shape[0])
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
        code = torch.stack((self.data & 15, self.data >> 4), dim=-1).long()
        v = lut[code].reshape(self.data.shape[0], -1)
        if self.ue5m3:
            b = self.scales.int()
            scales = torch.where(b < 8, b.float() * 2 ** -17,
                                 (1 + (b & 7).float() / 8) * torch.pow(2., (b >> 3) - 15))
        else:
            scales = self.scales.view(torch.float8_e4m3fn).float()
        v = v.reshape(-1, scales.shape[1], 16) * scales[:, :, None]
        return (v.reshape(self.data.shape[0], -1) * (self.global_scale / (6 * self.scale_max))).to(dtype)


def mock_quantize(x, *, scale_dtype="ue5m3", four_over_six=None):
    ue = scale_dtype == "ue5m3"
    smax = 114688 if ue else (256 if four_over_six else 448)
    amax = x.float().abs().amax().clamp_min(1e-5).reshape(1)
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    codes = ((x.float() / (amax / 6))[:, :, None] - lut).abs().argmin(-1).to(torch.uint8)
    data = codes[:, 0::2] | (codes[:, 1::2] << 4)
    code = 254 if ue else (120 if smax == 256 else 126)
    scales = torch.full((x.shape[0], x.shape[1] // 16), code, dtype=torch.uint8)
    return MockNVFP4Tensor(data, scales, amax=amax, scale_max=smax, ue5m3=ue)


class MockInt8Tensor:
    def __init__(self, data, scales, dtype):
        self.data, self.scales, self.dtype = data, scales, dtype


def mock_int8(x):
    blocks = x.float().reshape(x.shape[0], -1, 16)
    scales = blocks.abs().amax(-1).clamp_min(1e-5) / 127
    data = (blocks / scales[:, :, None]).round().clamp(-127, 127).to(torch.int8).reshape(x.shape)
    return MockInt8Tensor(data, scales, x.dtype)


def decoded_int8(q):
    k = q.data.shape[-1]
    return (q.data.float().reshape(-1, k // 16, 16) * q.scales[:, :, None]).reshape(-1, k)


# One module object for the whole session: torch.compile guards and caches name the imported module, so a fresh
# stand-in per test would leave stale references behind (order-dependent failures of the compile tests).
_BACKEND = types.ModuleType("nvfp4effma")


@pytest.fixture
def optim(monkeypatch):
    # Isolate the source import: do not poison a real mlops installation or the other CUDA tests.
    package = types.ModuleType("_qat_cpu_test")
    package.__path__ = []
    package._C = types.SimpleNamespace(qat_state_bytes=lambda n, k: 0)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    path = Path(__file__).parents[1] / "mlops" / "optim" / "optim.py"
    spec = importlib.util.spec_from_file_location(package.__name__ + ".optim", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    backend = _BACKEND
    backend.NVFP4Tensor, backend.quantize, backend.quantize_int8 = MockNVFP4Tensor, mock_quantize, mock_int8
    backend.AUTO_EXACT_MAX_ROWS = 2

    def linear(x, w, act=None, out_dtype=None):
        if isinstance(x, MockNVFP4Tensor):
            xa = x.dequantize(torch.float32)
            dtype = out_dtype
        elif torch.is_tensor(x):
            xa, dtype = x.float(), x.dtype
        else:
            xa, dtype = decoded_int8(x), x.dtype
        return (xa @ w.dequantize(torch.float32).t()).to(dtype)

    backend.linear = linear
    monkeypatch.setitem(sys.modules, "nvfp4effma", backend)
    monkeypatch.setattr(module, "_init_qat", lambda w, state, four, sd: mock_quantize(w, scale_dtype=sd, four_over_six=four))
    return module


@pytest.mark.parametrize("act", ["exact", "int8", "nvfp4", "auto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("grad_dtype", [None, torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("scale_dtype,four", [("ue5m3", None), ("e4m3", None), ("e4m3", "mse")])
def test_backward_matches_full(optim, act, dtype, grad_dtype, scale_dtype, four):
    torch.manual_seed(1)
    w = torch.randn(35, 64) * .02
    kw = dict(weight=w, act=act, grad_dtype=grad_dtype, scale_dtype=scale_dtype, four_over_six=four, device="cpu")
    chunked = optim.QATLinear(64, 35, backward_chunk_rows=13, **kw)
    full = optim.QATLinear(64, 35, backward_chunk_rows=None, **kw)
    # Several backwards exercise accumulation from OLD FP8 bytes + scale, not an unquantized sum.
    for _ in range(3):
        # Noncontiguous input and gy; higher-rank leading dimensions must be preserved.
        x = torch.randn(2, 64, 3, dtype=dtype).transpose(1, 2).requires_grad_()
        xr = x.detach().clone().requires_grad_()
        y, yr = chunked(x), full(xr)
        assert torch.equal(y, yr)
        gy = torch.randn(2, 35, 3, dtype=dtype).transpose(1, 2)
        y.backward(gy)
        yr.backward(gy)
        assert x.grad.dtype == dtype
        torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=1e-2 if dtype != torch.float32 else 1e-5, atol=1e-5)
        if grad_dtype is None:
            torch.testing.assert_close(chunked.weight.grad, full.weight.grad, rtol=1e-5, atol=1e-5)
        else:
            a, sa = chunked.weight.grad_fp8
            b, sb = full.weight.grad_fp8
            assert chunked.weight.grad is None
            # Same global scaling and FP8 bits, not just a loose quantization-error tolerance.
            torch.testing.assert_close(sa, sb, rtol=1e-6, atol=0)
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("grad_dtype", [torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("kind", ["zero", "finite", "nan", "inf", "cancel"])
def test_single_global_scale_and_accumulation(optim, grad_dtype, kind):
    n, k, c = 35, 64, 13
    layer = optim.QATLinear(k, n, grad_dtype=grad_dtype, device="cpu")
    xa = torch.eye(k)
    grad = torch.linspace(-1, 1, n * k).reshape(n, k)
    grad[c:2*c] *= 100
    if kind == "zero":
        grad.zero_()
    elif kind == "nan":
        grad[-1, -1] = float("nan")
    elif kind == "inf":
        grad[-1, -1] = float("inf")
    # Populate old bytes without mutating them. Cancel uses exactly representable decoded values.
    old = optim._fp8_encode(grad.nan_to_num(nan=0., posinf=1.), grad_dtype)
    old_bytes = old[0].view(torch.uint8).clone()
    layer.weight.grad_fp8 = old
    if kind == "cancel":
        grad = -(old[0].float() * old[1])
    # Even an identity GEMM spreads NaN/Inf through 0 * nonfinite: compare the actual product.
    accumulated = grad @ xa + old[0].float() * old[1]
    expected, scale = optim._fp8_encode(accumulated, grad_dtype)
    optim._linear_wgrad(layer, grad.t(), xa, c)
    actual, actual_scale = layer.weight.grad_fp8
    torch.testing.assert_close(actual_scale, scale, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(old[0].view(torch.uint8), old_bytes)


class BufferAudit(TorchDispatchMode):
    def __init__(self, n, k):
        super().__init__()
        self.n, self.k = n, k
        self.full_fp32 = []
        self.wgrad_rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.mm.default and args[0].shape[1] == 6 and args[1].shape == (6, self.k):
            self.wgrad_rows.append(result.shape[0])
        for tensor in tree_flatten(result)[0]:
            if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and tensor.shape == (self.n, self.k):
                self.full_fp32.append(str(func))
        return result


@pytest.mark.parametrize("n,c", [(35, 13), (300, 256)])
@pytest.mark.parametrize("grad_dtype", [torch.float8_e5m2, torch.float8_e4m3fn])
def test_no_full_fp32_weight_or_fp8_gradient_scratch(optim, n, c, grad_dtype):
    torch.manual_seed(4)
    k = 64
    layer = optim.QATLinear(k, n, grad_dtype=grad_dtype, device="cpu", backward_chunk_rows=c)
    for _ in range(2):
        x = torch.randn(6, k, requires_grad=True)
        y = layer(x)
        gy = torch.randn_like(y)
        MockNVFP4Tensor.decoded_rows.clear()
        audit = BufferAudit(n, k)
        with audit:
            y.backward(gy)
        assert audit.full_fp32 == []
        expected_rows = [min(c, n - a) for a in range(0, n, c)]
        assert MockNVFP4Tensor.decoded_rows == expected_rows
        assert audit.wgrad_rows == expected_rows * 2


@pytest.mark.parametrize("chunk_rows", [1, 13, 35, 36, None])
@pytest.mark.parametrize("need_x,need_w", [(True, True), (True, False), (False, True)])
def test_chunk_boundaries_and_requested_gradients(optim, chunk_rows, need_x, need_w):
    torch.manual_seed(8)
    layer = optim.QATLinear(64, 35, backward_chunk_rows=chunk_rows, device="cpu")
    layer.weight.requires_grad_(need_w)
    x = torch.randn(6, 64, requires_grad=need_x)
    q = layer.nvfp4_weight().dequantize(torch.float32)
    y = layer(x)
    gy = torch.randn_like(y)
    MockNVFP4Tensor.decoded_rows.clear()
    y.backward(gy)
    assert (x.grad is not None) == need_x
    assert (layer.weight.grad is not None) == need_w
    if need_x:
        torch.testing.assert_close(x.grad, gy @ q, rtol=1e-4, atol=1e-5)
    else:
        assert not MockNVFP4Tensor.decoded_rows
    if need_w:
        torch.testing.assert_close(layer.weight.grad, gy.t() @ x.detach(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "13", "AUTO"])
def test_invalid_chunk_rows(optim, bad):
    with pytest.raises(ValueError, match="backward_chunk_rows"):
        optim.QATLinear(64, 35, backward_chunk_rows=bad, device="cpu")


def test_default_and_checkpoint_compatibility(optim):
    # Opt-in: the default is the original full backward, whatever the checkpoint came from.
    legacy = optim.QATLinear(64, 300, device="cpu")
    assert legacy.backward_chunk_rows is None
    layer = optim.QATLinear(64, 300, backward_chunk_rows=256, device="cpu")
    legacy.load_state_dict(layer.state_dict())
    assert not any("chunk" in key for key in layer.state_dict())
    assert torch.equal(legacy.nvfp4_data, layer.nvfp4_data)
    layer.half()
    assert layer.weight.dtype == torch.float32 and layer.backward_chunk_rows == 256


def test_empty_token_batch(optim):
    layer = optim.QATLinear(64, 35, grad_dtype=torch.float8_e4m3fn, backward_chunk_rows=13, device="cpu")
    x = torch.empty(0, 64, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad.shape == (0, 64)
    assert not layer.weight.grad_fp8[0].float().any()
    assert layer.weight.grad_fp8[1] == 1


def test_dense_backward_remains_differentiable_in_gy(optim):
    layer = optim.QATLinear(64, 35, backward_chunk_rows=13, device="cpu")
    x = torch.randn(6, 64, requires_grad=True)
    gy = torch.randn(6, 35, requires_grad=True)
    y = layer(x)
    gx, gw = torch.autograd.grad(y, (x, layer.weight), gy, create_graph=True)
    (second_gy,) = torch.autograd.grad(gx.sum() + gw.sum(), (gy,))
    q = layer.nvfp4_weight().dequantize(torch.float32)
    torch.testing.assert_close(second_gy, q.sum(1)[None, :] + x.sum(1)[:, None])


def test_audit_detects_legacy_full_buffers(optim):
    layer = optim.QATLinear(64, 35, grad_dtype=torch.float8_e5m2, backward_chunk_rows=None, device="cpu")
    x = torch.randn(6, 64, requires_grad=True)
    y = layer(x)
    MockNVFP4Tensor.decoded_rows.clear()
    audit = BufferAudit(35, 64)
    with audit:
        y.sum().backward()
    assert audit.full_fp32
    assert audit.wgrad_rows == [35]
    assert MockNVFP4Tensor.decoded_rows == [35]


@pytest.mark.parametrize("act", ["exact", "int8", "nvfp4"])
def test_compiled_dense_backward(optim, act):
    # aot_eager exercises tracing/backward without depending on a CPU FP8 code generator.
    torch.manual_seed(20)
    layer = optim.QATLinear(64, 35, backward_chunk_rows=13, act=act, device="cpu")
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    x = torch.randn(6, 64, requires_grad=True)
    y = compiled(x)
    gy = torch.randn_like(y)
    y.backward(gy)
    gx, gw = x.grad.clone(), layer.weight.grad.clone()
    x.grad, layer.weight.grad = None, None
    eager = layer(x)
    eager.backward(gy)
    torch.testing.assert_close(y, eager)
    torch.testing.assert_close(gx, x.grad)
    torch.testing.assert_close(gw, layer.weight.grad)


@pytest.mark.parametrize("sd,four", [("ue5m3", None), ("e4m3", None), ("e4m3", "mse")])
def test_weight_row_slices_preserve_scale_metadata(optim, sd, four):
    layer = optim.QATLinear(64, 35, scale_dtype=sd, four_over_six=four, device="cpu")
    # Nonuniform block scales catch slicing with the right shape but the WRONG row offset.
    layer.nvfp4_scales.copy_((torch.arange(35 * 4).reshape(35, 4) % 30 + (100 if sd == "ue5m3" else 40)).to(torch.uint8))
    full = layer.nvfp4_weight().dequantize(torch.float32)
    for start, end in [(0, 13), (13, 26), (26, 35)]:
        q = layer._nvfp4_weight_rows(slice(start, end))
        assert q.global_scale.data_ptr() == layer.nvfp4_amax.data_ptr()
        assert q.scale_max == layer._scale_max and q.ue5m3 == (sd == "ue5m3")
        assert torch.equal(q.dequantize(torch.float32), full[start:end])


@pytest.fixture
def grouped_optim(optim, monkeypatch):
    """Mock device kernels with tensor masks, never reading seg values into Python either."""
    backend = sys.modules["nvfp4effma"]
    calls = []

    def mask(seg, group, rows):
        r = torch.arange(rows, device=seg.device)
        return (r >= seg[group]) & (r < seg[group + 1])

    def grouped_linear(x, w, seg, groups, act=None, out_dtype=None):
        if isinstance(x, MockNVFP4Tensor):
            xa, dtype = x.dequantize(torch.float32), out_dtype
        elif torch.is_tensor(x):
            xa, dtype = x.float(), x.dtype
        else:
            xa, dtype = decoded_int8(x), x.dtype
        q = w.dequantize(torch.float32).reshape(groups, -1, xa.shape[1])
        y = torch.zeros(xa.shape[0], q.shape[1])
        for group in range(groups):
            y += torch.where(mask(seg, group, xa.shape[0])[:, None], xa @ q[group].t(), 0.)
        return y.to(dtype)

    def wgrad_chunk(gy, x, seg, group, begin, count):
        if not torch._dynamo.is_compiling():
            calls.append(("wgrad", group, begin, count))
        m = mask(seg, group, gy.shape[0])[:, None]
        return torch.where(m, gy[:, begin:begin + count].float(), 0.).t() @ torch.where(m, x.float(), 0.)

    def dgrad_chunk(gy, w, seg, group, begin, dx):
        if not torch._dynamo.is_compiling():
            calls.append(("dgrad", group, begin, w.shape[0]))
        dx.add_(torch.where(mask(seg, group, gy.shape[0])[:, None], gy[:, begin:begin + w.shape[0]].float() @ w, 0.))

    def wgrad(gy, x, seg, groups):
        return torch.cat([wgrad_chunk(gy, x, seg, g, 0, gy.shape[1]) for g in range(groups)])

    def dgrad(gy, w, seg, groups, dtype):
        dx = torch.zeros(gy.shape[0], w.shape[1])
        for g, q in enumerate(w.chunk(groups)):
            dgrad_chunk(gy, q, seg, g, 0, dx)
        return dx.to(dtype)

    backend.grouped_linear = grouped_linear
    for name, fn in [("grouped_dgrad", dgrad), ("grouped_wgrad", wgrad),
                     ("grouped_dgrad_chunk", dgrad_chunk), ("grouped_wgrad_chunk", wgrad_chunk)]:
        monkeypatch.setattr(torch.ops.mlops_optim, name, fn, raising=False)
    optim.grouped_calls = calls
    return optim


@pytest.mark.parametrize("act", ["exact", "int8", "nvfp4", "auto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("grad_dtype", [None, torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("scale_dtype,four", [("ue5m3", None), ("e4m3", None), ("e4m3", "mse")])
def test_grouped_backward_matches_full(grouped_optim, act, dtype, grad_dtype, scale_dtype, four):
    o = grouped_optim
    torch.manual_seed(41)
    kw = dict(weight=torch.randn(4, 35, 64) * .02, act=act, grad_dtype=grad_dtype,
              scale_dtype=scale_dtype, four_over_six=four, device="cpu")
    chunked = o.QATGroupedLinear(4, 64, 35, backward_chunk_rows=13, **kw)
    full = o.QATGroupedLinear(4, 64, 35, backward_chunk_rows=None, **kw)
    # Empty first/middle/last groups and changing routing between accumulated backwards.
    for boundaries in ([0, 0, 2, 2, 6], [0, 1, 4, 6, 6], [0, 3, 3, 5, 6]):
        seg = torch.tensor(boundaries, dtype=torch.int32)
        x = torch.randn(2, 64, 3, dtype=dtype).transpose(1, 2).requires_grad_()
        xr = x.detach().clone().requires_grad_()
        y, yr = chunked(x, seg), full(xr, seg)
        assert torch.equal(y, yr)
        gy = torch.randn(2, 35, 3, dtype=dtype).transpose(1, 2)
        y.backward(gy)
        yr.backward(gy)
        torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=1e-2 if dtype != torch.float32 else 1e-5, atol=1e-5)
        if grad_dtype is None:
            torch.testing.assert_close(chunked.weight.grad, full.weight.grad, rtol=1e-5, atol=1e-5)
        else:
            a, sa = chunked.weight.grad_fp8
            b, sb = full.weight.grad_fp8
            assert chunked.weight.grad is None
            torch.testing.assert_close(sa, sb, rtol=1e-6, atol=0)
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("gd", [torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("kind", ["zero", "finite", "nan", "inf", "cancel"])
def test_grouped_global_scale_and_old_gradient(grouped_optim, gd, kind):
    o = grouped_optim
    torch.manual_seed(51)
    g, n, k, c = 4, 35, 64, 13
    layer = o.QATGroupedLinear(g, k, n, grad_dtype=gd, device="cpu", backward_chunk_rows=c)
    seg = torch.tensor([0, 0, 2, 2, 6], dtype=torch.int32)
    xa, gy = torch.randn(6, k), torch.randn(6, n)
    # The largest OLD values belong to an EMPTY group and must still set the one global scale.
    prior = torch.randn(g * n, k)
    prior[:n] *= 1000
    if kind == "zero":
        xa.zero_(); prior.zero_()
    elif kind in ("nan", "inf"):
        gy[-1, -1] = float(kind)
    old = o._fp8_encode(prior, gd)
    if kind == "cancel":
        # Empty groups cancel zero; active groups' old bytes are the negative new contribution.
        prior = -torch.ops.mlops_optim.grouped_wgrad(gy, xa, seg, g)
        old = o._fp8_encode(prior, gd)
    layer.weight.grad_fp8 = old
    old_bytes = old[0].view(torch.uint8).clone()
    reference = torch.ops.mlops_optim.grouped_wgrad(gy, xa, seg, g) + old[0].float() * old[1]
    expected, scale = o._fp8_encode(reference, gd)
    o._grouped_wgrad(layer, gy, xa, seg, c)
    actual, actual_scale = layer.weight.grad_fp8
    torch.testing.assert_close(actual_scale, scale, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(old[0].view(torch.uint8), old_bytes)


@pytest.mark.parametrize("g,n,c", [(4, 35, 13), (4, 17, 256), (3, 300, 256)])
@pytest.mark.parametrize("gd", [torch.float8_e5m2, torch.float8_e4m3fn])
def test_grouped_bounded_scratch(grouped_optim, g, n, c, gd):
    o = grouped_optim
    k = 64
    layer = o.QATGroupedLinear(g, k, n, grad_dtype=gd, act="exact", device="cpu", backward_chunk_rows=c)
    # n < c < total is checked separately below; c >= total deliberately selects the full path.
    if c >= g * n:
        layer.backward_chunk_rows = c = 32
    seg = torch.tensor([0, 0, 2, 6] + ([6] if g == 4 else []), dtype=torch.int32)
    for _ in range(2):
        x = torch.randn(6, k, requires_grad=True)
        y = layer(x, seg)
        MockNVFP4Tensor.decoded_rows.clear(); o.grouped_calls.clear()
        audit = BufferAudit(g * n, k)
        with audit:
            y.backward(torch.ones_like(y))
        assert not audit.full_fp32
        expected = [(group, a, min(c, n - a)) for group in range(g) for a in range(0, n, c)]
        assert MockNVFP4Tensor.decoded_rows == [t[2] for t in expected]
        assert [t[1:] for t in o.grouped_calls if t[0] == "wgrad"] == expected * 2
        assert [t[1:] for t in o.grouped_calls if t[0] == "dgrad"] == expected


@pytest.mark.parametrize("c", [1, 13, 35, 36, 139, 140, None])
@pytest.mark.parametrize("need_x,need_w", [(True, True), (True, False), (False, True)])
def test_grouped_boundaries_and_requested_gradients(grouped_optim, c, need_x, need_w):
    o = grouped_optim
    layer = o.QATGroupedLinear(4, 64, 35, backward_chunk_rows=c, act="exact", device="cpu")
    layer.weight.requires_grad_(need_w)
    seg = torch.tensor([0, 0, 2, 2, 6], dtype=torch.int32)
    x = torch.randn(6, 64, requires_grad=need_x)
    y = layer(x, seg); gy = torch.randn_like(y)
    q = layer.nvfp4_weight().dequantize(torch.float32)
    gx = torch.ops.mlops_optim.grouped_dgrad(gy, q, seg, 4, torch.float32)
    gw = torch.ops.mlops_optim.grouped_wgrad(gy, x.detach(), seg, 4)
    MockNVFP4Tensor.decoded_rows.clear(); o.grouped_calls.clear()
    y.backward(gy)
    assert (x.grad is not None) == need_x and (layer.weight.grad is not None) == need_w
    if need_x:
        torch.testing.assert_close(x.grad, gx, rtol=1e-4, atol=1e-5)
    else:
        assert not MockNVFP4Tensor.decoded_rows
    if need_w:
        torch.testing.assert_close(layer.weight.grad, gw)
    else:
        assert not any(t[0] == "wgrad" for t in o.grouped_calls)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "13", "AUTO"])
def test_grouped_invalid_chunk_rows(grouped_optim, bad):
    with pytest.raises(ValueError, match="backward_chunk_rows"):
        grouped_optim.QATGroupedLinear(4, 64, 35, backward_chunk_rows=bad, device="cpu")


@pytest.mark.parametrize("gd", [None, torch.float8_e5m2, torch.float8_e4m3fn])
def test_grouped_empty_batch_and_checkpoint(grouped_optim, gd):
    o = grouped_optim
    layer = o.QATGroupedLinear(4, 64, 35, grad_dtype=gd, act="exact", backward_chunk_rows=13, device="cpu")
    clone = o.QATGroupedLinear(4, 64, 35, device="cpu")
    clone.load_state_dict(layer.state_dict())
    assert clone.backward_chunk_rows is None
    assert not any("chunk" in key for key in layer.state_dict())
    assert torch.equal(clone.nvfp4_data, layer.nvfp4_data)
    x = torch.empty(0, 64, requires_grad=True)
    layer(x, torch.zeros(5, dtype=torch.int32)).sum().backward()
    assert x.grad.shape == x.shape
    grad = layer.weight.grad if gd is None else layer.weight.grad_fp8[0].float()
    assert not grad.any()
    if gd is not None:
        assert layer.weight.grad_fp8[1] == 1


def test_grouped_real_backward_never_reads_segment_values(grouped_optim):
    import inspect
    # The mocked CUDA implementations above also use only device tensor masks, not .item()/tolist().
    source = "\n".join(inspect.getsource(f) for f in [grouped_optim._GroupedNVFP4LinearFn.backward,
                          grouped_optim._grouped_chunks, grouped_optim._grouped_wgrad])
    for forbidden in (".item(", ".cpu(", ".tolist(", ".numpy(", "synchronize("):
        assert forbidden not in source


@pytest.mark.parametrize("act", ["exact", "int8", "nvfp4", "auto"])
def test_grouped_compiled_dense_backward(grouped_optim, act):
    o = grouped_optim
    torch.manual_seed(91)
    layer = o.QATGroupedLinear(3, 64, 35, backward_chunk_rows=13, act=act, device="cpu")
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    # Routing changes without re-instantiating or changing the number of kernel calls.
    for boundaries in ([0, 0, 2, 6], [0, 2, 2, 6]):
        seg = torch.tensor(boundaries, dtype=torch.int32)
        x = torch.randn(6, 64, requires_grad=True)
        layer.weight.grad = None
        y = compiled(x, seg)
        gy = torch.randn_like(y)
        y.backward(gy)
        gx, gw = x.grad.clone(), layer.weight.grad.clone()
        x.grad, layer.weight.grad = None, None
        eager = layer(x, seg)
        eager.backward(gy)
        torch.testing.assert_close(y, eager)
        torch.testing.assert_close(gx, x.grad)
        torch.testing.assert_close(gw, layer.weight.grad)


@pytest.mark.parametrize("gd", [None, torch.float8_e5m2, torch.float8_e4m3fn])
def test_single_group_chunked_backward(grouped_optim, gd):
    o = grouped_optim
    kw = dict(weight=torch.randn(35, 64) * .02, act="exact", grad_dtype=gd, device="cpu")
    layer = o.QATGroupedLinear(1, 64, 35, backward_chunk_rows=13, **kw)
    full = o.QATGroupedLinear(1, 64, 35, backward_chunk_rows=None, **kw)
    x, xr = torch.randn(6, 64), torch.randn(6, 64)
    xr.copy_(x); x.requires_grad_(); xr.requires_grad_()
    seg = torch.tensor([0, 6], dtype=torch.int32)
    y, yr = layer(x, seg), full(xr, seg)
    gy = torch.randn_like(y)
    y.backward(gy); yr.backward(gy)
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-5, atol=1e-5)
    if gd is None:
        torch.testing.assert_close(layer.weight.grad, full.weight.grad)
    else:
        a, sa = layer.weight.grad_fp8
        b, sb = full.weight.grad_fp8
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)) and torch.equal(sa, sb)


@pytest.fixture
def grouped_dispatch_optim(grouped_optim, monkeypatch):
    """Exercise the actual C++ schemas with CPU stand-ins and shape-only Meta kernels.

    This additionally checks functionalization of the mutating dgrad op (not merely the Python mock)
    in opcheck/AOTAutograd; it still does NOT execute or validate CUDA numerical kernels.
    """
    o = grouped_optim
    lib = torch.library.Library("_qat_grouped_cpu_ops", "DEF")
    source = (Path(__file__).parents[1] / "csrc" / "mlops_optim_torch.cpp").read_text()
    for name in ("grouped_dgrad_chunk", "grouped_wgrad_chunk"):
        prefix = 'm.def("' + name + '('
        line = next(line.strip() for line in source.splitlines() if line.strip().startswith(prefix))
        schema = line[len('m.def("'):-len('");')]
        lib.define(schema)
        lib.impl(name, getattr(torch.ops.mlops_optim, name), "CPU")
    lib.impl("grouped_dgrad_chunk", lambda gy, w, seg, group, begin, dx: None, "Meta")
    lib.impl("grouped_wgrad_chunk", lambda gy, x, seg, group, begin, count:
             torch.empty((count, x.shape[1]), dtype=torch.float32, device=gy.device), "Meta")
    for name in ("grouped_dgrad_chunk", "grouped_wgrad_chunk"):
        monkeypatch.setattr(torch.ops.mlops_optim, name, getattr(torch.ops._qat_grouped_cpu_ops, name))
    yield o
    lib._destroy()


def test_grouped_chunk_operator_schema_and_meta(grouped_dispatch_optim):
    ops = torch.ops.mlops_optim
    gy, x, w = torch.randn(6, 35), torch.randn(6, 64), torch.randn(9, 64)
    seg = torch.tensor([0, 0, 2, 6], dtype=torch.int32)
    for group in (0, 2):
        torch.library.opcheck(ops.grouped_dgrad_chunk, (gy, w, seg, group, 26, torch.zeros(6, 64)))
        torch.library.opcheck(ops.grouped_wgrad_chunk, (gy, x, seg, group, 26, 9))


@pytest.mark.parametrize("act", ["exact", "int8", "nvfp4", "auto"])
def test_grouped_compiled_with_opaque_mutating_ops(grouped_dispatch_optim, act):
    o = grouped_dispatch_optim
    torch.manual_seed(119)
    layer = o.QATGroupedLinear(3, 64, 35, act=act, backward_chunk_rows=13, device="cpu")
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    for boundaries in ([0, 0, 2, 6], [0, 4, 4, 6]):
        seg = torch.tensor(boundaries, dtype=torch.int32)
        x = torch.randn(6, 64, requires_grad=True)
        layer.weight.grad = None
        y = compiled(x, seg)
        gy = torch.randn_like(y)
        y.backward(gy)
        gx, gw = x.grad.clone(), layer.weight.grad.clone()
        x.grad, layer.weight.grad = None, None
        yr = layer(x, seg); yr.backward(gy)
        torch.testing.assert_close(y, yr)
        torch.testing.assert_close(gx, x.grad)
        torch.testing.assert_close(gw, layer.weight.grad)


def test_auto_chunk_rows(optim, monkeypatch):
    # CPU layers fall back to 256; on a CUDA device the chunk fills half of L2 and is a multiple of the 16-weight block.
    assert optim.QATLinear(64, 300, backward_chunk_rows="auto", device="cpu").backward_chunk_rows == 256
    props = types.SimpleNamespace(L2_cache_size=2 << 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: props)
    assert optim._l2_chunk_rows("cuda", 4096) == 64            # 1 MiB / (4096 * 4 B) = 64
    assert optim._l2_chunk_rows("cuda", 1024) == 256
    assert optim._l2_chunk_rows("cuda", 1 << 20) == 16         # never below one block
    assert optim._l2_chunk_rows("cuda", 6016) == 16 * (262144 // 6016 // 16)
