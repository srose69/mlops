# SPDX-License-Identifier: AGPL-3.0-only WITH AdditionRef-Linking-Attribution-Exception
# Copyright (C) 2026 srose69. mlops; see NOTICE, LICENSE and LICENSE-EXCEPTION (additional terms).
"""mlops.attention: the record layout against an independent decoder of include/mlops_fbla.h, the decode
kernel against a float64 model of the format's definition (as fbla/tests/test_fbla.cu), a cache laid out
for a larger capacity, and the distance to float64 attention."""
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _supported(hd):
    try:
        from mlops.attention import head_dim_supported
        return head_dim_supported(hd)
    except ImportError:
        return hd == 128


# 128, and the other head dimensions of a library built with DIMS="128 256" (skipped where this build does not have them): the build's own, smaller heads of either build
HEAD_DIMS = [pytest.param(hd, marks=pytest.mark.skipif(not _supported(hd), reason=f"head_dim {hd} not built (DIMS)")) for hd in (128, 256, 72, 192)]


def _word_at(bits, tensor, lane, w):
    """byte offset of word w of K (0) or V (1) of a lane in a record, as mlops_fbla.h states it"""
    if bits == 4:
        return 1024 * tensor + (16 * lane + 4 * w if w < 4 else 512 + 16 * lane + 4 * (w - 4))
    if bits == 2:
        return 512 * tensor + 16 * lane + 4 * w
    if w < 4:
        return 512 * tensor + 16 * lane + 4 * w
    return 1280 + 8 * lane + 4 * (w - 4) if tensor else 1024 + 16 * (lane % 16) + 8 * (lane // 16) + 4 * (w - 4)


def _slot_bits(bits, s):
    """[(word, bit, nbits, code shift)] holding slot s"""
    if bits == 4:
        return [(s % 8, 4 * (s // 8), 4, 0)]
    if bits == 2:
        return [(s % 4, 2 * (s // 4), 2, 0)]
    if s < 12:
        return [(s % 6, 3 * (s // 6), 3, 0)]
    r = s - 12
    return [(r, 6, 2, 0), (4 + r // 2, 6 + r % 2, 1, 2)]


def _v_of(bits, s):
    if bits == 4:
        return (s % 2, s // 2) if s < 8 else (2 + s % 2, (s - 8) // 2)
    if bits == 2:
        return s // 4, s % 4
    if s < 4:
        return 0, s
    if 6 <= s < 10:
        return 1, s - 6
    if s >= 12:
        return 3, s - 12
    return 2, {4: 0, 5: 1, 10: 2, 11: 3}[s]


def _unpack(rec, bits):
    """[n, 2 bits 256] records (one half of a head) -> K, V codes [n, 16 tokens, 128 channels]"""
    r = rec.long()
    n = r.shape[0]
    out = [torch.zeros(n, 16, 128, dtype=torch.long, device=r.device) for _ in range(2)]
    for tensor in range(2):
        for lane in range(32):
            for s in range(16):
                for b in range(4):
                    code = 0
                    for w, bit, nb, sh in _slot_bits(bits, s):
                        code = code | (((r[:, _word_at(bits, tensor, lane, w) + b] >> bit) & ((1 << nb) - 1)) << sh)
                    if tensor == 0:
                        t, c = lane % 16, 64 * (lane // 16) + 4 * s + b
                    else:
                        ch, j = _v_of(bits, s)
                        t, c = 4 * j + b, 4 * lane + ch
                    out[tensor][:, t, c] = code
    return out


@pytest.mark.parametrize("hd", HEAD_DIMS)
@pytest.mark.parametrize("mode,cb,fb", [("3+3", 3, 3), ("4+2", 4, 2)])
def test_record_layout(mode, cb, fb, hd):
    """The record of sub-block j, half h of a head (channels 128 h ..) is the (j H + h)-th of the head's; its group's metadata are H KiB, half h at h KiB; the channels
    of a head past head_dim are 0 (a smaller head is the build's with zero channels)."""
    from mlops.attention import encode
    from mlops.attention.fbla import _build_dim, _quantize
    dt = _build_dim(hd)
    H = dt // 128
    g = torch.Generator(device="cuda").manual_seed(1)
    k = torch.randn(1, 1, 512, hd, device="cuda", generator=g).bfloat16()
    v = torch.randn(1, 1, 512, hd, device="cuda", generator=g).bfloat16()
    c = encode(k, v, mode)  # 4 groups: 0 .. 2 closed (the GPU quantizer), 3 open
    assert c.head_dim == hd and c.meta.shape[-1] == 512 * H and c.sink_k.shape[-1] == dt
    for x, tensor in ((k, 0), (v, 1)):
        base, step, code = _quantize(torch.nn.functional.pad(x, (0, dt - hd)), 4)  # (the zero channels: base and step 0)
        code = code[0, 0, :384].reshape(24, 16, dt).long()
        coarse = c.coarse[0, 0, :24 * H].reshape(24, H, -1)
        fine = c.fine[0, 0, :24 * H].reshape(24, H, -1)
        meta = c.meta[0, 0, :3].reshape(3, H, 2, 32, 2, 4)[:, :, tensor]  # group, half, lane, (base, step), channel
        for h in range(H):
            cd = code[..., 128 * h:128 * (h + 1)]
            assert torch.equal(_unpack(coarse[:, h], cb)[tensor], cd >> fb) and torch.equal(_unpack(fine[:, h], fb)[tensor], cd & ((1 << fb) - 1))
            assert torch.equal(meta[:, h, :, 0].reshape(3, 128), base[0, 0, :3, 128 * h:128 * (h + 1)])
            assert torch.equal(meta[:, h, :, 1].reshape(3, 128), step[0, 0, :3, 128 * h:128 * (h + 1)])
    for w in (c.sink_k, c.sink_v, c.open_k, c.open_v):  # the windows' channels past head_dim stay 0
        assert not w[..., hd:].any()


def _case(N, kv_heads=2, q_heads=4, seed=0, hd=128):
    g = torch.Generator(device="cuda").manual_seed(seed)
    chan = 0.2 + 1.5 * torch.rand(hd, device="cuda", generator=g)
    k = (torch.randn(1, kv_heads, N, hd, device="cuda", generator=g) * chan + (torch.arange(hd, device="cuda") % 7 == 0) * 3)
    v = torch.randn(1, kv_heads, N, hd, device="cuda", generator=g)
    q = 1.5 * torch.randn(1, q_heads, hd, device="cuda", generator=g)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@pytest.mark.parametrize("hd", HEAD_DIMS)
@pytest.mark.parametrize("mode,cb,fb", [("3+3", 3, 3), ("4+2", 4, 2)])
@pytest.mark.parametrize("tau", [1e30, 3e-3, 1e-30])
def test_decode_matches_model(mode, cb, fb, tau, hd):
    from mlops.attention import decode, encode
    q, k, v = _case(1000, hd=hd)
    got = decode(q, encode(k, v, mode), tau=tau)
    assert got.shape == q.shape
    assert _rel(got, _model(q, k, v, cb, fb, tau)) < 4e-3  # BF16 output rounding


def _model(q, k, v, cb, fb, tau):
    """float64 model of the definition (as fbla/tests/test_fbla.cu), decode at position N - 1. A head of more than 128 channels is halves of 128 that share the
    softmax: q is quantized per half (its own q-hat and scale), a token's score is the sum of the halves'. A head below the build's dimension has zero channels past it."""
    B, Hq, hd = q.shape
    _, Hk, N, _ = k.shape
    G, S, groups = 128, 16, (N + 127) // 128
    from mlops.attention.fbla import _build_dim, _quantize
    dt = _build_dim(hd)
    H = dt // 128
    pad = lambda x: torch.nn.functional.pad(x, (0, dt - hd))  # noqa: E731
    q, k, v = pad(q), pad(k), pad(v)
    out = torch.zeros(B, Hq, dt, dtype=torch.float64, device=q.device)
    sl = torch.tensor(1 / math.sqrt(hd), dtype=torch.float32) * torch.tensor(1.4426950408889634, dtype=torch.float32)  # FP32, as the kernel
    hoff = .5 * ((1 << fb) - 1)
    for hk in range(Hk):
        kb, ks, kc = _quantize(k[:, hk:hk + 1], groups)
        vb, vs, vc = _quantize(v[:, hk:hk + 1], groups)
        for hq in range(hk * (Hq // Hk), (hk + 1) * (Hq // Hk)):
            qs = q[0, hq].float() * sl.to(q.device)
            sc = torch.full((groups * G,), -math.inf, dtype=torch.float64, device=q.device)
            sf = sc.clone()
            vals_c = torch.zeros(groups * G, dt, dtype=torch.float64, device=q.device)
            vals_f = vals_c.clone()
            for g in range(groups):
                n = min(G, N - g * G)
                t = slice(g * G, g * G + n)
                if g == 0 or g == groups - 1:
                    s = (qs.double() @ k[0, hk, t].double().T)
                    sc[t] = sf[t] = s
                    vals_c[t] = vals_f[t] = v[0, hk, t].double()
                    continue
                code = kc[0, 0, t].double().reshape(n, H, 128)
                sc[t] = sf[t] = 0
                for h in range(H):  # the halves' scores add
                    c = slice(128 * h, 128 * (h + 1))
                    # the definition (mlops_fbla.h), as fbla/tests/test_fbla.cu states it: z = q step_K (unscaled q: the product of two BF16 is exact in FP32),
                    # r = fl(127 / max|z|) (one IEEE division: tensor / tensor, a scalar numerator would go through the reciprocal and round twice), q-hat = rint(z r)
                    # of the exact product (the kernel's fma: one rounding, ties to even; the product in float64 is exact), sq = max|z| fl(sl fl(1 / 127)),
                    # qb = sl sum q base_K
                    z = q[0, hq, c].float() * ks[0, 0, g, c].float()
                    amax = z.abs().max()
                    sq = amax * (sl.to(q.device) * torch.tensor(1 / 127, dtype=torch.float32, device=z.device))
                    r = torch.full_like(amax, 127.) / amax
                    qh = torch.round(z.double() * r.double()) if amax > 0 else torch.zeros_like(z).double()
                    qb = (q[0, hq, c].double() * kb[0, 0, g, c].double()).sum() * sl.double().to(q.device)
                    sc[t] += qb + sq.double() * ((1 << fb) * (qh @ torch.floor(code[:, h] / (1 << fb)).T) + hoff * qh.sum())
                    sf[t] += qb + sq.double() * (qh @ code[:, h].T)
                cv = vc[0, 0, t].double()
                vals_f[t] = vb[0, 0, g].double() + vs[0, 0, g].double() * cv
                vals_c[t] = vb[0, 0, g].double() + vs[0, 0, g].double() * (torch.floor(cv / (1 << fb)) * (1 << fb) + hoff)
            nb = groups * 8
            lse = torch.full((nb,), -math.inf, dtype=torch.float64, device=q.device)
            for j in range(nb):
                s = sc[j * S:(j + 1) * S]
                if torch.isfinite(s).any():
                    mb = s.max()
                    lse[j] = mb + torch.log2(torch.round(255 * torch.exp2(s - mb)).sum())
            R = torch.logsumexp(lse * math.log(2), 0) / math.log(2)
            O, L = torch.zeros(dt, dtype=torch.float64, device=q.device), 0.0
            for j in range(nb):
                if not torch.isfinite(lse[j]):
                    continue
                g = j // 8
                fine = 0 < g < groups - 1 and 2 ** (lse[j] - R).item() > tau
                s = (sf if fine else sc)[j * S:(j + 1) * S]
                mb = s.max()
                p = torch.where(torch.isfinite(s), torch.round(255 * torch.exp2(s - mb)), torch.zeros_like(s))
                w = 2 ** (mb - R)
                L = L + w * p.sum()
                O += w * (p @ (vals_f if fine else vals_c)[j * S:(j + 1) * S])
            out[0, hq] = O / L
    return out[..., :hd]


@pytest.mark.parametrize("hd", HEAD_DIMS)
@pytest.mark.parametrize("mode", ["3+3", "4+2"])
def test_capacity_layout(mode, hd):
    from mlops.attention import decode, encode
    q, k, v = _case(3000, seed=3, hd=hd)
    a = decode(q, encode(k, v, mode), tau=1e-3)
    b = decode(q, encode(k, v, mode, capacity=8192), tau=1e-3)
    assert torch.equal(a, b)


@pytest.mark.parametrize("hd", HEAD_DIMS)
@pytest.mark.parametrize("mode", ["3+3", "4+2"])
def test_decode_close_to_exact_attention(mode, hd):
    from mlops.attention import decode, encode
    q, k, v = _case(4096, seed=5, hd=hd)
    got = decode(q, encode(k, v, mode)).double()
    g = q.shape[1] // k.shape[1]
    s = (q.double()[:, :, None] @ k.double().repeat_interleave(g, 1).transpose(-1, -2))[:, :, 0] / math.sqrt(hd)
    exact = (torch.softmax(s, -1)[:, :, None] @ v.double().repeat_interleave(g, 1))[:, :, 0]
    # in units of |v|: random data spreads the attention, so |out| is small and an error relative to it varies
    # from seed to seed (and between torch versions' generators); against |v| the format's error is 2.7e-3 .. 3.7e-3
    err = (got[0] - exact[0]).norm(dim=-1).mean() / v.double().pow(2).sum(-1).mean().sqrt()
    assert err < 4e-3


@pytest.mark.parametrize("hd", HEAD_DIMS)
@pytest.mark.parametrize("mode", ["3+3", "4+2"])
def test_append_matches_encode(mode, hd):
    """A cache grown token by token (closing groups on the way, starting inside the sink group) decodes exactly
    like one encoded from scratch."""
    from mlops.attention import append, decode, encode
    q, k, v = _case(700, seed=7, hd=hd)
    c = encode(k[:, :, :100], v[:, :, :100], mode, capacity=1024)
    for t in range(100, 700):
        append(c, k[:, :, t:t + 1], v[:, :, t:t + 1])
        if t in (127, 128, 255, 256, 699):
            assert torch.equal(decode(q, c, tau=1e-3), decode(q, encode(k[:, :, :t + 1], v[:, :, :t + 1], mode), tau=1e-3))
    with pytest.raises(ValueError):
        append(c, k[:, :, :400], v[:, :, :400])  # 700 + 400 > capacity 1024


@pytest.mark.parametrize("mode", ["3+3", "4+2"])
def test_prefill_matches_model(mode):
    """Chunked prefill from an empty cache: every position's output against the model of the path that ran, within BF16 output rounding; the cache left against
    encode's. Tensor cores (the cache carries images): fbla_reference.prefill_p128 (P blocks of 128 tokens in the closed groups, BF16 P in the BF16 ones).
    DP4A: append + decode of that position with every block refined."""
    from mlops.attention import append, decode, empty, encode, prefill
    from mlops.attention.fbla_reference import prefill_p128
    _, k, v = _case(900, seed=11)
    q = (1.5 * torch.randn(1, 4, 900, 128, device="cuda", generator=torch.Generator(device="cuda").manual_seed(12))).bfloat16()
    c = empty(1, 2, 1024, mode)
    outs = [prefill(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], c) for a, b in ((0, 300), (300, 384), (384, 900))]
    out = torch.cat(outs, 2)
    if c.images is not None:
        ref = prefill_p128(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1))
        for t in range(900):
            assert _rel(out[:, :, t], ref[:, :, t]) < 4e-3, t
    else:
        d = empty(1, 2, 1024, mode)
        for t in range(900):
            append(d, k[:, :, t:t + 1], v[:, :, t:t + 1])
            if t % 61 == 0 or t in (127, 128, 383, 384, 899):
                assert _rel(out[:, :, t], decode(q[:, :, t], d, tau=1e-30)) < 4e-3, t
    e = encode(k, v, mode, capacity=1024)
    assert c.tokens == e.tokens == 900
    for x, y in ((c.coarse, e.coarse), (c.fine, e.fine), (c.meta, e.meta), (c.open_k, e.open_k), (c.sink_v, e.sink_v)):
        assert torch.equal(x, y)


@pytest.mark.parametrize("hd", [h for h in HEAD_DIMS if h.values[0] != 128])
@pytest.mark.parametrize("mode", ["3+3", "4+2"])
def test_prefill_other_head_dims(mode, hd):
    """The prefill of a head of another dimension against a decode of every position with every block refined (an append per token), the cache left against
    encode's. The tensor-core prefill of heads above 128 channels quantizes q once for the whole head, decode per half: its outputs agree within a looser bound."""
    from mlops.attention import append, decode, empty, encode, prefill
    _, k, v = _case(900, seed=11, hd=hd)
    q = (1.5 * torch.randn(1, 4, 900, hd, device="cuda", generator=torch.Generator(device="cuda").manual_seed(12))).bfloat16()
    c = empty(1, 2, 1024, mode, head_dim=hd)
    out = torch.cat([prefill(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], c) for a, b in ((0, 300), (300, 384), (384, 900))], 2)
    assert out.shape == q.shape
    d = empty(1, 2, 1024, mode, head_dim=hd)
    tol = 1e-2 if c.images is not None and hd > 128 else 4e-3
    for t in range(900):
        append(d, k[:, :, t:t + 1], v[:, :, t:t + 1])
        if t % 61 == 0 or t in (127, 128, 383, 384, 899):
            assert _rel(out[:, :, t], decode(q[:, :, t], d, tau=1e-30)) < tol, t
    e = encode(k, v, mode, capacity=1024)
    assert c.tokens == e.tokens == 900
    for x, y in ((c.coarse, e.coarse), (c.fine, e.fine), (c.meta, e.meta), (c.open_k, e.open_k), (c.sink_v, e.sink_v)):
        assert torch.equal(x, y)


def test_head_dim_errors():
    from mlops.attention import decode, empty, encode, head_dim_supported
    assert head_dim_supported(128) and not any(head_dim_supported(h) for h in (0, 7, 100, 130, 1024, -8))
    for hd in (7, 100, 1024):
        with pytest.raises(ValueError):
            empty(1, 1, 128, "4+2", head_dim=hd)
    _, k, v = _case(200)
    c = encode(k, v, "4+2")
    with pytest.raises(ValueError):
        decode(torch.zeros(1, 4, 120, device="cuda", dtype=torch.bfloat16), c)  # the cache's heads have 128 channels
    with pytest.raises(ValueError):
        encode(k[..., :100], v[..., :100], "4+2")  # not a multiple of 8
    with pytest.raises(ValueError):
        from mlops.attention import append
        append(c, k[..., :120].contiguous(), v[..., :120].contiguous())
