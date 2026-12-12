#!/usr/bin/env python3
"""gfx10x native-path regressions: mask routing, causal folding, head_dim 256.

Runs on any ROCm box with the gfx10x extension built; skips elsewhere.
    python tests/test_gfx10x.py      # or: pytest tests/test_gfx10x.py
"""

import torch
import torch.nn.functional as F

from sageattention import sageattn
from sageattention import gfx10x
from sageattention.gfx10x import _detect_gfx_arch, _mask_is_noop

ARCH = _detect_gfx_arch()

# The suite pins the native path: SAGEATTN_BACKEND is read at import time, and a
# user with it exported would otherwise see the native expectations fail (the
# triton backend returns lse for masked calls, for instance).  Under pytest this
# is an autouse fixture, so the pin does not leak into the other test modules of
# the same session; the standalone runner pins it in main().
try:
    import pytest
except ImportError:  # standalone run
    pytest = None

try:
    import triton  # noqa: F401
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if pytest is not None:
    pytestmark = pytest.mark.skipif(
        not torch.cuda.is_available() or ARCH not in ("gfx110x", "gfx103x"),
        reason="needs the gfx10x native extension on a gfx10x device",
    )

    @pytest.fixture(autouse=True)
    def _pin_native_backend(monkeypatch):
        monkeypatch.setattr(gfx10x, "_BACKEND", "native")

# pytest.skip() raises a BaseException, which the standalone runner below would
# not swallow, so these skips have to happen at collection time.
only_gfx110x = (
    pytest.mark.skipif(ARCH != "gfx110x", reason="no native head_dim 256 kernel")
    if pytest is not None else (lambda fn: fn)
)
only_triton = (
    pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")
    if pytest is not None else (lambda fn: fn)
)


def ref_attention(q, k, v, mask=None, causal=False):
    """float32 reference with plain matmul/softmax (independent of SDPA)."""
    q, k, v = q.float(), k.float(), v.float()
    scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
    if causal:
        rows, cols = scores.shape[-2], scores.shape[-1]
        scores = scores.masked_fill(
            ~torch.ones(rows, cols, dtype=torch.bool, device=scores.device).tril(0),
            float("-inf"),
        )
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask
    return torch.softmax(scores, dim=-1) @ v


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _qkv(b, h, n, d, dtype=torch.float16):
    torch.manual_seed(0)
    return [torch.randn(b, h, n, d, device="cuda", dtype=dtype) for _ in range(3)]


def test_causal_with_broadcast_mask():
    """A (B,1,1,K) mask plus is_causal must not collapse the causal triangle."""
    n = 128
    q, k, v = _qkv(1, 4, n, 128)
    mask = torch.zeros(1, 1, 1, n, device="cuda", dtype=torch.float16)
    mask[..., 3] = float("-inf")
    got = sageattn(q, k, v, tensor_layout="HND", is_causal=True, attn_mask=mask)
    want = ref_attention(q, k, v, mask, causal=True)
    assert rel(got, want) < 2e-2, rel(got, want)
    # the failure mode was every row becoming v[key 0]
    assert not torch.allclose(got, v[:, :, 0:1, :].expand_as(got), atol=1e-3)


def test_causal_with_full_bool_mask():
    n = 128
    q, k, v = _qkv(1, 4, n, 128)
    mask = torch.ones(1, 4, n, n, device="cuda", dtype=torch.bool)
    mask[..., 7] = False
    got = sageattn(q, k, v, tensor_layout="HND", is_causal=True, attn_mask=mask)
    want = ref_attention(q, k, v, mask, causal=True)
    assert rel(got, want) < 2e-2, rel(got, want)


def test_noop_mask_uses_native_kernel():
    """A mask that blocks nothing must be bit-identical to no mask at all."""
    q, k, v = _qkv(1, 4, 128, 128)
    plain = sageattn(q, k, v, tensor_layout="HND")
    for mask in (
        torch.ones(1, 1, 1, 128, device="cuda", dtype=torch.bool),
        torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16),
        torch.zeros(1, 1, 128, 128, device="cuda", dtype=torch.bfloat16),
    ):
        assert torch.equal(sageattn(q, k, v, tensor_layout="HND", attn_mask=mask), plain)


def test_real_mask_is_honoured():
    q, k, v = _qkv(1, 4, 128, 64)
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
    mask[..., 5] = float("-inf")
    got = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask)
    plain = sageattn(q, k, v, tensor_layout="HND")
    assert rel(got, plain) > 1e-2  # the mask changed something
    assert rel(got, ref_attention(q, k, v, mask)) < 2e-2


def test_noop_mask_cache_invalidated_by_inplace_write():
    q, k, v = _qkv(1, 4, 128, 64)
    plain = sageattn(q, k, v, tensor_layout="HND")
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
    assert torch.equal(sageattn(q, k, v, tensor_layout="HND", attn_mask=mask), plain)
    mask[..., 11] = float("-inf")  # in place: must bump _version and re-evaluate
    assert not _mask_is_noop(mask)
    assert rel(sageattn(q, k, v, tensor_layout="HND", attn_mask=mask), plain) > 1e-2


def test_mask_noop_under_inference_mode():
    q, k, v = _qkv(1, 4, 128, 64)
    with torch.inference_mode():
        mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
        mask[..., 2] = float("-inf")
        got = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask)
        want = ref_attention(q, k, v, mask)
        assert rel(got, want) < 2e-2, rel(got, want)


@only_gfx110x
def test_head_dim_256():
    if ARCH != "gfx110x":  # standalone run, where the decorator is a no-op
        return
    for n in (256, 1024):
        for causal in (False, True):
            q, k, v = _qkv(1, 8, n, 256)
            got = sageattn(q, k, v, tensor_layout="HND", is_causal=causal)
            want = ref_attention(q, k, v, causal=causal)
            assert rel(got, want) < 5e-2, (n, causal, rel(got, want))


@only_gfx110x
def test_head_dim_256_nhd_matches_sdpa():
    if ARCH != "gfx110x":  # standalone run
        return
    q, k, v = _qkv(1, 8, 512, 256)
    got = sageattn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), tensor_layout="NHD")
    want = ref_attention(q, k, v)
    assert rel(got.transpose(1, 2), want) < 5e-2


def test_mixed_mask_dtype():
    """bf16 q with an fp16 mask (built independently) must not raise from SDPA."""
    q, k, v = _qkv(1, 4, 128, 128, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
    mask[..., 9] = float("-inf")
    got = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask)
    assert rel(got, ref_attention(q, k, v, mask)) < 2e-2


def test_integer_mask_is_rejected():
    """An int mask must raise, not be reinterpreted as additive or dropped."""
    q, k, v = _qkv(1, 4, 128, 64)
    for fill in (0, 1):  # all-zero must not look like a no-op either
        mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.int64)
        mask[..., 5] = fill
        for causal in (False, True):
            try:
                sageattn(q, k, v, tensor_layout="HND", is_causal=causal, attn_mask=mask)
            except RuntimeError:
                continue
            raise AssertionError(
                f"expected RuntimeError for an integer mask, fill={fill} causal={causal}"
            )


def test_masked_return_lse_raises():
    """The SDPA fallback has no lse; a masked call must say so instead of faking it."""
    q, k, v = _qkv(1, 4, 128, 128)
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
    mask[..., 1] = float("-inf")
    try:
        sageattn(q, k, v, tensor_layout="HND", attn_mask=mask, return_lse=True)
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError for masked return_lse")


def test_native_return_lse_raises():
    """The native kernels have no lse: raise instead of returning zeros."""
    for d in (64, 256):
        q, k, v = _qkv(1, 4, 64, d)
        try:
            sageattn(q, k, v, tensor_layout="HND", return_lse=True)
        except NotImplementedError:
            continue
        raise AssertionError(f"expected NotImplementedError for native return_lse, d={d}")


def test_noncontiguous_native_inputs():
    """Permuted/sliced views are normalised, not rejected (Ace Music Flash)."""
    # Head-dim-strided views: the native kernel needs stride(-1) == 1.
    bq = torch.randn(2, 4, 96, 128, device="cuda", dtype=torch.float16)
    bk = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.float16)
    bv = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.float16)
    q, k, v = bq[..., ::2], bk[..., ::2], bv[..., ::2]
    out = sageattn(q, k, v, tensor_layout="HND")
    assert out.is_contiguous()
    assert rel(out, ref_attention(q, k, v)) < 2e-2

    # NHD views of an HND base: head dim contiguous, sequence/head strides
    # permuted.  These are the tensors Ace Music Flash passes.
    hq = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)
    hk = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)
    hv = torch.randn(2, 4, 128, 64, device="cuda", dtype=torch.float16)
    out_n = sageattn(hq.transpose(1, 2), hk.transpose(1, 2), hv.transpose(1, 2),
                     tensor_layout="NHD")
    assert rel(out_n.transpose(1, 2), ref_attention(hq, hk, hv)) < 2e-2

    # NHD view with a strided head dim: copied to an NHD-contiguous buffer.
    gq = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.float16)
    gk = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.float16)
    gv = torch.randn(2, 4, 128, 128, device="cuda", dtype=torch.float16)
    qs, ks, vs = (gq.transpose(1, 2)[..., ::2], gk.transpose(1, 2)[..., ::2],
                  gv.transpose(1, 2)[..., ::2])
    out_s = sageattn(qs, ks, vs, tensor_layout="NHD")
    assert out_s.is_contiguous()
    assert rel(out_s.transpose(1, 2),
               ref_attention(gq[..., ::2], gk[..., ::2], gv[..., ::2])) < 2e-2

    # fp32 + strided head dim: the dtype cast copies first, so the normalisation
    # must look at the cast tensor rather than the original view.
    fq = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.float32)[..., ::2]
    fk = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.float32)[..., ::2]
    fv = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.float32)[..., ::2]
    out_f = sageattn(fq, fk, fv, tensor_layout="HND")
    assert out_f.dtype == torch.float32
    assert rel(out_f, ref_attention(fq, fk, fv)) < 5e-2

    # Head dim contiguous but q's batch stride is not a multiple of 8 halfs
    # (4*65*71 % 8 == 4), so the 16 B write-back needs a copy of q.
    base = torch.randn(2, 4, 65, 71, device="cuda", dtype=torch.float16)
    qa = base[..., 7:]
    assert qa.stride(-1) == 1 and qa.stride(0) % 8 != 0
    ka = torch.randn(2, 4, 65, 64, device="cuda", dtype=torch.float16)
    va = torch.randn(2, 4, 65, 64, device="cuda", dtype=torch.float16)
    out_a = sageattn(qa, ka, va, tensor_layout="HND")
    assert rel(out_a, ref_attention(qa, ka, va)) < 2e-2

    if ARCH == "gfx110x":
        # head_dim 256 goes through the new native route with the same copy.
        bq = torch.randn(1, 4, 96, 512, device="cuda", dtype=torch.float16)
        bk = torch.randn(1, 4, 128, 512, device="cuda", dtype=torch.float16)
        bv = torch.randn(1, 4, 128, 512, device="cuda", dtype=torch.float16)
        q2, k2, v2 = bq[..., ::2], bk[..., ::2], bv[..., ::2]
        out2 = sageattn(q2, k2, v2, tensor_layout="HND")
        assert rel(out2, ref_attention(q2, k2, v2)) < 5e-2


def test_nhd_fallback_is_contiguous():
    """The fallback must return the same layout as the native path (not a view)."""
    q, k, v = _qkv(1, 4, 128, 64)
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.float16)
    mask[..., 3] = float("-inf")
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    got = sageattn(q, k, v, tensor_layout="NHD", attn_mask=mask)
    assert got.is_contiguous()
    assert rel(got.transpose(1, 2), ref_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                  v.transpose(1, 2), mask)) < 2e-2


@only_triton
def test_triton_masked_routing():
    """The triton backend takes real masks itself, except causal (it asserts) and
    head_dim 256 (its masked variant needs 80 KB of LDS).  Both must not raise."""
    if not HAS_TRITON:  # standalone run, where the decorator is a no-op
        return
    from sageattention import core

    q, k, v = _qkv(1, 4, 128, 64)
    # bf16 mask on fp16 q on purpose: the triton kernel wants exactly q's dtype.
    mask = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    mask[..., 5] = float("-inf")
    old, orig = gfx10x._BACKEND, core.sageattn_qk_int8_pv_fp16_triton
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs.get("attn_mask"))
        return orig(*args, **kwargs)

    gfx10x._BACKEND = "triton"
    core.sageattn_qk_int8_pv_fp16_triton = spy
    try:
        got = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask)
        assert rel(got, ref_attention(q, k, v, mask)) < 5e-2
        assert len(seen) == 1 and seen[0] is not None      # mask reached triton
        assert seen[0].dtype == torch.float16              # cast to q's dtype

        got = sageattn(q, k, v, tensor_layout="HND", is_causal=True, attn_mask=mask)
        assert rel(got, ref_attention(q, k, v, mask, causal=True)) < 2e-2
        assert len(seen) == 1                              # causal+mask -> SDPA

        q2, k2, v2 = _qkv(1, 2, 64, 256)
        m2 = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.float16)
        m2[..., 3] = float("-inf")
        got = sageattn(q2, k2, v2, tensor_layout="HND", attn_mask=m2)
        assert rel(got, ref_attention(q2, k2, v2, m2)) < 2e-2
        assert len(seen) == 1                              # 256 + mask -> SDPA
    finally:
        core.sageattn_qk_int8_pv_fp16_triton = orig
        gfx10x._BACKEND = old


@only_triton
def test_triton_additive_mask_fully_blocked():
    """An additive mask may contain -inf; a fully-blocked block must not NaN.

    The kernel used to compute m_ij = -inf and then qk - m_ij = -inf - -inf,
    poisoning the row.  Both a wholly-masked leading block and a single fully
    blocked row (which a whole-block skip alone cannot handle) are checked.
    """
    if not HAS_TRITON:  # standalone run, where the decorator is a no-op
        return
    q, k, v = _qkv(1, 8, 512, 128)
    old = gfx10x._BACKEND
    gfx10x._BACKEND = "triton"
    try:
        mask = torch.zeros(512, 512, device="cuda", dtype=torch.float16)
        mask[:, :256] = float("-inf")
        got = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask)
        assert torch.isfinite(got).all(), "fully-masked leading blocks produced NaN"
        assert rel(got, ref_attention(q, k, v, mask)) < 3e-2

        # Every seventh key blocked plus one row blocked for every key: no block
        # is wholly -inf, so the fix has to survive a per-row -inf as well.
        mask2 = torch.zeros(512, 512, device="cuda", dtype=torch.float16)
        mask2[:, ::7] = float("-inf")
        mask2[7, :] = float("-inf")
        got2 = sageattn(q, k, v, tensor_layout="HND", attn_mask=mask2)
        assert torch.isfinite(got2).all(), "a fully-masked row produced NaN"
        want2 = ref_attention(q, k, v, mask2)
        keep = torch.arange(512, device="cuda") != 7
        assert rel(got2[:, :, keep], want2[:, :, keep]) < 3e-2
        assert torch.equal(got2[:, :, 7], torch.zeros_like(got2[:, :, 7]))
    finally:
        gfx10x._BACKEND = old


def test_unsupported_head_dim_falls_back():
    q, k, v = _qkv(1, 4, 128, 192)
    got = sageattn(q, k, v, tensor_layout="HND")
    assert got.shape == q.shape
    assert rel(got, ref_attention(q, k, v)) < 5e-2


def main():
    if not torch.cuda.is_available() or ARCH not in ("gfx110x", "gfx103x"):
        print(f"skipped: arch={ARCH} cuda={torch.cuda.is_available()}")
        return
    # The expectations below are the native path's; under pytest the autouse
    # fixture does this, here nobody else can.
    old_backend = gfx10x._BACKEND
    gfx10x._BACKEND = "native"
    failures = 0
    try:
        for name, fn in sorted(globals().items()):
            if not name.startswith("test_") or not callable(fn):
                continue
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    finally:
        gfx10x._BACKEND = old_backend
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
