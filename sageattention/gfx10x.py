"""
Copyright (c) 2024 by SageAttention team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os
import weakref
from typing import Any, Optional, Tuple, Union

import torch

# Backend selection via environment variable:
#   SAGEATTN_BACKEND=native - HIP native WMMA kernel (default for gfx103x/gfx110x)
#   SAGEATTN_BACKEND=triton - Triton autotune kernel (upstream Triton path)
_BACKEND = os.getenv("SAGEATTN_BACKEND", "native").lower()

# torch >= 2.5 takes enable_gqa on SDPA; older builds expand k/v instead.
try:
    import inspect as _inspect
    _SDPA_HAS_GQA = "enable_gqa" in _inspect.signature(
        torch.nn.functional.scaled_dot_product_attention
    ).parameters
except Exception:  # pragma: no cover - defensive
    _SDPA_HAS_GQA = False

# The two native extensions (_qattn_gfx110x / _qattn_gfx103x) are registered
# under separate torch.ops namespaces, so unlike the downstream fork both can
# be built into the same wheel without schema clashes. We still lazily import
# only the module that matches the current HIP device so that importing the
# package does not eagerly pull in an extension built for another architecture.
_qattn_ops = None
GFX_NATIVE_ENABLED = False
GFX_ARCH_LOADED = None
_import_error = None


def _detect_gfx_arch(device=None):
    """Return 'gfx110x' (RDNA3) or 'gfx103x' (RDNA2) for ``device`` (default: the
    current HIP device), or None."""
    try:
        if not torch.cuda.is_available():
            return None
        index = device.index if isinstance(device, torch.device) else device
        dev = torch.cuda.current_device() if index is None else index
        prop = torch.cuda.get_device_properties(dev)
        name = getattr(prop, "gcnArchName", None) or getattr(prop, "name", "")
        if isinstance(name, str) and name.startswith("gfx"):
            if name.startswith("gfx11"):
                return "gfx110x"
            if name.startswith("gfx103"):
                return "gfx103x"
            return None
        mj = getattr(prop, "major", None)
        if mj == 11:
            return "gfx110x"
        if mj == 10:
            return "gfx103x"
        return None
    except Exception:
        return None


def _get_native_ops():
    """Import the native extension for the current arch and return its ops namespace."""
    global _qattn_ops, GFX_NATIVE_ENABLED, GFX_ARCH_LOADED, _import_error
    if _qattn_ops is not None:
        return _qattn_ops
    arch = _detect_gfx_arch()
    if arch is None:
        raise RuntimeError(
            "sageattention native extension: cannot determine AMD gfx arch of current device. "
            "Supported: gfx110x (RDNA3), gfx103x (RDNA2). "
            "Use backend='triton' or set SAGEATTN_BACKEND=triton."
        )
    try:
        if arch == "gfx110x":
            from . import gfx11x_native_compile  # noqa: F401
            _qattn_ops = torch.ops.sageattention_qattn_gfx110x
        else:
            from . import gfx10x_native_compile  # noqa: F401
            _qattn_ops = torch.ops.sageattention_qattn_gfx103x
        GFX_NATIVE_ENABLED = True
        GFX_ARCH_LOADED = arch
    except Exception as e:
        _import_error = e
        raise RuntimeError(
            f"sageattention native extension (_qattn_{arch}) is not available. "
            f"Build with GPU_ARCHS containing an {arch[:-1]}* arch, e.g.\n"
            "  GPU_ARCHS=gfx1103 pip install -e . --no-build-isolation\n"
            "on a ROCm/HIP system.\nOriginal error: {e}"
        ) from e
    return _qattn_ops


def _sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str,
    is_causal: bool,
    sm_scale: Optional[float],
    return_lse: bool,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Plain SDPA for the cases the RDNA3 native kernels cannot serve.

    That is: a head dim other than 64/128 (including 256 outside gfx110x, with
    tensor_layout "NHD", or with SAGEATTN_NATIVE_256=0), a mask that actually
    blocks something (the native kernels take no mask; the triton kernel refuses
    one together with is_causal and cannot mask head dims above 128), and
    a triton call it cannot serve (fp32, head dim > 256, non-contiguous last
    dim, causal with qo_len != kv_len).  Raising instead made every caller fall
    back itself - ComfyUI logs one ERROR per attention layer (hundreds per step)
    before doing exactly this - so these cases are served here, with the same
    semantics (HND/NHD layout, bool/additive mask, GQA, causal, scale).
    """
    if return_lse:
        raise NotImplementedError("sageattention SDPA fallback cannot return lse")
    if tensor_layout == "HND":
        qb, kb, vb = q, k, v
    else:
        qb, kb, vb = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    mask = attn_mask
    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.is_floating_point() and mask.dtype not in (torch.float32, qb.dtype):
            # SDPA takes bool, float32, or exactly q's dtype; a bf16 q with an
            # fp16 mask (each side built independently) would raise.  Integer
            # masks are left alone, so SDPA rejects them instead of silently
            # reinterpreting them as additive floats.
            mask = mask.to(qb.dtype)
    causal = bool(is_causal)
    if causal and mask is not None and (mask.dtype == torch.bool or mask.is_floating_point()):
        # SDPA refuses is_causal together with an explicit mask. Fold the causal
        # constraint into the mask (top-left aligned, which is what
        # is_causal=True means) instead of dropping either one.
        #
        # The tril is sized from q/k, never from ``mask.shape[-2:]``: a mask is
        # commonly broadcast over the sequence axes ((B,1,1,K) from a padding
        # mask), and a 1x1 tril would fold every query row onto key 0.
        rows, cols = qb.size(-2), kb.size(-2)
        tril = torch.ones(rows, cols, dtype=torch.bool, device=mask.device).tril(0)
        if mask.dtype == torch.bool:
            mask = mask & tril
        else:
            mask = mask.masked_fill(~tril, float("-inf"))
        causal = False
    gqa = kb.size(1) != qb.size(1)
    if gqa and not _SDPA_HAS_GQA:
        # torch < 2.5 has no enable_gqa: expand instead, same numerics.
        rep = qb.size(1) // kb.size(1)
        kb = kb.repeat_interleave(rep, dim=1)
        vb = vb.repeat_interleave(rep, dim=1)
        gqa = False
    kwargs = {"attn_mask": mask, "is_causal": causal, "scale": sm_scale}
    if _SDPA_HAS_GQA:
        kwargs["enable_gqa"] = gqa
    out = torch.nn.functional.scaled_dot_product_attention(qb, kb, vb, **kwargs)
    if tensor_layout != "HND":
        # The native path returns a fresh contiguous tensor in either layout;
        # don't hand back a transposed view, which breaks .view() downstream.
        out = out.transpose(1, 2).contiguous()
    return out


_MASK_NOOP_CACHE: dict[tuple[int, int, int, str], tuple["weakref.ref", bool]] = {}


def _mask_allows_all(mask: torch.Tensor) -> bool:
    """The uncached no-op test: all-True bool, or all-zero additive."""
    if mask.dtype == torch.bool:
        return bool(mask.all())
    if not mask.is_floating_point():
        # An integer mask is neither boolean nor additive; report it as blocking
        # so the backend rejects it instead of silently dropping it (an all-zero
        # int mask would otherwise look like a no-op).
        return False
    # ``.any()`` is the cheap formulation here: one pass, short-circuiting on the
    # device, no full-size temp.  On this ROCm build a 134M-element mask costs
    # 4.6 ms, vs 8.4 ms for ``(mask == 0).all()`` (which materialises the bool)
    # and 38 ms for ``count_nonzero``.
    return not bool(mask.any())


def _mask_is_noop(mask: Optional[torch.Tensor]) -> bool:
    """True when an additive/boolean mask blocks nothing (all zeros / all True).

    The native gfx10x kernel has no attn_mask support. ComfyUI's Ideogram 4.6
    path builds a block mask from the text padding, but the tokenizer never pads,
    so it is all zeros; such a mask is a no-op and the native kernel is exact.
    Any non-trivial mask must go to SDPA instead of being silently dropped.

    An integer mask is never a no-op: it is neither boolean nor additive, so it
    must reach a backend that rejects it rather than run unmasked (an all-zero
    int mask would otherwise pass the additive test).

    The cache is keyed on the mask's identity and ``_version`` and holds a weak
    reference that is verified on every hit: keying on ``data_ptr()`` alone is
    unsafe, because the caching allocator hands the same address to the next
    mask of the same size, so a stale "noop" verdict would silently drop a mask
    that does block something.

    ``_version`` tracks in-place ops (``mask[...] = x``, ``copy_``, ``mul_``,
    including under ``no_grad``/``inference_mode``) but not writes that go
    through ``.data``/``numpy()``, which bypass autograd's version counter by
    design.  A mask that is edited that way between two calls with the same
    tensor object can therefore keep a stale verdict; build a new mask (the
    usual case) or avoid ``.data`` on a cached mask.

    Inference tensors are never cached: they do not track ``_version`` at all
    (reading ``mask._version`` raises) and in-place edits under
    ``torch.inference_mode()`` would not bump it, so there is nothing to key on.
    """
    if mask is None:
        return True
    if mask.is_inference():
        return _mask_allows_all(mask)
    key = (id(mask), mask.numel(), mask._version, str(mask.dtype))
    hit = _MASK_NOOP_CACHE.get(key)
    if hit is not None and hit[0]() is mask:
        return hit[1]
    trivial = _mask_allows_all(mask)
    if len(_MASK_NOOP_CACHE) > 64:
        _MASK_NOOP_CACHE.clear()
    _MASK_NOOP_CACHE[key] = (weakref.ref(mask), trivial)
    return trivial


def gfx10x_sageattn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str,
    is_causal: bool,
    sm_scale: Optional[float],
    return_lse: bool,
    kwargs: dict[str, Any],
    attn_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """ROCm gfx103x / gfx110x native SageAttention path (ported from the RDNA3 fork)."""
    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on CUDA/HIP device."
    assert dtype in [torch.float16, torch.bfloat16, torch.float32], (
        "Input tensors must be fp16, bf16, or fp32."
    )
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    headdim = q.size(-1)

    if sm_scale is None:
        sm_scale = headdim ** -0.5

    if attn_mask is not None and _mask_is_noop(attn_mask):
        # Blocks nothing: drop it so every path below can ignore it (the masked
        # triton kernel and SDPA both have a non-trivial setup cost).
        attn_mask = None

    if tensor_layout == "HND":
        q_len, kv_len_actual = q.size(2), k.size(2)
    else:
        q_len, kv_len_actual = q.size(1), k.size(1)

    # A mask that blocks something is served by SDPA unless the selected backend
    # can apply it itself: the native kernels take no mask at all, and the triton
    # kernel refuses one together with is_causal (and its masked head_dim 256
    # variant asks for 80 KB of LDS, over the 64 KB limit of a gfx10x WGP).
    # This check used to live inside the `headdim not in (64, 128)` branch, which
    # silently dropped masks on the two head dims that are actually used.
    if attn_mask is not None and (
        _BACKEND != "triton" or is_causal or headdim not in (64, 128)
    ):
        return _sdpa_fallback(q, k, v, tensor_layout, is_causal, sm_scale, return_lse,
                              attn_mask=attn_mask)

    if _BACKEND == "triton":
        # Honours the explicit backend choice where the triton kernel can serve
        # it: it pads the head dim up to 256 only, takes fp16/bf16 and a
        # contiguous last dim, and asserts qo_len == kv_len for causal.  Anything
        # else goes to SDPA, as it did before this route was widened to any head
        # dim.
        triton_ok = (headdim <= 256
                     and dtype != torch.float32
                     and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
                     and not (is_causal and q_len != kv_len_actual))
        if triton_ok:
            # It asserts a bool mask or exactly q's dtype, hence the cast
            # (float32 additive masks are legal for SDPA but not there).  Integer
            # masks are left alone so they fail loudly instead of being
            # reinterpreted as additive floats.
            if (attn_mask is not None and attn_mask.is_floating_point()
                    and attn_mask.dtype != q.dtype):
                attn_mask = attn_mask.to(q.dtype)
            from .core import sageattn_qk_int8_pv_fp16_triton
            return sageattn_qk_int8_pv_fp16_triton(
                q, k, v,
                tensor_layout=tensor_layout,
                is_causal=is_causal,
                attn_mask=attn_mask,
                sm_scale=sm_scale,
                return_lse=return_lse,
                **kwargs,
            )
        return _sdpa_fallback(q, k, v, tensor_layout, is_causal, sm_scale, return_lse,
                              attn_mask=attn_mask)

    if headdim not in (64, 128):
        # 256 has a native route, but only on the gfx110x extension: the gfx103x
        # build has no HeadDim=256 instantiation and its catch-all would run the
        # D128 kernel on 256-wide data.
        native_ok = (headdim == 256
                     and os.getenv("SAGEATTN_NATIVE_256", "1") != "0"
                     and tensor_layout == "HND"
                     # Check the tensor's device, not just the current one: on a
                     # mixed gfx10x box the extension is loaded for the current
                     # device, so a 256-wide tensor that lives elsewhere must not
                     # be launched on that code object.
                     and _detect_gfx_arch(q.device) == "gfx110x"
                     and _detect_gfx_arch() == "gfx110x")
        if not native_ok:
            return _sdpa_fallback(q, k, v, tensor_layout, is_causal, sm_scale,
                                  return_lse)
    assert headdim in [64, 128, 256], f"head_dim must be 64, 128 or 256, got {headdim}."

    if return_lse:
        # The native kernels have no lse output.  This used to return an all-zero
        # tensor, which silently contradicts the documented logsumexp; raise like
        # the SDPA fallback instead.  The triton backend does compute it.
        raise NotImplementedError(
            "The gfx10x native kernels do not compute lse. "
            "Use SAGEATTN_BACKEND=triton for return_lse=True."
        )

    input_dtype = dtype
    if dtype == torch.float32:
        v = v.to(torch.float16)
        q = q.to(torch.float16)
        k = k.to(torch.float16)
        dtype = torch.float16

    # The native kernels need head_dim contiguous, and the 16 B vector write-back
    # needs q's batch/head/seq strides to be multiples of 8 halfs.  Callers pass
    # permuted/sliced views legitimately (Ace Music Flash hands in a transposed
    # qkv), so normalise here instead of raising: one copy per call, and only when
    # the layout is not already usable.  Contiguous tensors never take a copy, and
    # the SDPA/triton routes above keep the caller's view.  The fp32 cast runs
    # first: it already writes a fresh buffer (contiguous, or stride-preserving
    # for a dense permuted view, where every outer stride is a multiple of the
    # head dim), so an fp32 input is copied at most once.
    if (q.stride(-1) != 1 or q.stride(0) % 8 or q.stride(1) % 8 or q.stride(2) % 8
            or k.stride(-1) != 1 or v.stride(-1) != 1):
        q = q.contiguous() if (q.stride(-1) != 1 or q.stride(0) % 8
                               or q.stride(1) % 8 or q.stride(2) % 8) else q
        k = k.contiguous() if k.stride(-1) != 1 else k
        v = v.contiguous() if v.stride(-1) != 1 else v

    ops = _get_native_ops()

    layout_code = 1 if tensor_layout == "HND" else 0

    # bm_sel controls the direct kernel's BM (0=default, 1=32, 2=128); only used on gfx1103.
    bm_sel = int(kwargs.get("bm_sel", 0) or os.getenv("SAGEATTN_BM_SEL", "0"))

    o = torch.empty_like(q)

    # gfx1035 (RDNA2) always uses int8 (direct is 4-65x slower than int8 on all
    # shapes); gfx1103 keeps the direct/int8 balance.
    arch = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", None)
    is_gfx103 = isinstance(arch, str) and arch.startswith("gfx103")
    # The direct/int8 split was re-measured on gfx1103 (Radeon 780M, 12 CU) after
    # the kernel-side fixes below; numbers are direct-vs-int8 wall clock at
    # batch 1.  8/16/24/32 heads show the same crossover point.  Upstream's
    # gfx1101 (RX 7800 XT, 60 CU) values are used for every other arch.
    # Negative = direct faster, positive = int8 faster (medians, 7–9 runs).
    #   self,  kv   256   512  1024  1536  2048
    #   direct    -22%  -22%   -4%   +2%  +11%
    #   cross (q*2 < kv), kv 1536  2048  4096  6144  8192
    #   direct              -2%    -9%   -6%   +4%  +18%
    # D64 (fp16, 20 heads): self 1024 -25%, 2048 +1%; causal 2048 -5%, 4096 -6%,
    # 6144 +4%, 8192 +10%, 12288 +15%; cross q=512: 1536 -22%, 6144 -7%,
    # 8192 -22%, and up to -9% at q=1024/kv=16384, i.e. direct always.
    is_gfx1103 = isinstance(arch, str) and arch.startswith("gfx1103")
    if headdim == 256:
        # No direct fp16/bf16 kernel instantiation yet; the int8 QK path (quant
        # prepass + D=256 attention template) is the only native route, so skip
        # the direct/int8 threshold logic entirely.
        use_direct = False
    elif headdim == 64:
        if is_gfx103:
            use_direct = False
        else:
            d64_default = 2048 if tensor_layout == "HND" else 3072
            thr_d64 = int(os.getenv("SAGEATTN_DIRECT_THRESHOLD_D64", str(d64_default)) or d64_default)
            if is_causal:
                d64_causal = 4096 if is_gfx1103 else 8192
                use_direct = (kv_len_actual <= int(os.getenv("SAGEATTN_DIRECT_THRESHOLD_D64_CAUSAL", str(d64_causal)) or d64_causal))
            elif q_len < kv_len_actual:
                # gfx1103: direct wins at every cross size measured (1536..16384).
                d64_cross = (1 << 30) if is_gfx1103 else 0
                use_direct = (kv_len_actual <= int(os.getenv("SAGEATTN_DIRECT_THRESHOLD_D64_CROSS", str(d64_cross)) or d64_cross))
            else:
                use_direct = (kv_len_actual <= thr_d64)
    else:
        if is_gfx103:
            use_direct = False
        else:
            # gfx1103 D128: the direct path wins up to kv=1024 (self) / 4096
            # (q_len*2 < kv_len) and loses from ~1536 / ~6144 onwards, where the
            # int8 QK path's 2x throughput wins (direct is 11% slower at 2048 and
            # 18% slower at q=1024/kv=8192).
            d128_default = 1024 if is_gfx1103 else 6144
            thr_d128 = int(os.getenv("SAGEATTN_DIRECT_THRESHOLD_D128", str(d128_default)) or d128_default)
            if q_len * 2 < kv_len_actual:
                d128_cross = 4096 if is_gfx1103 else 8192
                use_direct = (kv_len_actual <= int(os.getenv("SAGEATTN_DIRECT_THRESHOLD_D128_CROSS", str(d128_cross)) or d128_cross))
            else:
                use_direct = (kv_len_actual <= thr_d128)

    if use_direct:
        # V is handed directly to v_transpose: bf16 is converted to fp16 inside the
        # kernel (saves a standalone cast kernel). V_T [B,H,D,N] has its n dimension
        # padded to a multiple of 64 with zeros to prevent the attn kernel's 32B
        # v_frag_t read from going out of bounds.
        v_attn = v
        kv_heads_n = k.size(1) if tensor_layout == "HND" else k.size(2)
        padded_n = ((kv_len_actual + 63) // 64) * 64
        v_t = torch.empty(
            q.size(0), kv_heads_n, headdim, padded_n,
            device=q.device, dtype=torch.float16
        )
        ops.v_transpose(v_attn, v_t, layout_code)
        v_attn = v_t
        if input_dtype == torch.bfloat16:
            ops.bf16_attn_t(
                q, k, v_attn, o,
                layout_code, int(is_causal), sm_scale, bm_sel
            )
        else:
            ops.fp16_attn_t(
                q, k, v_attn, o,
                layout_code, int(is_causal), sm_scale, bm_sel
            )
    else:
        # int8 path: gfx103x reads the native [B,H,N,D] V directly; gfx110x reads
        # V_T [B,H,D,N] and needs a global transpose first.
        v_native = is_gfx103
        kv_heads_n = k.size(1) if tensor_layout == "HND" else k.size(2)
        if v_native:
            v_for_attn = v
            if tensor_layout == "NHD":
                v16 = v if v.dtype == torch.float16 else v.to(torch.float16)
                if v16.is_contiguous():
                    b_, n_, h_, d_ = v16.shape
                    v_for_attn = v16.as_strided((b_, h_, n_, d_), (n_ * h_ * d_, d_, h_ * d_, 1))
                else:
                    v_for_attn = v16.permute(0, 2, 1, 3).contiguous()
            elif v.dtype != torch.float16:
                v_for_attn = v.to(torch.float16)
            # v_scale placeholder (gfx103x reads native fp16 V and does not read
            # v_scale; it only satisfies the pybind signature).
            v_scale_t = torch.empty(
                q.size(0), kv_heads_n, (kv_len_actual + 31) // 32,
                device=q.device, dtype=torch.float32
            )
        else:
            # gfx110x: bf16 input is converted to fp16 inside v_transpose; pass bf16
            # directly (saves a .to(fp16) cast kernel).
            padded_n = ((kv_len_actual + 63) // 64) * 64
            v_t = torch.empty(
                q.size(0), kv_heads_n, headdim, padded_n,
                device=q.device, dtype=torch.float16
            )
            ops.v_transpose(v, v_t, layout_code)
            v_for_attn = v_t
            # v_scale placeholder (kernel does not read it); only satisfies the pybind signature.
            v_scale_t = torch.empty(
                q.size(0), kv_heads_n, (kv_len_actual + 31) // 32,
                device=q.device, dtype=torch.float32
            )
        o_int8 = o

        # smooth_k: K is mean-subtracted before quantization; default False.
        smooth_k = kwargs.get("smooth_k", False)
        if smooth_k:
            k_mean = ops.mean_seq(k, layout_code)
        else:
            k_mean = torch.empty(0, device=q.device, dtype=q.dtype)
        # v10 INQ (in-kernel Q int8 quant): for small kv the prepass Q-quantization
        # round-trip dominates end-to-end time; the main kernel quantizes Q from the
        # fp16/bf16 source in-kernel and the prepass skips Q. Only gfx103x supports
        # this (gfx110x's main kernel ignores q_fp and must use the prepass q_int8).
        # Disabling INQ worsens non-causal small-kv accuracy.
        q_skip_inq = False
        q_fp = q
        if is_gfx103:
            v10_on = True
            ipv_on = False
            inq_wanted = (kv_len_actual <= 1024)
            q_skip_inq = bool(
                headdim in (64, 128) and not is_causal and v10_on and not ipv_on and inq_wanted
                and q.is_contiguous()
            )
            if q_skip_inq and tensor_layout == "NHD":
                b_, s_, h_, d_ = q.shape
                q_fp = q.as_strided((b_, h_, s_, d_), (s_ * h_ * d_, d_, h_ * d_, 1))
        q_int8, q_scale, k_int8, k_scale = ops.quant_qk_int8(
            q, k, k_mean, layout_code, sm_scale, int(q_skip_inq)
        )
        # Signature includes v_scale and q_fp; both extensions rebuild against this
        # signature (schema must match).
        ops.qk_int8_sv_bf16_attn_t(
            q_int8, k_int8, v_for_attn, o_int8,
            q_scale, k_scale, v_scale_t,
            layout_code, int(is_causal), sm_scale,
            q_fp if is_gfx103 else torch.empty(0, device=q.device, dtype=q.dtype)
        )

    if input_dtype == torch.float32:
        o = o.to(torch.float32)

    return o


def sageattn_qk_int8_pv_fp16_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    **kwargs: Any,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    return gfx10x_sageattn(
        q, k, v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        return_lse=return_lse,
        **kwargs,
    )