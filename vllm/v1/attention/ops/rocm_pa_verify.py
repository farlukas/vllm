# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative-decode verify attention for `ROCM_AITER_FA` on gfx1250, on AITER's
ASM paged-attention kernels (`aiter.pa_decode_bf16`).

If `supports_config` accepts the config and `supports_layer` every `ROCM_AITER_FA`
layer (none of them a drafter layer), the model runs the verify on the ASM
kernels. They need 256-token KV blocks in AITER's head-major byte order
(aiter.pa_decode_bf16_kv_offsets): one block of a layer's cache is one page
[2 (K, V), kv_heads, 16 KiB], each KV head's 256 x 64 fp8 values in WMMA fragment
order (V transposed). The page has the bytes of the default (kv_heads, 256, 2 * 64)
block, so only the byte order inside a block changes. Only the ASM kernels use
256-token blocks, so the backend tells from the block size that a layer uses them.

`write_kv` writes that layout and `kv_offsets` gives it to the backend's gather.
`decode` runs a uniform q_len-8 decode batch: the full-attention layers on the
persistent kernels (metadata from `make_metadata`, updated once per step by the
metadata builder) with fuse_mode "off" and a parallel merge of the split rows,
which is faster than the kernels' own merge; the sliding-window layers on the
sliding-window verify kernels. The builder sends any other decode batch to the
extend path; with static 7-token speculative decoding, FULL CUDA graphs only run
uniform q_len-8 decode batches.
"""

import dataclasses
from typing import TYPE_CHECKING

import torch

from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import max_decode_query_len

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionLayer
    from vllm.v1.attention.backends.rocm_aiter_fa import (
        AiterFlashAttentionImpl,
        AiterFlashAttentionMetadata,
    )

logger = init_logger(__name__)

PAGE = 256  # tokens in a KV block of the ASM kernels (one head-major page)
HEAD_DIM = 64
HEAD_BYTES = PAGE * HEAD_DIM  # one KV head's K (or V) of a page
GQA = 8
VERIFY_Q_LEN = 8
MAX_BATCH = 1024  # requests of AITER's GPU metadata generator


def supports_config(vllm_config: "VllmConfig") -> bool:
    """Whether the config allows the ASM kernels: gfx1250, a bf16 model and static
    7-token speculative decoding, with nothing that could change their 256-token
    block size later."""
    if vllm_config.model_config is None:
        return False
    from vllm.platforms.rocm import on_gfx1250

    spec_config = vllm_config.speculative_config
    cache_config = vllm_config.cache_config
    if not (
        on_gfx1250()
        and spec_config is not None
        and not spec_config.uses_dynamic_speculative_decoding()
        and not spec_config.enable_adaptive_verification
        and max_decode_query_len(vllm_config) == VERIFY_Q_LEN
        and vllm_config.scheduler_config.max_num_seqs <= MAX_BATCH
        and not vllm_config.attention_config.use_non_causal
        and vllm_config.kv_transfer_config is None
        and vllm_config.model_config.dtype == torch.bfloat16
        and not vllm_config.model_config.is_hybrid
        and not cache_config.kv_cache_dtype_skip_layers
        and (
            not cache_config.user_specified_block_size
            or cache_config.block_size % PAGE == 0
        )
        and not rocm_aiter_ops.is_shuffle_kv_cache_enabled()
    ):
        return False
    import aiter

    return hasattr(aiter, "update_pa_decode_bf16_metadata_")


def supports_layer(impl: "AiterFlashAttentionImpl") -> bool:
    """Whether a layer fits the ASM kernels: an FP8 e4m3 cache, head size 64
    and GQA 8 with 2 or 4 KV heads, no ALiBi, sinks, soft cap or KV sharing."""
    return (
        impl.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and impl.head_size == HEAD_DIM
        and impl.num_heads == GQA * impl.num_kv_heads
        and impl.num_kv_heads in (2, 4)
        and impl.alibi_slopes is None
        and impl.sinks is None
        and not impl.logits_soft_cap
        and impl.kv_sharing_target_layer_name is None
    )


def kv_view(kv_cache: torch.Tensor, num_kv_heads: int) -> torch.Tensor:
    """The head-major [num_blocks, 2 (K, V), kv_heads, 16 KiB] view of a layer's
    KV cache. The blocks must be packed: the persistent kernels read the pages at
    a fixed stride."""
    if not kv_cache.is_contiguous():
        raise RuntimeError(
            "The ASM kernels need packed KV cache blocks; got shape "
            f"{tuple(kv_cache.shape)} stride {kv_cache.stride()}"
        )
    return kv_cache.view(kv_cache.shape[0], 2, num_kv_heads, HEAD_BYTES)


@triton.jit
def kv_offsets(t, d):
    """Byte offsets of K and V at token `t` of the page and dim `d` in one KV
    head's 16 KiB block (aiter.pa_decode_bf16_kv_offsets)."""
    j = t // 64
    tau = t % 64
    tt = tau // 16
    r = tau % 16
    c = d // 32
    hh = (d % 32) // 16
    i = d % 16
    k_off = 4096 * j + (2 * tt + c) * 512 + 16 * (r + 16 * hh) + i
    dd = d // 16
    hv = (tau % 16) // 8
    kk = tau % 8
    v_off = 4096 * j + (2 * dd + tt // 2) * 512 + 16 * (i + 16 * hv) + 8 * (tt % 2) + kk
    return k_off, v_off


@triton.jit
def _write_kv_kernel(
    key_ptr,
    value_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_ptr,
    k_scale_ptr,
    v_scale_ptr,
    key_s0,
    key_s1,
    value_s0,
    value_s1,
    page_s,
    D: tl.constexpr,
):
    tok = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slot_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    page = slot // 256
    t = slot % 256
    d = tl.arange(0, D)
    k = tl.load(key_ptr + tok.to(tl.int64) * key_s0 + h * key_s1 + d).to(tl.float32)
    v = tl.load(value_ptr + tok.to(tl.int64) * value_s0 + h * value_s1 + d).to(
        tl.float32
    )
    k = tl.clamp(k / tl.load(k_scale_ptr), -448.0, 448.0)
    v = tl.clamp(v / tl.load(v_scale_ptr), -448.0, 448.0)
    k_off, v_off = kv_offsets(t, d)
    base = page * page_s + h * 16384
    tl.store(k_cache_ptr + base + k_off, k.to(k_cache_ptr.dtype.element_ty))
    tl.store(v_cache_ptr + base + v_off, v.to(v_cache_ptr.dtype.element_ty))


def write_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Key / value [>= n, kv_heads, 64] (n = slot_mapping.numel(); padded rows
    past n are not read), fp32 per-tensor scales [1]; slot = block * 256 +
    token, negative slots skipped."""
    n = slot_mapping.shape[0]
    if n == 0:
        return
    _write_kv_kernel[(n, key_cache.shape[1])](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        k_scale,
        v_scale,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        key_cache.stride(0),
        D=HEAD_DIM,
        num_warps=1,
    )


@triton.jit
def _merge_kernel(
    split_o,
    split_lse,
    reduce_indptr,
    final_map,
    partial_map,
    info,
    out,
    so_row,
    so_head,
    lse_row,
    out_row,
    out_head,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """One program = (group, query row, head), one pass with an online rescale.
    split_o: normalized fp16 partial outputs; split_lse: log2-domain LSE (the
    persistent ASM kernels' split format)."""
    g = tl.program_id(0)
    # The groups of the last metadata update; the tables past them are stale.
    if g >= tl.load(info + 3):
        return
    i = tl.program_id(1)
    h = tl.program_id(2)
    s0 = tl.load(reduce_indptr + g)
    s1 = tl.load(reduce_indptr + g + 1)
    if s1 <= s0:
        return
    r0 = tl.load(final_map + 2 * g)
    d = tl.arange(0, D)
    mx = float("-inf")
    acc = tl.zeros([D], tl.float32)
    den = 0.0
    for s in range(s0, s1, BLOCK_S):
        k = s + tl.arange(0, BLOCK_S)
        ok = k < s1
        p = tl.load(partial_map + k, mask=ok, other=0)
        row = (p + i).to(tl.int64)
        lse = tl.load(split_lse + row * lse_row + h, mask=ok, other=float("-inf"))
        o = tl.load(
            split_o + row[:, None] * so_row + h * so_head + d[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        m_new = tl.maximum(mx, tl.max(lse, 0))
        # 0 while every LSE so far is -inf, so that exp2 never sees -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(mx - m_ref)
        w = tl.where(ok, tl.exp2(lse - m_ref), 0.0)
        acc = acc * alpha + tl.sum(w[:, None] * o.to(tl.float32), 0)
        den = den * alpha + tl.sum(w, 0)
        mx = m_new
    tl.store(
        out + (r0 + i).to(tl.int64) * out_row + h * out_head + d,
        (acc / den).to(out.dtype.element_ty),
    )


def _merge(meta, out: torch.Tensor, max_groups: int) -> None:
    """Merge the split rows of a fuse_mode "off" launch into out [rows, heads,
    64] (bf16). max_groups = the launch's batch (a static grid; groups past the
    real count are empty)."""
    so = meta.split_o.view(meta.split_o.shape[0], -1, HEAD_DIM)
    lse = meta.split_lse.view(meta.split_lse.shape[0], -1)
    heads = so.shape[1]
    _merge_kernel[(max_groups, VERIFY_Q_LEN, heads)](
        so,
        lse,
        meta.reduce_indptr,
        meta.reduce_final_map,
        meta.reduce_partial_map,
        meta.info,
        out,
        so.stride(0),
        so.stride(1),
        lse.stride(0),
        out.stride(0),
        out.stride(1),
        D=HEAD_DIM,
        BLOCK_S=64,
        num_warps=1,
    )


def make_metadata(max_batch: int, row_stride: int, kv_heads: int, device: torch.device):
    """Persistent full-attention metadata (GPU generator, block-table mode),
    fuse_mode "off"."""
    import aiter

    meta = aiter.get_pa_decode_bf16_metadata(
        None,
        VERIFY_Q_LEN,
        kv_heads,
        max_batch=max_batch,
        row_stride=row_stride,
        device=device,
    )
    return dataclasses.replace(meta, fuse_mode="off")


def update_metadata(meta, seq_lens: torch.Tensor) -> None:
    """One GPU kernel, no sync. seq_lens: device int32 [num_decodes] (padded
    entries 0 end the batch)."""
    import aiter

    aiter.update_pa_decode_bf16_metadata_(meta, seq_lens)


def decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    attn_metadata: "AiterFlashAttentionMetadata",
    num_decodes: int,
    num_decode_tokens: int,
    softmax_scale: float,
    window_left: int,
    layer: "AttentionLayer",
) -> None:
    """Attention for the uniform q_len-8 decode requests of a step.

    query / output: [tokens, heads, 64], the decode rows first; output bf16, query
    bf16 or FP8 that the model scaled by `layer._q_scale`. The builder prepared
    `asm_meta` (full attention) and `asm_rows` (sliding window)."""
    import aiter

    md = attn_metadata.decode_metadata
    assert md is not None
    windowed = window_left >= 0
    output = output[:num_decode_tokens]
    query = query[:num_decode_tokens]
    if query.dtype != torch.float8_e4m3fn:
        query = ops.scaled_fp8_quant(query.flatten(1), layer._q_scale)[0].view_as(query)
    aiter.pa_decode_bf16(
        query,
        key_cache,
        value_cache,
        attn_metadata.block_table[:num_decodes].reshape(-1),
        attn_metadata.seq_lens[:num_decodes],
        softmax_scale,
        md.asm_rows if windowed else None,
        mtp=VERIFY_Q_LEN - 1,
        query_scale=layer._q_scale_float,
        key_scale=layer._k_scale_float,
        value_scale=layer._v_scale_float,
        out=output,
        kv_layout="head_major",
        window_left=window_left,
        metadata=None if windowed else md.asm_meta,
    )
    if not windowed:
        _merge(md.asm_meta, output, num_decodes)
    logger.info_once(
        "AITER ASM verify attention kernels active for %s layers.",
        "sliding-window" if windowed else "full-attention",
    )
