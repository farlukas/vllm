# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_kv_cache_update,
)
from vllm.models.muse_spark.common.ops.fused_qk_norm_rope_kv import (
    fused_qk_norm_rope_kv_insert,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.ops import rocm_pa_verify


def rocm_fused_qk_norm_rope_kv_insert(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    layer_name: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
) -> torch.Tensor | None:
    """Norm/rotate and insert KV; return FP8 Q when all attention tokens use it."""
    if torch.compiler.is_compiling():
        torch.ops.vllm.muse_spark_fused_qk_norm_rope_kv_insert(
            qkv,
            positions,
            cos_sin_cache,
            _encode_layer_name(layer_name),
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            eps,
        )
        return None
    return _fused_insert(
        qkv,
        positions,
        cos_sin_cache,
        layer_name,
        num_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps,
        fp8_query=True,
    )


def _fused_insert(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    layer_name: str,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    fp8_query: bool,
) -> torch.Tensor | None:
    metadata, attn_layer, kv_cache, _ = get_attention_context(layer_name)
    if kv_cache.numel() > 0 and kv_cache.shape[2] == rocm_pa_verify.PAGE:
        q_fp8 = None
        if (
            fp8_query
            and metadata is not None
            and metadata.num_decode_tokens == metadata.num_actual_tokens
        ):
            # Only decode tokens: all go to the ASM kernels, which take FP8 Q.
            q_fp8 = torch.empty(
                (qkv.shape[0], num_heads * head_dim),
                dtype=torch.float8_e4m3fn,
                device=qkv.device,
            )
        ops.fused_muse_spark_qknorm_rope_kv_insert(
            qkv,
            positions,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
            cos_sin_cache=cos_sin_cache,
            rotary_dim=rotary_dim,
            q_fp8_out=q_fp8,
            q_scale=None if q_fp8 is None else attn_layer._q_scale,
        )
        q_size, kv_size = num_heads * head_dim, num_kv_heads * head_dim
        kv = qkv[:, q_size : q_size + 2 * kv_size].unflatten(-1, (2, -1, head_dim))
        unified_kv_cache_update(kv[:, 0], kv[:, 1], layer_name)
        return q_fp8
    return fused_qk_norm_rope_kv_insert(
        qkv,
        positions,
        cos_sin_cache,
        layer_name,
        num_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps,
    )


def _muse_spark_fused_qk_norm_rope_kv_insert(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    layer_name: LayerNameType,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
) -> None:
    # A custom op cannot return the FP8 Q, which only some steps make.
    _fused_insert(
        qkv,
        positions,
        cos_sin_cache,
        _resolve_layer_name(layer_name),
        num_heads,
        num_kv_heads,
        head_dim,
        rotary_dim,
        eps,
        fp8_query=False,
    )


def _muse_spark_fused_qk_norm_rope_kv_insert_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    layer_name: LayerNameType,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
) -> None:
    return


if current_platform.is_rocm():
    direct_register_custom_op(
        op_name="muse_spark_fused_qk_norm_rope_kv_insert",
        op_func=_muse_spark_fused_qk_norm_rope_kv_insert,
        fake_impl=_muse_spark_fused_qk_norm_rope_kv_insert_fake,
        mutates_args=["qkv"],
    )
