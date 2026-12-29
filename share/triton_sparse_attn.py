
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _sparse_query_fwd(
        q_ptr, k_ptr, v_ptr, o_ptr, pos_ptr,
        stride_qb, stride_qh: tl.constexpr,
        stride_qm: tl.constexpr, stride_qd: tl.constexpr,
        stride_kb, stride_kh: tl.constexpr,
        stride_kn: tl.constexpr, stride_kd: tl.constexpr,
        stride_vb, stride_vh: tl.constexpr,
        stride_vn: tl.constexpr, stride_vd: tl.constexpr,
        stride_ob, stride_oh: tl.constexpr,
        stride_om: tl.constexpr, stride_od: tl.constexpr,
        n_query, n_key, n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr,
        sm_scale,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        block_m = tl.program_id(0)
        bh = tl.program_id(1)
        batch = bh // n_q_heads
        q_head = bh - batch * n_q_heads
        groups = n_q_heads // n_kv_heads
        kv_head = q_head // groups

        offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)

        q = tl.load(
            q_ptr + batch * stride_qb + q_head * stride_qh
            + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=offs_m[:, None] < n_query,
            other=0.0,
        )
        q_pos = tl.load(pos_ptr + offs_m, mask=offs_m < n_query, other=-1)

        scale_log2 = sm_scale * 1.4426950408889634
        m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
        for start_n in range(0, n_key, BLOCK_N):
            key_idx = start_n + offs_n
            k = tl.load(
                k_ptr + batch * stride_kb + kv_head * stride_kh
                + key_idx[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=key_idx[:, None] < n_key,
                other=0.0,
            )
            scores = tl.dot(q, tl.trans(k)) * scale_log2
            causal = key_idx[None, :] <= q_pos[:, None]
            valid = (offs_m[:, None] < n_query) & (key_idx[None, :] < n_key) & causal
            scores = tl.where(valid, scores, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.exp2(m_i - m_ij)
            probs = tl.exp2(scores - m_ij[:, None])
            probs = tl.where(valid, probs, 0.0)
            l_i = l_i * alpha + tl.sum(probs, axis=1)

            v = tl.load(
                v_ptr + batch * stride_vb + kv_head * stride_vh
                + key_idx[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=key_idx[:, None] < n_key,
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(probs.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        tl.store(
            o_ptr + batch * stride_ob + q_head * stride_oh
            + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
            acc,
            mask=offs_m[:, None] < n_query,
        )


def _repeat_kv(hidden: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return hidden
    batch, kv_heads, length, head_dim = hidden.shape
    return (
        hidden[:, :, None, :, :]
        .expand(batch, kv_heads, groups, length, head_dim)
        .reshape(batch, kv_heads * groups, length, head_dim)
    )


def sparse_query_attention_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_positions: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    q_heads = int(query.shape[1])
    kv_heads = int(key.shape[1])
    n_key = int(key.shape[2])
    key_rep = _repeat_kv(key, q_heads // kv_heads)
    val_rep = _repeat_kv(value, q_heads // kv_heads)
    key_positions = torch.arange(n_key, device=query.device)
    causal_mask = (key_positions[None, :] <= query_positions[:, None])[None, None, :, :]  # [1, 1, N_q, N]
    return F.scaled_dot_product_attention(
        query, key_rep, val_rep, attn_mask=causal_mask,
        dropout_p=0.0, scale=float(scale), is_causal=False,
    )


def sparse_query_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_positions: torch.Tensor,
    scale: float,
    *,
    engine: str = "triton",
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("expected [batch, heads, sequence, head_dim] tensors")
    batch, q_heads, n_query, head_dim = query.shape
    batch_k, kv_heads, n_key, key_dim = key.shape
    if batch != batch_k or value.shape != key.shape or head_dim != key_dim:
        raise ValueError("incompatible Q/K/V shapes")
    if q_heads % kv_heads:
        raise ValueError("be divisible by KV heads")
    if query_positions.numel() != n_query:
        raise ValueError("not match query length")

    if engine == "sdpa" or not TRITON_AVAILABLE or not query.is_cuda or head_dim not in (64, 128):
        return sparse_query_attention_sdpa(query, key, value, query_positions, scale)

    positions = query_positions.to(device=query.device, dtype=torch.int32).contiguous()
    output = torch.empty_like(query)
    grid = (triton.cdiv(n_query, block_m), batch * q_heads)
    _sparse_query_fwd[grid](
        query, key, value, output, positions,
        query.stride(0), query.stride(1), query.stride(2), query.stride(3),
        key.stride(0), key.stride(1), key.stride(2), key.stride(3),
        value.stride(0), value.stride(1), value.stride(2), value.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        n_query, n_key, q_heads, kv_heads, float(scale),
        HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
    return output
