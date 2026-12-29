from __future__ import annotations

import contextlib
import time
from typing import Any, Sequence

import torch

from .attention_router import QueryLayout, build_attention_assignment
from .defaults import ShareConfig, ShareSchedule
from .kmeans import native_kmeans
from .sketch import make_sketch
from .triton_sparse_attn import sparse_query_attention

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_qwen3(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


def _past_length(past_key_values, layer_idx: int) -> int:
    if past_key_values is None:
        return 0
    getter = getattr(past_key_values, "get_seq_length", None)
    if getter is None:
        return 0
    try:
        return int(getter(layer_idx))
    except TypeError:
        return int(getter())


def _gathered_attn_qwen3(
    module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    layout: QueryLayout,
    assignment: torch.Tensor,
    engine: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_len, _ = hidden_states.shape
    n_query = int(layout.query_idx.numel())
    query_hidden = hidden_states[:, layout.query_idx, :]
    q_shape = (batch, n_query, -1, module.head_dim)
    kv_shape = (batch, seq_len, -1, module.head_dim)

    query = module.q_norm(module.q_proj(query_hidden).view(q_shape)).transpose(1, 2)
    key = module.k_norm(module.k_proj(hidden_states).view(kv_shape)).transpose(1, 2)
    value = module.v_proj(hidden_states).view(kv_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query = _apply_rope_qwen3(query, cos[:, layout.query_idx, :], sin[:, layout.query_idx, :])
    key = _apply_rope_qwen3(key, cos, sin)

    output = sparse_query_attention(
        query, key, value, layout.query_idx, module.scaling, engine=engine
    )
    computed = module.o_proj(output.transpose(1, 2).reshape(batch, n_query, -1).contiguous())

    full = torch.empty_like(hidden_states)
    full[:, layout.text_idx, :] = computed[:, layout.text_query_rows, :]
    carrier_out = computed[:, layout.carrier_query_rows, :]
    return full, carrier_out[:, assignment, :]


def _gathered_attn_qwen2(
    module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    layout: QueryLayout,
    assignment: torch.Tensor,
    engine: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    try:
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb
    except ImportError:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

    batch, seq_len, _ = hidden_states.shape
    n_query = int(layout.query_idx.numel())
    query_hidden = hidden_states[:, layout.query_idx, :]
    query = module.q_proj(query_hidden).view(batch, n_query, -1, module.head_dim).transpose(1, 2)
    key = module.k_proj(hidden_states).view(batch, seq_len, -1, module.head_dim).transpose(1, 2)
    value = module.v_proj(hidden_states).view(batch, seq_len, -1, module.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    mrope_section = module.rope_scaling["mrope_section"]
    query, _ = apply_multimodal_rotary_pos_emb(
        query, query, cos[:, :, layout.query_idx, :], sin[:, :, layout.query_idx, :], mrope_section
    )
    _, key = apply_multimodal_rotary_pos_emb(key, key, cos, sin, mrope_section)

    output = sparse_query_attention(
        query, key, value, layout.query_idx, module.scaling, engine=engine
    )
    computed = module.o_proj(output.transpose(1, 2).reshape(batch, n_query, -1).contiguous())

    full = torch.empty_like(hidden_states)
    full[:, layout.text_idx, :] = computed[:, layout.text_query_rows, :]
    carrier_out = computed[:, layout.carrier_query_rows, :]
    return full, carrier_out[:, assignment, :]


def _gathered_attn_llava(
    module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    layout: QueryLayout,
    assignment: torch.Tensor,
    engine: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    batch, seq_len, _ = hidden_states.shape
    n_query = int(layout.query_idx.numel())
    query_hidden = hidden_states[:, layout.query_idx, :]
    query = module.q_proj(query_hidden).view(batch, n_query, -1, module.head_dim).transpose(1, 2)
    key = module.k_proj(hidden_states).view(batch, seq_len, -1, module.head_dim).transpose(1, 2)
    value = module.v_proj(hidden_states).view(batch, seq_len, -1, module.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    query, _ = apply_rotary_pos_emb(
        query, query, cos[:, layout.query_idx, :], sin[:, layout.query_idx, :]
    )
    _, key = apply_rotary_pos_emb(key, key, cos, sin)

    output = sparse_query_attention(
        query, key, value, layout.query_idx, module.scaling, engine=engine
    )
    computed = module.o_proj(output.transpose(1, 2).reshape(batch, n_query, -1).contiguous())

    full = torch.empty_like(hidden_states)
    full[:, layout.text_idx, :] = computed[:, layout.text_query_rows, :]
    carrier_out = computed[:, layout.carrier_query_rows, :]
    return full, carrier_out[:, assignment, :]


def _visual_phase(
    model_family: str,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    vid_pos: torch.Tensor,
) -> torch.Tensor:
    cos, sin = position_embeddings
    if model_family == "qwen2_vl":
        return torch.cat((cos[0, 0, vid_pos, :], sin[0, 0, vid_pos, :]), dim=-1)
    return torch.cat((cos[0, vid_pos, :], sin[0, vid_pos, :]), dim=-1)


def _make_ffn_forward(
    orig,
    vid_pos: torch.Tensor,
    text_idx: torch.Tensor,
    ratio: float,
    seq_len: int,
    layer_idx: int,
    cache: dict[float, tuple[torch.Tensor, torch.Tensor]],
    audit_store: dict[int, dict[str, Any]],
    config: ShareConfig,
):
    n_visual = int(vid_pos.numel())
    k = max(1, min(n_visual, int(round(n_visual * ratio))))

    def patched(x: torch.Tensor) -> torch.Tensor:
        if int(x.shape[0]) != 1 or int(x.shape[1]) != seq_len:
            return orig(x)

        route_start = time.perf_counter()
        cache_hit = ratio in cache
        if not cache_hit:
            xvis = x[0, vid_pos, :]  # [V, D]
            features = make_sketch(xvis, "ffn", ratio, width=config.sketch_width)  # [V, d_s]
            carriers, assignment, _ = native_kmeans(
                features, k, iterations=config.kmeans_iterations
            )
            cache[ratio] = (carriers, assignment)
        else:
            carriers, assignment = cache[ratio]
        route_ms = (time.perf_counter() - route_start) * 1000.0

        full_idx = torch.cat([text_idx, vid_pos[carriers]])  # [N - V + K_F]
        computed = orig(x[:, full_idx, :])  # [1, N - V + K_F, D]
        n_text = int(text_idx.numel())
        text_out = computed[:, :n_text, :]  # [1, N - V, D]
        carrier_out = computed[:, n_text:, :]  # [1, K_F, D]

        out = torch.empty_like(x)
        out[:, text_idx, :] = text_out
        out[:, vid_pos, :] = carrier_out[:, assignment, :].to(x.dtype)

        audit_store[layer_idx] = {
            "ratio": float(ratio),
            "carriers": int(carriers.numel()),
            "effective_ratio": float(carriers.numel() / n_visual),
            "cache_hit": bool(cache_hit),
            "router_ms": float(route_ms),
        }
        return out

    return patched


def install_ffn_share(
    layers,
    ffn_ratios: Sequence[float],
    vid_pos: torch.Tensor,
    seq_len: int,
    config: ShareConfig = ShareConfig(),
    cache: dict[float, tuple] | None = None,
) -> tuple[list[tuple[Any, Any]], dict[int, dict[str, Any]], dict[float, tuple]]:
    """Install assignment-reusing FFN update sharing onto decoder layers."""
    if len(ffn_ratios) != len(layers):
        raise ValueError(f"ffn_ratios length {len(ffn_ratios)} != {len(layers)} layers")
    text_mask = torch.ones(seq_len, dtype=torch.bool, device=vid_pos.device)
    text_mask[vid_pos] = False
    text_idx = text_mask.nonzero(as_tuple=True)[0]

    shared_cache: dict[float, tuple] = {} if cache is None else cache
    audit_store: dict[int, dict[str, Any]] = {}
    saved: list[tuple[Any, Any]] = []
    for layer_idx, ratio in enumerate(ffn_ratios):
        r = float(ratio)
        if r >= 1.0 - 1e-9 or int(vid_pos.numel()) <= 1:
            continue
        mlp = layers[layer_idx].mlp
        orig = mlp.forward
        saved.append((mlp, orig))
        mlp.forward = _make_ffn_forward(
            orig, vid_pos, text_idx, r, seq_len, layer_idx, shared_cache, audit_store, config
        )
    return saved, audit_store, shared_cache


def _make_attn_forward(
    module,
    old_forward,
    model_family: str,
    vid_pos: torch.Tensor,
    seq_len: int,
    layer_idx: int,
    ratio: float,
    cache: dict[float, tuple[QueryLayout, torch.Tensor]],
    audit_store: dict[int, dict[str, Any]],
    config: ShareConfig,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
):
    gathered_fn = {
        "qwen3_vl": _gathered_attn_qwen3,
        "qwen2_vl": _gathered_attn_qwen2,
        "llava_ov": _gathered_attn_llava,
    }[model_family]

    def patched(
        hidden_states: torch.Tensor,
        *args,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        pe = position_embeddings
        if pe is None and len(args) >= 1 and isinstance(args[0], tuple):
            pe = args[0]

        is_prefill = (
            int(hidden_states.shape[0]) == 1
            and int(hidden_states.shape[1]) == seq_len
            and pe is not None
            and _past_length(past_key_values, layer_idx) == 0
        )
        if not is_prefill:
            return old_forward(
                hidden_states,
                *args,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        route_start = time.perf_counter()
        cache_hit = ratio in cache
        if not cache_hit:
            hidden_visual = hidden_states[0, vid_pos, :]  # [V, D]
            phase_visual = _visual_phase(model_family, pe, vid_pos)  # [V, 2*D_h]
            layout, assignment = build_attention_assignment(
                hidden_visual,
                phase_visual,
                vid_pos,
                seq_len,
                ratio,
                geometry=geometry,
                frame_ids=frame_ids,
                sketch_width=config.sketch_width,
                position_weight=config.position_weight,
                route_window=config.attention_window,
            )
            cache[ratio] = (layout, assignment)
        else:
            layout, assignment = cache[ratio]
        route_ms = (time.perf_counter() - route_start) * 1000.0

        full, visual_out = gathered_fn(
            module, hidden_states, pe, layout, assignment, config.engine
        )
        full[:, vid_pos, :] = visual_out

        audit_store[layer_idx] = {
            "ratio": float(ratio),
            "carriers": int(layout.carriers_rel.numel()),
            "effective_ratio": float(layout.carriers_rel.numel() / vid_pos.numel()),
            "cache_hit": bool(cache_hit),
            "router_ms": float(route_ms),
            "engine": config.engine,
        }
        return full, None

    return patched


def install_attention_share(
    layers,
    model_family: str,
    attn_ratios: Sequence[float],
    vid_pos: torch.Tensor,
    seq_len: int,
    *,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
    config: ShareConfig = ShareConfig(),
    cache: dict[float, tuple] | None = None,
) -> tuple[list[tuple[Any, Any]], dict[int, dict[str, Any]], dict[float, tuple]]:
    if model_family not in ("qwen3_vl", "qwen2_vl", "llava_ov"):
        raise ValueError(f"Unsupported model_family={model_family!r}")
    if len(attn_ratios) != len(layers):
        raise ValueError(f"attn_ratios length {len(attn_ratios)} != {len(layers)} layers")

    shared_cache: dict[float, tuple] = {} if cache is None else cache
    audit_store: dict[int, dict[str, Any]] = {}
    saved: list[tuple[Any, Any]] = []
    try:
        for layer_idx, ratio in enumerate(attn_ratios):
            r = float(ratio)
            if r >= 1.0 - 1e-9 or int(vid_pos.numel()) <= 1:
                continue
            module = layers[layer_idx].self_attn
            orig = module.forward
            saved.append((module, orig))
            module.forward = _make_attn_forward(
                module,
                orig,
                model_family,
                vid_pos,
                seq_len,
                layer_idx,
                r,
                shared_cache,
                audit_store,
                config,
                geometry=geometry,
                frame_ids=frame_ids,
            )
    except Exception:
        restore_share(saved)
        raise
    return saved, audit_store, shared_cache


def restore_share(saved: Sequence[tuple[Any, Any]]) -> None:
    for module, orig in saved:
        module.forward = orig


def install_share(
    layers,
    model_family: str,
    schedule: ShareSchedule,
    vid_pos: torch.Tensor,
    seq_len: int,
    *,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
    config: ShareConfig = ShareConfig(),
    variant: str = "both",
) -> tuple[list[tuple[Any, Any]], dict[str, dict[int, dict[str, Any]]]]:
    if variant not in ("both", "attention", "ffn", "dense"):
        raise ValueError(f"Unknown variant={variant!r}")
    saved: list[tuple[Any, Any]] = []
    audits: dict[str, dict[int, dict[str, Any]]] = {"attention": {}, "ffn": {}}
    if variant == "dense":
        return saved, audits
    try:
        if variant in ("both", "attention"):
            sa, aa, _ = install_attention_share(
                layers,
                model_family,
                schedule.attention_ratios,
                vid_pos,
                seq_len,
                geometry=geometry,
                frame_ids=frame_ids,
                config=config,
            )
            saved.extend(sa)
            audits["attention"] = aa
        if variant in ("both", "ffn"):
            sf, af, _ = install_ffn_share(
                layers,
                schedule.ffn_ratios,
                vid_pos,
                seq_len,
                config=config,
            )
            saved.extend(sf)
            audits["ffn"] = af
    except Exception:
        restore_share(saved)
        raise
    return saved, audits


@contextlib.contextmanager
def share_context(
    layers,
    model_family: str,
    schedule: ShareSchedule,
    vid_pos: torch.Tensor,
    seq_len: int,
    *,
    geometry: dict[str, Any] | None = None,
    frame_ids: torch.Tensor | None = None,
    config: ShareConfig = ShareConfig(),
    variant: str = "both",
):
    saved, audits = install_share(
        layers,
        model_family,
        schedule,
        vid_pos,
        seq_len,
        geometry=geometry,
        frame_ids=frame_ids,
        config=config,
        variant=variant,
    )
    try:
        yield audits
    finally:
        restore_share(saved)
