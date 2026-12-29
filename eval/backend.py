
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from share import (
    MODEL_FAMILIES,
    ShareConfig,
    ShareSchedule,
    extract_decoder_dims,
    share_context,
)

from .datasets import LETTERS, build_mc_prompt


class VideoLLMBackend:

    def __init__(
        self,
        model_name: str,
        model_path: str,
        *,
        device: str = "cuda:0",
        max_frames: int = 32,
        attn_implementation: str = "sdpa",
    ) -> None:
        if model_name not in MODEL_FAMILIES:
            raise ValueError(
                f"Unknown model_name={model_name!r}; expected one of {sorted(MODEL_FAMILIES)}"
            )
        self.model_name = model_name
        self.model_family = MODEL_FAMILIES[model_name]
        self.device = torch.device(device)

        if self.model_family == "llava_ov":
            self.processor = AutoProcessor.from_pretrained(
                model_path, video_token="<image>", use_fast=False
            )
        else:
            self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        ).to(self.device)
        self.model.eval()
        self.model.config.use_cache = False

        if self.model_family == "qwen3_vl" and max_frames > 32:
            vp = getattr(self.processor, "video_processor", None)
            if vp is not None and isinstance(getattr(vp, "size", None), dict) and "longest_edge" in vp.size:
                scale = max(1, int(math.ceil(max_frames / 32.0)))
                size = dict(vp.size)
                size["longest_edge"] = int(size["longest_edge"]) * scale
                vp.size = size

        self.layers = self.model.model.language_model.layers
        self._opt_id_cache: dict[int, list[int]] = {}

    def dimensions(self) -> tuple[int, int, int, int]:
        return extract_decoder_dims(self.model)

    def option_token_ids(self, num_options: int) -> list[int]:
        if num_options not in self._opt_id_cache:
            tok = self.processor.tokenizer
            ids = []
            for ch in LETTERS[:num_options]:
                encoded = tok.encode(ch, add_special_tokens=False)
                if not encoded:
                    raise RuntimeError(f"Tokenizer returned empty ids for option {ch!r}")
                ids.append(int(encoded[-1]))
            self._opt_id_cache[num_options] = ids
        return self._opt_id_cache[num_options]

    def _build_processor_inputs(self, frames: np.ndarray, prompt_text: str) -> dict[str, Any]:
        if self.model_family == "llava_ov":
            conversation = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
                }
            ]
            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            cpu = self.processor(text=prompt, videos=frames, return_tensors="pt", padding=True)
        else:
            content = [{"type": "video", "video": frames}, {"type": "text", "text": prompt_text}]
            prompt = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            kwargs: dict[str, Any] = {}
            if self.model_family == "qwen3_vl":
                kwargs["video_metadata"] = [{"total_num_frames": int(frames.shape[0]), "fps": 2.0}]
            cpu = self.processor(
                text=[prompt], videos=[frames], return_tensors="pt", padding=True, **kwargs
            )
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in cpu.items()}

    @torch.inference_mode()
    def prepare_from_prompt(self, frames: np.ndarray, prompt_text: str) -> dict[str, Any]:
        gpu = self._build_processor_inputs(frames, prompt_text)
        outer = self.model.model
        input_ids = gpu["input_ids"]
        hidden = outer.get_input_embeddings()(input_ids)

        if self.model_family == "qwen3_vl":
            video_embeds, deepstack = outer.get_video_features(
                gpu["pixel_values_videos"], gpu["video_grid_thw"]
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(hidden.device, hidden.dtype)
            _, mask3 = outer.get_placeholder_mask(
                input_ids, inputs_embeds=hidden, video_features=video_embeds
            )
            hidden = hidden.masked_scatter(mask3, video_embeds)
            visual_mask = mask3[..., 0]
            position_ids, _ = outer.get_rope_index(
                input_ids, None, gpu["video_grid_thw"], attention_mask=gpu.get("attention_mask")
            )
            if position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
            if position_ids.shape[0] == 4:
                position_ids = position_ids[1:]
            deepstack = [x.to(hidden.device, hidden.dtype) for x in deepstack]
            grid = gpu["video_grid_thw"][0]
            t, h, w = int(grid[0]), max(1, int(grid[1]) // 2), max(1, int(grid[2]) // 2)
            vid_pos = visual_mask[0].nonzero(as_tuple=True)[0]

        elif self.model_family == "qwen2_vl":
            video_embeds = outer.get_video_features(
                gpu["pixel_values_videos"], gpu["video_grid_thw"]
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(hidden.device, hidden.dtype)
            _, mask3 = outer.get_placeholder_mask(
                input_ids, inputs_embeds=hidden, video_features=video_embeds
            )
            hidden = hidden.masked_scatter(mask3, video_embeds)
            visual_mask = mask3[..., 0]
            position_ids, _ = outer.get_rope_index(
                input_ids, None, gpu["video_grid_thw"], attention_mask=gpu.get("attention_mask")
            )
            deepstack = None
            grid = gpu["video_grid_thw"][0]
            t, h, w = int(grid[0]), max(1, int(grid[1]) // 2), max(1, int(grid[2]) // 2)
            vid_pos = visual_mask[0].nonzero(as_tuple=True)[0]

        else:  # llava_ov
            video = outer.get_video_features(
                gpu["pixel_values_videos"],
                vision_feature_layer=self.model.config.vision_feature_layer,
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
            )
            t = int(gpu["pixel_values_videos"].shape[1])
            total_grid = int(video.shape[1])
            per_frame = total_grid // t
            side = int(round(math.sqrt(per_frame)))
            h, w = side, per_frame // side
            newline = outer.image_newline[None, None, :].repeat(video.shape[0], 1, 1).to(video.device)
            video_flat = torch.cat((video, newline), dim=1).flatten(0, 1).to(hidden.device, hidden.dtype)
            _, mask3 = outer.get_placeholder_mask(
                input_ids, inputs_embeds=hidden, video_features=video_flat
            )
            hidden = hidden.masked_scatter(mask3, video_flat)
            all_vis = mask3[0, :, 0].nonzero(as_tuple=True)[0]
            vid_pos = all_vis[:total_grid]
            visual_mask = torch.zeros((1, int(hidden.shape[1])), dtype=torch.bool, device=hidden.device)
            visual_mask[0, vid_pos] = True
            position_ids = torch.arange(int(hidden.shape[1]), device=hidden.device)[None, :]
            deepstack = None

        if int(vid_pos.numel()) != t * h * w:
            raise RuntimeError(
                f"{self.model_name} visual token count {vid_pos.numel()} != {t}x{h}x{w}"
            )
        return {
            "hidden": hidden,
            "position_ids": position_ids,
            "visual_mask": visual_mask,
            "deepstack": deepstack,
            "vid_pos": vid_pos,
            "t": t,
            "h": h,
            "w": w,
            "gpu_inputs": gpu,
        }

    @torch.inference_mode()
    def prepare(self, frames: np.ndarray, item: dict[str, Any]) -> dict[str, Any]:
        return self.prepare_from_prompt(frames, build_mc_prompt(item))

    @torch.inference_mode()
    def decode_sequence(self, prepared: dict[str, Any]) -> torch.Tensor:
        """Run full language decoder prefill and return normalized hidden states [1, N, D]."""
        hidden = prepared["hidden"]
        pos = prepared["position_ids"]
        lm = self.model.model.language_model
        seq_len = int(hidden.shape[1])
        cache_position = torch.arange(seq_len, device=hidden.device)

        if self.model_family == "qwen3_vl":
            from transformers.models.qwen3_vl.modeling_qwen3_vl import create_causal_mask

            text_pos = pos[0]
            mask = create_causal_mask(
                config=lm.config,
                input_embeds=hidden,
                attention_mask=None,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=text_pos,
            )
            pe = lm.rotary_emb(hidden, pos)
            deepstack = prepared["deepstack"]
            visual_mask = prepared["visual_mask"]
            for idx, layer in enumerate(self.layers):
                hidden = layer(
                    hidden,
                    attention_mask=mask,
                    position_ids=text_pos,
                    past_key_values=None,
                    cache_position=cache_position,
                    position_embeddings=pe,
                )
                if deepstack is not None and idx < len(deepstack):
                    hidden = lm._deepstack_process(hidden, visual_mask, deepstack[idx])
            return lm.norm(hidden)

        return lm(
            inputs_embeds=hidden,
            position_ids=pos,
            attention_mask=None,
            past_key_values=None,
            use_cache=False,
            return_dict=True,
            cache_position=cache_position,
        ).last_hidden_state

    @torch.inference_mode()
    def decode_last(self, prepared: dict[str, Any]) -> torch.Tensor:
        return self.decode_sequence(prepared)[:, -1, :]

    @torch.inference_mode()
    def lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(hidden)

    @torch.inference_mode()
    def execute_prefill(
        self,
        prepared: dict[str, Any],
        schedule: ShareSchedule | None = None,
        *,
        config: ShareConfig = ShareConfig(),
        variant: str = "both",
        frame_ids: torch.Tensor | None = None,
        full_lm_head: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        def _run_head() -> torch.Tensor:
            if full_lm_head:
                # Paper timing protocol: full-sequence output head over all N input positions.
                full_h = self.decode_sequence(prepared)
                return self.lm_head(full_h)[0, -1, :]
            # Accuracy path: bit-equivalent last-position logits without [1, N, V] allocation.
            last_h = self.decode_last(prepared)
            return self.lm_head(last_h)[0]

        if variant == "dense" or schedule is None:
            return _run_head(), {"attention": {}, "ffn": {}}

        vid_pos = prepared["vid_pos"]
        seq_len = int(prepared["hidden"].shape[1])
        geometry = None if frame_ids is not None else {
            "T": prepared["t"], "H": prepared["h"], "W": prepared["w"]
        }
        with share_context(
            self.layers,
            self.model_family,
            schedule,
            vid_pos,
            seq_len,
            geometry=geometry,
            frame_ids=frame_ids,
            config=config,
            variant=variant,
        ) as audits:
            return _run_head(), audits

    def score_mc(
        self,
        logits: torch.Tensor,
        item: dict[str, Any],
    ) -> dict[str, Any]:
        opt_ids = self.option_token_ids(len(item["options"]))
        vals = logits[opt_ids].float().cpu().tolist()
        pred_idx = max(range(len(vals)), key=lambda i: vals[i])
        pred_letter = LETTERS[pred_idx]
        return {
            "prediction_letter": pred_letter,
            "answer_letter": item["answer_letter"],
            "correct": pred_letter == item["answer_letter"],
            "option_logits": vals,
        }

    @staticmethod
    def subset_prepared(
        prepared: dict[str, Any],
        keep_rel: torch.Tensor,
        frame_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        hidden = prepared["hidden"]
        visual_mask = prepared["visual_mask"]
        vid_pos = prepared["vid_pos"]
        keep_rel = keep_rel.to(device=vid_pos.device, dtype=torch.long)
        kept_abs = vid_pos[keep_rel]
        dense_pos = (~visual_mask[0]).nonzero(as_tuple=True)[0]
        keep_abs = torch.cat((dense_pos, kept_abs)).sort().values

        pos = prepared["position_ids"]
        new_pos = pos[:, :, keep_abs] if pos.ndim == 3 else pos[:, keep_abs]
        new_mask = visual_mask[:, keep_abs]
        new_vid_pos = new_mask[0].nonzero(as_tuple=True)[0]
        ds = prepared["deepstack"]
        new_ds = [feat[keep_rel, :] for feat in ds] if ds is not None else None

        out = dict(
            prepared,
            hidden=hidden[:, keep_abs, :],
            position_ids=new_pos,
            visual_mask=new_mask,
            deepstack=new_ds,
            vid_pos=new_vid_pos,
        )
        if frame_ids is not None:
            out["frame_ids"] = frame_ids.to(device=vid_pos.device, dtype=torch.long)
        return out
