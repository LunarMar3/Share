from __future__ import annotations

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LETTERS: str = "ABCDEFGHIJ"
DEFAULT_FRAMES: int = 32
DEFAULT_LONGER_EDGE: int = 448

# Standard MVBench 20-task file mapping (annotation filename -> (video subdir, data_type, bound))
MVBENCH_TASKS: dict[str, tuple[str, str, bool]] = {
    "action_sequence": ("action_sequence.json", "star/Charades_v1_480", True),
    "action_prediction": ("action_prediction.json", "star/Charades_v1_480", True),
    "action_antonym": ("action_antonym.json", "ssv2_video", False),
    "fine_grained_action": ("fine_grained_action.json", "Moments_in_Time_Raw/videos", False),
    "unexpected_action": ("unexpected_action.json", "FunQA_test/test", False),
    "object_existence": ("object_existence.json", "clevrer/video_validation", False),
    "object_interaction": ("object_interaction.json", "star/Charades_v1_480", True),
    "object_shuffle": ("object_shuffle.json", "perception/videos", False),
    "moving_direction": ("moving_direction.json", "clevrer/video_validation", False),
    "action_localization": ("action_localization.json", "sta/sta_video", True),
    "scene_transition": ("scene_transition.json", "scene_qa/video", False),
    "action_count": ("action_count.json", "perception/videos", False),
    "moving_count": ("moving_count.json", "clevrer/video_validation", False),
    "moving_attribute": ("moving_attribute.json", "clevrer/video_validation", False),
    "state_change": ("state_change.json", "perception/videos", False),
    "fine_grained_pose": ("fine_grained_pose.json", "nturgbd", False),
    "character_order": ("character_order.json", "perception/videos", False),
    "egocentric_navigation": ("egocentric_navigation.json", "vlnqa", False),
    "episodic_reasoning": ("episodic_reasoning.json", "tvqa/frames_fps3_hq", True),
    "counterfactual_inference": ("counterfactual_inference.json", "clevrer/video_validation", False),
}


def _resize_frame(frame: np.ndarray, longer: int) -> np.ndarray:
    if longer <= 0:
        return frame
    h, w = frame.shape[:2]
    scale = float(longer) / float(max(h, w))
    if scale >= 1.0:
        return frame
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.asarray(Image.fromarray(frame).resize((new_w, new_h), Image.BICUBIC))


def _sample_indices(first: int, last: int, count: int) -> np.ndarray:
    if last < first or count <= 0:
        return np.empty(0, dtype=np.int64)
    return np.linspace(first, last, min(count, last - first + 1), dtype=np.int64)


def extract_frames(
    item: dict[str, Any],
    n_frames: int = DEFAULT_FRAMES,
    longer: int = DEFAULT_LONGER_EDGE,
) -> np.ndarray:
    media = Path(item["video_path"])
    start = item.get("start")
    end = item.get("end")

    if media.is_dir():
        files = sorted(
            p for p in media.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not files:
            raise RuntimeError(f"No image frames found in {media}")
        fps = float(item.get("fps", 3.0))
        first = max(0, int(round(float(start) * fps))) if start is not None else 0
        last = min(len(files) - 1, int(round(float(end) * fps))) if end is not None else len(files) - 1
        indices = _sample_indices(first, max(first, last), n_frames)
        frames = [
            _resize_frame(np.asarray(Image.open(files[int(i)]).convert("RGB")), longer)
            for i in indices
        ]
        return np.stack(frames, axis=0)

    try:
        import decord

        vr = decord.VideoReader(str(media), num_threads=1)
        total = len(vr)
        fps = float(vr.get_avg_fps()) if total > 0 else 30.0
        first = max(0, int(round(float(start) * fps))) if start is not None else 0
        last = min(total - 1, int(round(float(end) * fps))) if end is not None else total - 1
        indices = _sample_indices(first, max(first, last), n_frames)
        batch = vr.get_batch(indices.tolist()).asnumpy()
        return np.stack([_resize_frame(f, longer) for f in batch], axis=0)
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(media))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {media}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        first = max(0, int(round(float(start) * fps))) if start is not None else 0
        last = min(max(0, total - 1), int(round(float(end) * fps))) if end is not None else max(0, total - 1)
        indices = _sample_indices(first, max(first, last), n_frames)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(_resize_frame(rgb, longer))
        cap.release()
        if not frames:
            raise RuntimeError(f"Decoded zero frames from {media}")
        return np.stack(frames, axis=0)


def build_mc_prompt(item: dict[str, Any]) -> str:
    options = "\n".join(
        f"{LETTERS[i]}. {opt}" for i, opt in enumerate(item["options"])
    )
    valid_letters = ", ".join(LETTERS[: len(item["options"])])
    return (
        "Watch the video and answer the following multiple-choice question.\n"
        f"Question: {item['question']}\nOptions:\n{options}\n"
        f"Answer with the letter ({valid_letters}) only."
    )


def _strip_option_prefix(opt: str) -> str:
    text = str(opt).strip()
    if len(text) >= 3 and text[0] in LETTERS and text[1] in ".):" and text[2] == " ":
        return text[3:].strip()
    return text


def _resolve_mvbench_media(video_dir: Path, vsub: str, rel: str) -> Path:
    primary = video_dir / vsub / rel
    if primary.exists():
        return primary
    overlay = video_dir / "data0613" / vsub / rel
    if overlay.exists():
        return overlay
    if vsub == "nturgbd":
        mp4_name = Path(rel).with_suffix(".mp4").name
        for cand in (
            video_dir / "nturgbd_convert" / mp4_name,
            video_dir / "nturgbd_convert" / "nturgbd_convert" / mp4_name,
            video_dir / "nturgbd" / mp4_name,
        ):
            if cand.exists():
                return cand
    return primary


def load_mvbench(data_root: Path) -> list[dict[str, Any]]:
    json_dir = data_root / "json"
    video_dir = data_root / "video"
    items: list[dict[str, Any]] = []
    for task, (fname, vsub, has_bound) in MVBENCH_TASKS.items():
        path = json_dir / fname
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        for idx, row in enumerate(rows):
            candidates = list(row["candidates"])
            answer_str = row["answer"]
            ans_idx = candidates.index(answer_str)
            media_path = _resolve_mvbench_media(video_dir, vsub, row["video"])
            item: dict[str, Any] = {
                "qid": f"{task}__{idx:03d}",
                "dataset": "mvbench",
                "task": task,
                "video_path": str(media_path),
                "question": row["question"],
                "options": candidates,
                "answer_idx": ans_idx,
                "answer_letter": LETTERS[ans_idx],
            }
            if has_bound and "start" in row and "end" in row:
                item["start"] = float(row["start"])
                item["end"] = float(row["end"])
            items.append(item)
    return items


def load_videomme(annotation_file: Path, video_dir: Path) -> list[dict[str, Any]]:
    
    if annotation_file.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(annotation_file)
        rows = table.to_pylist()
    else:
        rows = json.loads(annotation_file.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for row in rows:
        vid = row.get("videoID") or row.get("video_id")
        vpath = video_dir / f"{vid}.mp4"
        raw_opts = row["options"]
        options = [_strip_option_prefix(o) for o in raw_opts]
        ans_letter = str(row["answer"]).strip().upper()[0]
        ans_idx = LETTERS.index(ans_letter)
        items.append({
            "qid": str(row.get("question_id") or row.get("qid")),
            "dataset": "videomme",
            "duration_group": row.get("duration", row.get("duration_group", "unknown")),
            "video_path": str(vpath),
            "question": row["question"],
            "options": options,
            "answer_idx": ans_idx,
            "answer_letter": ans_letter,
        })
    return items


def load_longvideobench(annotation_file: Path, video_dir: Path) -> list[dict[str, Any]]:
    rows = json.loads(annotation_file.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        options = list(row["candidates"])
        ans_idx = int(row["correct_choice"])
        video_rel = row.get("video_path") or f"{row['video_id']}.mp4"
        items.append({
            "qid": str(row.get("id", f"lvb_{idx:04d}")),
            "dataset": "longvideobench",
            "duration_group": str(row.get("duration_group", "unknown")),
            "video_path": str(video_dir / video_rel),
            "question": row["question"],
            "options": options,
            "answer_idx": ans_idx,
            "answer_letter": LETTERS[ans_idx],
        })
    return items


def load_dataset_items(
    dataset: str,
    data_root: Path,
    annotation_file: Path | None = None,
    video_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if dataset == "mvbench":
        return load_mvbench(data_root)
    if dataset == "videomme":
        if annotation_file is not None:
            ann = annotation_file
        elif (data_root / "videomme_questions.json").is_file():
            ann = data_root / "videomme_questions.json"
        else:
            ann = data_root / "videomme" / "test-00000-of-00001.parquet"
        vdir = video_dir or (data_root / "data")
        return load_videomme(ann, vdir)
    if dataset == "longvideobench":
        ann = annotation_file or (data_root / "lvb_val.json")
        vdir = video_dir or (data_root / "videos")
        return load_longvideobench(ann, vdir)
    raise ValueError(f"Unsupported dataset={dataset!r}")


class FramePrefetch:

    def __init__(self, n_frames: int, longer: int = DEFAULT_LONGER_EDGE, capacity: int = 2):
        self.n_frames = int(n_frames)
        self.longer = int(longer)
        self.capacity = int(capacity)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-prefetch")
        self.cache: OrderedDict[tuple, Any] = OrderedDict()

    @staticmethod
    def _key(item: dict[str, Any]) -> tuple:
        return (item["video_path"], item.get("start"), item.get("end"))

    def ensure(self, item: dict[str, Any]):
        key = self._key(item)
        if key not in self.cache:
            self.cache[key] = self.pool.submit(
                extract_frames, item, self.n_frames, self.longer
            )
        self.cache.move_to_end(key)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return self.cache[key]

    def prime(self, items: list[dict[str, Any]], index: int) -> None:
        current = items[index]
        self.ensure(current)
        cur_key = self._key(current)
        for nxt in items[index + 1 :]:
            if self._key(nxt) != cur_key:
                self.ensure(nxt)
                break

    def get(self, item: dict[str, Any]) -> np.ndarray:
        return self.ensure(item).result()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
