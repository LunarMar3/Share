#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LETTER_BY_INDEX = "ABCDE"
SUPER_BY_PREFIX = {"C": "causal", "T": "temporal", "D": "descriptive"}
DEFAULT_SEED = "My_favorite_movie_is_Nezha_2"

DEFAULT_QUOTAS: dict[str, dict[str, int]] = {
    "candidate": {
        "CH": 4, "CW": 4,
        "TC": 3, "TN": 3, "TP": 2,
        "DC": 3, "DL": 3, "DO": 2,
    },
    "confirmation": {
        "CH": 4, "CW": 4,
        "TC": 2, "TN": 3, "TP": 3,
        "DC": 2, "DL": 3, "DO": 3,
    },
}


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def parse_converted(row: dict) -> tuple[str, list[str], str]:
    qa = row["QA"]
    if not isinstance(qa, list) or len(qa) != 1:
        raise ValueError("Bad")
    prompt = qa[0]["q"]
    match = re.fullmatch(
        r"Question:\s*(.*?)\s*Options:\s*"
        r"\(A\)\s*(.*?)\s*\(B\)\s*(.*?)\s*\(C\)\s*(.*?)\s*"
        r"\(D\)\s*(.*?)\s*\(E\)\s*(.*?)\s*",
        prompt,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError(f"{prompt!r}")
    answer = re.search(r"\(([A-E])\)", qa[0]["a"])
    if not answer:
        raise ValueError(f"{qa[0]['a']!r}")
    return match.group(1), list(match.groups()[1:]), answer.group(1)


def stable_hash(seed: str, *parts: object) -> str:
    value = ":".join((seed, *(str(part) for part in parts)))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_and_join(converted: list[dict], metadata: list[dict]) -> list[dict]:
    if len(converted) != len(metadata):
        raise ValueError(f"mismatch: {len(converted)} != {len(metadata)}")
    joined: list[dict] = []
    for index, (source, meta) in enumerate(zip(converted, metadata)):
        question, options, letter = parse_converted(source)
        video_path = source["video"].removesuffix(".mp4")
        if video_path != meta["video_path"]:
            raise ValueError(f"row {index}: video_path mismatch")
        if _normalized(question) != _normalized(meta["question"]):
            raise ValueError(f"row {index}: question mismatch")
        if [_normalized(x) for x in options] != [_normalized(x) for x in meta["options"]]:
            raise ValueError(f"row {index}: options mismatch")
        expected_letter = LETTER_BY_INDEX[int(meta["answer"])]
        if letter != expected_letter:
            raise ValueError(f"row {index}: answer mismatch")
        subtype = str(meta["type"])
        if subtype[:1] not in SUPER_BY_PREFIX:
            raise ValueError(f"row {index}: unknown subtype {subtype!r}")
        qa = source["QA"][0]
        joined.append({
            "source_index": index,
            "video_id": str(meta["video"]),
            "video_relpath": source["video"],
            "qid": str(meta["qid"]),
            "subtype": subtype,
            "supertype": SUPER_BY_PREFIX[subtype[0]],
            "instruction": qa["i"],
            "question": qa["q"],
            "answer": qa["a"],
            "correct_letter": letter,
            "correct_option": meta["options"][int(meta["answer"])],
            "options": meta["options"],
            "frame_count": int(meta["frame_count"]),
            "width": int(meta["width"]),
            "height": int(meta["height"]),
        })
    return joined


def select_stratified(
    rows: list[dict],
    seed: str = DEFAULT_SEED,
    quotas: dict[str, dict[str, int]] = DEFAULT_QUOTAS,
) -> list[dict]:
    by_subtype: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_subtype[row["subtype"]].append(row)

    used_videos: set[str] = set()
    selected: list[dict] = []
    for split, split_quotas in quotas.items():
        answer_counts: Counter[str] = Counter()
        for subtype, count in split_quotas.items():
            candidates = [
                row for row in by_subtype[subtype]
                if row["video_id"] not in used_videos
            ]
            candidates.sort(key=lambda r: stable_hash(seed, split, subtype, r["qid"]))
            picked = 0
            while picked < count:
                best_idx = min(
                    range(len(candidates)),
                    key=lambda idx: (
                        answer_counts[candidates[idx]["correct_letter"]],
                        idx,
                    ),
                )
                row = candidates.pop(best_idx)
                if row["video_id"] in used_videos:
                    continue
                used_videos.add(row["video_id"])
                answer_counts[row["correct_letter"]] += 1
                selected.append({"split": split, **row})
                picked += 1
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="1")
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=str, default=DEFAULT_SEED)
    args = parser.parse_args()

    converted = json.loads(args.converted.read_text(encoding="utf-8"))
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    joined = verify_and_join(converted, metadata)
    records = select_stratified(joined, seed=args.seed)

    payload = {
        "protocol": {
            "seed": args.seed,
            "calibration_n": sum(DEFAULT_QUOTAS["candidate"].values()),
            "quotas": DEFAULT_QUOTAS,
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} calibration records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
