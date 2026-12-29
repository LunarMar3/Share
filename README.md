# Compute Once, Update Many: Sharing Computation for Efficient Video-LLM Understanding

Official final-paper implementation of **carrier–receiver computation sharing** (`share`) for efficient Video-LLM language-decoder prefill.

---

## Installation

```bash
pip install -e .
```

---

## Quick Start

### 1. Standalone Evaluation

```bash
python -m eval.run_standalone \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset mvbench \
  --data-root /path/to/MVBench \
  --frames 32 \
  --sharing-level 0.5 \
  --output outputs/q3_mvbench_s050

python -m eval.run_standalone \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset videomme \
  --data-root /path/to/VideoMME \
  --frames 256 \
  --sharing-level 0.5 \
  --output outputs/q3_videomme_256f
```

Supported `--model` values: `qwen3_vl_8b`, `qwen2_vl_7b`, `llava_ov_7b`.

### 2. Offline Schedule Calibration

```bash
python -m calibration.prepare_manifest \
  --converted /path/to/videochat2_nextqa_train.json \
  --metadata /path/to/nextqa_metadata.json \
  --output outputs/calibration/manifest.json

python -m calibration.band_probe \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --manifest outputs/calibration/manifest.json \
  --video-root /path/to/nextqa_videos \
  --output outputs/calibration/q3_probes.json

python -m calibration.select_schedule \
  --probe-file outputs/calibration/q3_probes.json \
  --sharing-level 0.5 \
  --output outputs/calibration/q3_schedule_s050.json
```

### 3. Orthogonal Combination with Token Reduction

```bash
python -m pruning.visionzip_share \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset mvbench \
  --data-root /path/to/MVBench \
  --output outputs/visionzip_q3_mvbench

python -m pruning.vidcom2_share \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset mvbench \
  --data-root /path/to/MVBench \
  --base-scale 0.25 \
  --output outputs/vidcom2_25_q3_mvbench
```

### 4. Measured Prefill Latency

```bash
python -m eval.benchmark_speed \
  --model qwen3_vl_8b \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --dataset mvbench \
  --data-root /path/to/MVBench \
  --mode standalone \
  --frames 8,16,32,64 \
  --limit 50 \
  --output outputs/speed_q3_mvbench
```

---

## License

Our original code is released under the [MIT License](LICENSE).
Third-party components retain their respective licenses.

The VisionZip reference implementation is adapted from EarlyTom.
Its `parse_r` function originates from [ToMe](https://github.com/facebookresearch/ToMe)
and is licensed under CC BY-NC 4.0.
