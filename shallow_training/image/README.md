# Looped-DiT

Run commands from the repository root. Training uses CUDA with bfloat16 and NCCL. The trainer loads the released EMA weights, updates the shared recurrent block, and applies DiffusionNFT to the completed images. GenEval runs in a separate detector environment.

## Setup

    git clone https://github.com/OpenSenseNova/Looped-DiT external/Looped-DiT
    git -C external/Looped-DiT checkout 76e6e2e58a31a735c0b18762ad8852d8a60b8b45
    export PYTHONPATH="$PWD/external/Looped-DiT${PYTHONPATH:+:$PYTHONPATH}"
    python -m pip install -e '.[image,test]'
    python -m pytest -q tests

Download the backbone and text encoder. Substitute the B/32 checkpoint path to use that backbone.

    hf download sensenova/Looped-DiT-B16 looped-dit-b16.pt --local-dir assets/b16
    hf download google/flan-t5-large --revision 0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a --local-dir assets/flan-t5-large

## Start GenEval

Install the official detector dependencies in their own environment and download the Mask2Former weights and matching MMDetection configuration. The scorer uses the detector and CLIP color classifier from the pinned Looped-DiT checkout. Partial credit combines object counts, attributes and spatial relations. [GenEval setup](https://github.com/djghosh13/geneval) · [Scorer license](../../licenses/GenEval.txt)

In the detector environment, install this repository with `python -m pip install -e .`. Set the following paths, then start one worker per trainer rank on a single node. Use a fresh queue directory for each concurrent training job.

    export DIT_SOURCE="$PWD/external/Looped-DiT"
    export DETECTOR_CONFIG=/path/to/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py
    export DETECTOR_DIR=/path/to/detector-weights
    for rank in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES="$rank" python -m shallow_training.image.reward_server \
        --source "$DIT_SOURCE" --detector-config "$DETECTOR_CONFIG" --detector-dir "$DETECTOR_DIR" \
        --queue "queues/geneval/queue_$rank" &
    done
    wait

## Train and compare depths

In the training environment, first run Shallow on the included [8,842 training prompts](../../data/geneval/train.jsonl). Both training arms use the same prompt records, seeds and GPU count. The optional `--probe FILE` scores a separate held-out JSONL during training.

    torchrun --standalone --nproc-per-node=4 -m shallow_training.image.train \
      --config configs/image.json --loops 1 --run-dir runs/shallow \
      --backbone assets/b16/looped-dit-b16.pt --text-encoder assets/flan-t5-large \
      --prompts data/geneval/train.jsonl --queue-root queues/geneval

Use the measured rollout, scoring and update time as Full's budget. Startup, probes and checkpoint writes are excluded. Keep the workers running between arms.

    hours=$(python -c 'import json; print(json.load(open("runs/shallow/status.json"))["train_hours"])')
    torchrun --standalone --nproc-per-node=4 -m shallow_training.image.train \
      --config configs/image.json --loops 4 --train-hours "$hours" --run-dir runs/full \
      --backbone assets/b16/looped-dit-b16.pt --text-encoder assets/flan-t5-large \
      --prompts data/geneval/train.jsonl --queue-root queues/geneval

For the equal-update control, omit the time limit and set `--iterations 400` in both arms.

## Evaluate

Use the official held-out `evaluation_metadata.jsonl`. The generator writes the GenEval directory layout, with four images per prompt, CFG 1 and 100 Euler steps. Its per-prompt seeds follow the upstream four-rank evaluation schedule even when generation runs on one GPU.

    python -m shallow_training.image.generate --backbone assets/b16/looped-dit-b16.pt \
      --text-encoder assets/flan-t5-large --checkpoint runs/shallow/checkpoint_00400.pt \
      --prompts /path/to/evaluation_metadata.jsonl --loops 4 --out runs/shallow-eval

Omit `--checkpoint` for Base. Add `--pattern BBTT` to use pretrained weights for the first two passes and the shallow-trained weights for the last two. Use a fresh output directory for each comparison. In the detector environment, score the image bank with the upstream evaluator.

    python "$DIT_SOURCE/looped_dit/eval/geneval/evaluate_images.py" runs/shallow-eval \
      --model-config "$DETECTOR_CONFIG" --model-path "$DETECTOR_DIR" --outfile runs/shallow-scores.jsonl
    python "$DIT_SOURCE/looped_dit/eval/geneval/summary_scores.py" runs/shallow-scores.jsonl runs/shallow-summary.json

The objective is adapted from [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT/tree/cbb14f84b8312b620390dfcbe2fab69c1383b104).
