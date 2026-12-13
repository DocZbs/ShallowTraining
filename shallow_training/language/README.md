# Language and vision–language experiments

Run commands from the repository root inside the model's CUDA environment. Install this package there with `python -m pip install -e '.[data]'`. Place each downloaded model in the directory named by its config, or edit the config's `model` path to point to the checkpoint.

| Model | Model weights and runtime | Training configuration |
| --- | --- | --- |
| Ouro | [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking), TRL and colocated vLLM | [Two passes](../../configs/ouro.json), four at deployment |
| Dory | [Dory-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16), Transformers and vLLM with Dory support | [One pass](../../configs/dory.json), two at deployment |
| Huginn | [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125), model's Transformers implementation | [Sixteen passes](../../configs/huginn.json), 32 at deployment |
| SenseNova | [SenseNova-Loop-9B-Preview](https://huggingface.co/SenseNova/SenseNova-Loop-9B-Preview), model's multimodal processor | [Joint chart and geometry training](../../configs/sensenova.json) |
| LoopVL | [LoopVL](https://github.com/Tier-Flow/LoopVL), checkpoint revision `92aa28bc` and runtime revision `6c14bed` | [H800 Shallow](../../configs/loopvl-h800-shallow.json) and [H800 Full](../../configs/loopvl-h800-full.json) |

## Prepare tasks

    python scripts/fetch_language_data.py
    python scripts/fetch_vision_tasks.py
    python scripts/fetch_ai2d.py

The text datasets go under `data/llm`. The vision preparation scripts create images and disjoint split files under `data/vlm`. Install `math-verify` for mathematical equivalence. IFEval uses the official instruction checkers in `lm-eval` and their language resources.

For MBPP and HumanEval the code verifier sends each generated program and its tests to an isolated grader. To use the included Docker client, run the following on each grading host.

    docker pull python:3.11-slim
    export SHALLOW_CODE_GRADER="$PWD/scripts/grade_python"

You can also point the variable at your own grading service client. The protocol is a JSON object with `program` and `timeout` on stdin and a JSON boolean field `passed` on stdout.

## Ouro and Dory

Install Accelerate, TRL, vLLM, datasets and the model's Transformers runtime in a compatible environment. The Ouro runtime recorded for this code uses torch 2.9.0, transformers 4.57.6, vLLM 0.12.0 and TRL 0.29.1. Dory requires native Dory support, including the corresponding vLLM weight loader. The two models use different recurrent layers and weight synchronization.

    accelerate launch --num_processes 4 -m shallow_training.language.grpo \
      --config configs/ouro.json --run-dir runs/ouro-shallow
    python -m shallow_training.language.evaluate --model runs/ouro-shallow/final \
      --config configs/language-eval.json --loops 1 2 3 4 --world 4 --out runs/ouro-depths

For Dory use `configs/dory.json` and evaluate at one and two passes. For Full, copy the corresponding training config and set `loops` to deployment depth while retaining the time budget. The evaluator writes task-level results and individual records for paired comparisons.

### Compare two evaluations

Run the evaluator for both checkpoints with the same prompts and sampling settings, using separate output directories. To compare the four-pass results, run

    python -m shallow_training.language.compare --ref runs/ouro-full-depths \
      --runs runs/ouro-depths --loops 4 --out runs/ouro-comparison.json

The reported difference is Shallow minus Full in percentage points. Omit `--loops` to require every depth in the reference manifest (or every reference records file for older runs without a manifest). A missing file, duplicate ID or mismatched task stops the comparison. Use a fresh output path so an earlier report cannot be mistaken for a new result.

## Huginn and SenseNova

Both use the shared LoRA trainer. Huginn controls the number of recurrent steps and how many receive gradients. SenseNova controls the pass count of its shared language block and can train on image questions.

    torchrun --standalone --nproc-per-node=4 -m shallow_training.language.sensenova_grpo \
      --config configs/sensenova.json --run-dir runs/sensenova-shallow
    python -m shallow_training.language.evaluate_adapter --backend sensenova \
      --model assets/sensenova --lora runs/sensenova-shallow/lora_final.pt \
      --passes 2 --tasks chartqa geo3k --max-per-task 600 --out runs/sensenova-eval

For Huginn use `configs/huginn.json`, then `evaluate_adapter --backend huginn --model assets/huginn --passes 32` with the trained adapter and an output directory. Omit `--lora` to evaluate the pretrained model.

## LoopVL

Clone the upstream runtime and point `LOOPVL_CODE` at the checkout. Place the released model in `assets/loopvl-1b`. The original two-H800 configurations train on ChartQA and evaluate both adapters at H2L3. The shallow arm uses 200 updates. Full trains for the measured shallow-arm time.

    git clone https://github.com/Tier-Flow/LoopVL external/LoopVL
    git -C external/LoopVL checkout 6c14bed
    export LOOPVL_CODE="$PWD/external/LoopVL"
    torchrun --standalone --nproc-per-node=2 -m shallow_training.language.loopvl_grpo \
      --config configs/loopvl-h800-shallow.json --run-dir runs/loopvl-shallow
    python -m shallow_training.language.evaluate_loopvl --model assets/loopvl-1b \
      --adapter runs/loopvl-shallow/lora_final.pt --schedule H2L3 --out runs/loopvl-eval

Repeat with the Full config and fresh directories. Both adapters are evaluated on the same ChartQA and held-out AI2D questions.
