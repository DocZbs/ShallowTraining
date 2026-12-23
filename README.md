<h1 align="center">Shallow Training, Deep Gains</h1>
<p align="center"><strong>Scaling Reward Fine-Tuning Across Depths in Looped Models</strong></p>

<p align="center">
  Boshi Zhang*† · SiYuan Ma* · Yudong Gao* · Yutian Zhang<br>
  Fenghua Zhang · Xiaojin Huang · Runhan Huang<br>
  <sub>* Equal contribution &nbsp; † Project lead</sub>
</p>

<p align="center">
  <a href="https://doczbs.github.io/ShallowTraining/paper.pdf"><strong>Paper ↗</strong></a>
  &nbsp; · &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/"><strong>Project page ↗</strong></a>
  &nbsp; · &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/#film"><strong>Two-minute film ↗</strong></a>
</p>

**Train with fewer passes through the shared block, then reuse the updated weights at full depth.** On Looped-DiT B/16, training with one pass instead of four raises GenEval from **81.0 to 83.6** under the same training-time budget. Both checkpoints use four passes at inference.

[Results](#results) · [Run an experiment](#run-an-experiment) · [Test where the gains come from](#which-passes-benefit-from-fine-tuning) · [Citation](#citation)

<p align="center">
  <a href="https://doczbs.github.io/ShallowTraining/figures/figure-1.webp">
    <img src="https://doczbs.github.io/ShallowTraining/figures/figure-1.webp" width="880" alt="Looped-DiT training and inference. Full uses four passes to generate each training sample, Shallow uses one. Below, both generate images from the same noise at one through four passes.">
  </a>
</p>

*The prompt asks for four dogs. Each column uses the same starting noise for both models. At four passes, Full draws five dogs and Shallow draws four.*

## Results

A looped model applies the same block repeatedly. Fewer passes make each training rollout cheaper, so a fixed time budget can buy more updates. The trade-off is reward quality. If every answer in a group is wrong, a binary verifier gives the model no preference between them.

**Ouro illustrates how to choose a depth.** At four inference passes, training with one pass scores 75.0 on the seven-task mean. Two passes score **76.8**, ahead of four-pass training at 75.6. When choosing a training depth, check how often sampled answers to the same prompt earn different rewards.

| Model | Metric | Shallow training | Inference | Base | Full | Shallow |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Looped-DiT B/16 | GenEval | 1 | 4 | 80.1 | 81.0 | **83.6** |
| Ouro-1.4B | Seven-task mean | 2 | 4 | 69.5 | 75.6 | **76.8** |
| Dory-4B | Seven-task mean | 1 | 2 | 81.5 | 90.4 | **91.7** |
| Huginn-3.5B | Five-task mean | 16 | 32 | 21.1 | 31.7 | **35.3** |
| SenseNova-9B | ChartQA + Geometry3K mean | 1 | 2 | 69.5 | **77.9** | 76.3 |
| LoopVL-1B | ChartQA | H2L2 | H2L3 | 76.3 | 76.3 | **77.3** |
| LoopVL-1B | AI2D | H2L2 | H2L3 | 75.2 | 72.5 | **75.5** |

Selected results from [Table 3](https://doczbs.github.io/ShallowTraining/paper.pdf#page=4). Each row evaluates all three models at the same inference depth. **Base** uses pretrained weights. **Full** trains at inference depth. **Shallow** trains at the smaller depth shown. Both LoopVL rows use adapters trained on ChartQA.

## Run an experiment

Start with Python 3.10 or newer. Run commands from the repository root.

```bash
git clone https://github.com/DocZbs/ShallowTraining.git
cd ShallowTraining
```

Follow the guide for your model before installing dependencies. The image experiments use separate training and GenEval environments. The language and vision–language experiments use model-specific runtimes.

| Experiment guide | Training configuration | What to compare |
| :--- | :--- | :--- |
| [Looped-DiT B/16 or B/32](shallow_training/image/README.md) | [DiffusionNFT](configs/image.json) | One vs. four passes with the same training time or the same number of updates |
| [Ouro and Dory](shallow_training/language/README.md#ouro-and-dory) | [Ouro](configs/ouro.json) · [Dory](configs/dory.json) | Evaluate one GRPO checkpoint at several inference depths |
| [Huginn and SenseNova-Loop](shallow_training/language/README.md#huginn-and-sensenova) | [Huginn](configs/huginn.json) · [SenseNova](configs/sensenova.json) | Evaluate with and without a recurrent-block LoRA adapter |
| [LoopVL](shallow_training/language/README.md#loopvl) | [H2L2](configs/loopvl-h800-shallow.json) · [H2L3](configs/loopvl-h800-full.json) | Evaluate both schedules at H2L3 on ChartQA and AI2D |

For a first Looped-DiT comparison, [start the reward workers](shallow_training/image/README.md#start-geneval) and [train both checkpoints](shallow_training/image/README.md#train-and-compare-depths). The default Shallow run uses [8,842 training prompts](data/geneval/train.jsonl) and saves `runs/shallow/checkpoint_00400.pt` after 400 iterations. Use `train_hours` from `runs/shallow/status.json` as the Full budget. Full can stop earlier, so use its last saved checkpoint for evaluation.

## Which passes benefit from fine-tuning?

With the Shallow checkpoint above, apply the learned weights to just two of the four passes. `TTBB` uses them early and `BBTT` uses them late. Each **T** selects the trained block and each **B** selects the pretrained block.

Set `GENEVAL_METADATA` to the official held-out `evaluation_metadata.jsonl`. The two runs use the same prompts and seeds. Each output directory must be new.

```bash
for pattern in TTBB BBTT; do
  python -m shallow_training.image.generate \
    --backbone assets/b16/looped-dit-b16.pt \
    --text-encoder assets/flan-t5-large \
    --checkpoint runs/shallow/checkpoint_00400.pt \
    --prompts "${GENEVAL_METADATA:?Set GENEVAL_METADATA to the held-out JSONL}" \
    --loops 4 --pattern "$pattern" --seed 0 \
    --out "runs/eval-$pattern"
done
```

[Score both image sets with GenEval](shallow_training/image/README.md#evaluate), using `runs/eval-TTBB` and `runs/eval-BBTT` as inputs and separate score files. A higher score for `BBTT` means the learned weights helped more in the last two passes for this comparison.

## Citation

```bibtex
@misc{zhang2026shallow,
  title = {{Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models}},
  author = {Zhang, Boshi and Ma, SiYuan and Gao, Yudong and Zhang, Yutian and Zhang, Fenghua and Huang, Xiaojin and Huang, Runhan},
  year = {2026}
}
```
