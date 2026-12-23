<h1 align="center">Shallow Training, Deep Gains</h1>
<p align="center"><strong>Scaling Reward Fine-Tuning Across Depths in Looped Models</strong></p>

<p align="center">
  <a href="https://doczbs.github.io/">Boshi&nbsp;Zhang</a><sup>*†</sup> &nbsp; SiYuan&nbsp;Ma<sup>*</sup> &nbsp; Yudong&nbsp;Gao<sup>*</sup><br>
  Yutian&nbsp;Zhang &nbsp; Fenghua&nbsp;Zhang &nbsp; Xiaojin&nbsp;Huang &nbsp; Runhan&nbsp;Huang<br>
  <sub>* Equal contribution &nbsp;&nbsp; † Project lead</sub>
</p>

<p align="center">
  <a href="https://doczbs.github.io/ShallowTraining/paper.pdf">📄&nbsp;<strong>Paper</strong></a> &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/">🌐&nbsp;<strong>Project&nbsp;page</strong></a> &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/#film">🎬&nbsp;<strong>Video</strong></a> &nbsp;
  <a href="#run-an-experiment">💻&nbsp;<strong>Code</strong></a>&nbsp;&nbsp;&nbsp;<a href="#citation">🔖&nbsp;<strong>Cite</strong></a>
</p>

<p align="center">
  <a href=".github/readme/depth-comparison.png"><img src=".github/readme/depth-comparison.png" width="100%" alt="Full trains the shared block in four passes and Shallow in one. Both run four passes at inference. For prompts requesting three birds, three apples and four zebras, Full generates two birds, four apples and five zebras. Shallow matches all three counts."></a>
  <br>
  <sub>Looped-DiT B/16 · Same prompt and starting noise in each column · <a href="https://doczbs.github.io/ShallowTraining/#samples">More examples</a></sub>
</p>

**How much depth does reward fine-tuning need?** A looped model applies the same block at every pass. We train that block on shorter rollouts, then reuse it at full depth. On Looped-DiT B/16, reducing training depth from four passes to one raises GenEval from **81.0 to 83.6** at the same training cost.

The useful depth depends on the reward. If every sampled answer is wrong, a binary verifier gives them all the same score. On Ouro, two training passes work better than either one or four. [Explore the reward distributions →](https://doczbs.github.io/ShallowTraining/#shallow-feedback)

## Results

**Full** and **Shallow** get the same GPU time. Full trains at inference depth and Shallow uses fewer passes. We evaluate both alongside the pretrained **Base** at the same depth. **Δ** is Shallow minus Full in percentage points.

### Image generation

Shallow trains with one pass per denoising step. We evaluate all models with four passes on GenEval. [Full results in Table 13](https://doczbs.github.io/ShallowTraining/paper.pdf#page=14)

| Looped-DiT | Full | Shallow | Δ | Base |
| :--- | ---: | ---: | ---: | ---: |
| B/16 | 81.0 | **83.6** | +2.6 | 80.1 |
| B/32 | 79.5 | **81.1** | +1.6 | 75.6 |

<details>
<summary><strong>Beyond GenEval</strong> · Six evaluations of the same checkpoints</summary>

Shallow outperforms Full on all six evaluators for B/16. For B/32, it leads on T2I-CoReBench and ties on PickScore. HPSv2.1 and VQAScore are scaled by 100. [Table 17a](https://doczbs.github.io/ShallowTraining/paper.pdf#page=16)

| Evaluator | B/16 Full | B/16 Shallow | B/32 Full | B/32 Shallow |
| :--- | ---: | ---: | ---: | ---: |
| DPG-Bench | 79.0 | **81.4** | **79.9** | 79.5 |
| T2I-CoReBench | 43.5 | **45.8** | 37.1 | **38.0** |
| PickScore | 23.0 | **23.2** | **22.7** | **22.7** |
| HPSv2.1 | 29.3 | **30.1** | **28.7** | 28.3 |
| VQAScore | 89.3 | **89.6** | **87.4** | 87.0 |
| Qwen3-VL | 92.8 | **94.5** | **93.9** | 93.7 |

</details>

<details>
<summary><strong>Other training rewards</strong> · Six alternatives to GenEval</summary>

Each row uses a different reward for fine-tuning and reports that reward on held-out prompts. HPSv2.1, VQAScore and BLIP-VQA are scaled by 100. [Table 4](https://doczbs.github.io/ShallowTraining/paper.pdf#page=5)

| Training reward | B/16 Full | B/16 Shallow | B/32 Full | B/32 Shallow |
| :--- | ---: | ---: | ---: | ---: |
| PickScore | 21.14 | **21.39** | 20.48 | **20.52** |
| HPSv2.1 | **29.51** | 28.07 | 26.79 | **27.34** |
| Aesthetic | 6.18 | **6.41** | 5.93 | **5.99** |
| VQAScore | 67.87 | **68.46** | 65.28 | **65.57** |
| CLIPScore | 26.47 | **26.53** | 25.78 | **25.99** |
| BLIP-VQA | **70.04** | 69.36 | 68.29 | **68.91** |

</details>

<details>
<summary><strong>Equal updates</strong> · What happens when both models train for 400 steps?</summary>

Shorter rollouts allow more updates per GPU-hour. Giving Full enough time to reach 400 updates narrows the B/16 GenEval gap to 0.81 points. [Table 17b](https://doczbs.github.io/ShallowTraining/paper.pdf#page=16)

| Model | Benchmark | Base | Full | Shallow |
| :--- | :--- | ---: | ---: | ---: |
| B/16 | GenEval | 80.13 | 82.79 | **83.60** |
| B/16 | DPG-Bench | 77.05 | 79.94 | **81.39** |
| B/16 | T2I-CoReBench | 42.29 | 44.28 | **46.21** |
| B/32 | GenEval | 76.08 | 80.27 | **81.44** |
| B/32 | DPG-Bench | 79.54 | **80.38** | 79.49 |
| B/32 | T2I-CoReBench | 36.49 | **37.59** | 37.34 |

</details>

### Language reasoning

We report mean accuracy across tasks. Depth shows shallow training → inference. [Table 3](https://doczbs.github.io/ShallowTraining/paper.pdf#page=4)

| Model | Full | Shallow | Δ | Base | Depth | Tasks |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Ouro-1.4B | 75.6 | **76.8** | +1.2 | 69.5 | 2 → 4 | 7 |
| Dory-4B | 90.4 | **91.7** | +1.3 | 81.5 | 1 → 2 | 7 |
| Huginn-3.5B | 31.7 | **35.3** | +3.6 | 21.1 | 16 → 32 | 5 |

<details>
<summary><strong>Task scores</strong> · All 19 model–task comparisons</summary>

All scores are accuracies (%). K&K denotes Knights and Knaves. [Table 16](https://doczbs.github.io/ShallowTraining/paper.pdf#page=15)

| Task | Ouro Full | Ouro Shallow | Dory Full | Dory Shallow | Huginn Full | Huginn Shallow |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | **95.0** | 94.6 | 95.0 | **95.2** | **52.5** | 45.5 |
| MATH-500 | 84.8 | **87.8** | 92.8 | **94.0** | **27.0** | 26.0 |
| Countdown | 64.8 | **70.6** | **86.6** | 85.6 | 11.5 | **21.5** |
| K&K | **87.0** | **87.0** | 97.0 | **99.0** | 24.0 | **35.0** |
| ARC-C | 89.8 | **91.4** | **94.0** | 93.6 | 43.5 | **48.5** |
| MBPP | **70.8** | 63.8 | 83.4 | **87.8** | — | — |
| IFEval | 37.0 | **42.6** | 83.8 | **87.0** | — | — |

</details>

<details>
<summary><strong>Training depth</strong> · How shallow can Ouro and Huginn go?</summary>

We vary the number of training passes and hold inference depth fixed. Huginn’s eight-pass control used A800 GPUs. [Table 8](https://doczbs.github.io/ShallowTraining/paper.pdf#page=7)

| Model | Training passes | Inference passes | Mean accuracy |
| :--- | ---: | ---: | ---: |
| Ouro | 1 | 4 | 75.0 |
| Ouro | 2 | 4 | **76.8** |
| Ouro | 4 | 4 | 75.6 |
| Huginn | 4 | 32 | 13.7 |
| Huginn | 8 | 32 | 30.2 |
| Huginn | 16 | 32 | **35.3** |
| Huginn | 32 | 32 | 31.7 |

</details>

### Vision–language understanding

SenseNova-9B gains 1.5 points on ChartQA but loses 4.7 on Geometry3K with the same checkpoint. AI2D uses a separate training run. Both LoopVL-1B adapters train on ChartQA. [Table 14](https://doczbs.github.io/ShallowTraining/paper.pdf#page=14)

| Model and task | Full | Shallow | Δ | Base |
| :--- | ---: | ---: | ---: | ---: |
| SenseNova · ChartQA | 87.2 | **88.7** | +1.5 | 76.3 |
| SenseNova · Geometry3K | **68.7** | 64.0 | −4.7 | 62.7 |
| SenseNova · Joint mean | **77.9** | 76.3 | −1.6 | 69.5 |
| SenseNova · AI2D | 83.4 | **85.5** | +2.1 | 83.6 |
| LoopVL · ChartQA | 76.3 | **77.3** | +1.0 | 76.3 |
| LoopVL · AI2D | 72.5 | **75.5** | +3.0 | 75.2 |

SenseNova uses one pass for shallow training and two for inference. LoopVL uses H2L2 for shallow training and H2L3 for inference on H800.

## Which passes benefit from fine-tuning?

Each model runs four passes. We choose the pretrained block (`B`) or the shallow-trained block (`T`) at each pass. **All three models score highest when they reuse the trained block on every pass.**

| Pattern | DiT B/16 | DiT B/32 | Ouro | Trained passes |
| :---: | ---: | ---: | ---: | :--- |
| `BBBB` | 80.1 | 75.6 | 69.7 | None |
| `TTBB` | 81.3 | 79.5 | 72.9 | First two |
| `BBTT` | 82.2 | 78.6 | 74.2 | Last two |
| `TTTT` | **83.6** | **81.1** | **75.1** | All four |

DiT reports GenEval and Ouro reports seven-task mean accuracy. This experiment has its own Base evaluation. Ouro’s mixed patterns also use trained weights outside the recurrent block. [Interactive comparison](https://doczbs.github.io/ShallowTraining/#reuse-caption) · [Table 7a](https://doczbs.github.io/ShallowTraining/paper.pdf#page=7)

### Where does the denoising prediction change?

We give each model the same noisy input and compare its prediction with Base at the same inference depth. In the last row, the model trained with one pass still changes its prediction around the giraffe’s head after four and eight passes.

<p align="center">
  <a href=".github/readme/figure-4.webp"><img src=".github/readme/figure-4.webp" width="100%" alt="Figure 4. Each reference scene is followed by two sets of heatmaps for one-pass and eight-pass training. Each set shows differences from Base at one, four and eight inference passes."></a>
</p>

**Figure 4.** The left group shows one-pass training and the right group shows eight-pass training. Brighter areas indicate larger changes from Base. [Explore the heatmaps](https://doczbs.github.io/ShallowTraining/#prediction-change)

## Run an experiment

Use Python 3.10+ and run commands from the repository root. Each guide covers the model weights, data and CUDA environment.

```bash
git clone https://github.com/DocZbs/ShallowTraining.git
cd ShallowTraining
```

- **[Looped-DiT](shallow_training/image/README.md)** · Compare one and four passes at equal GPU time or equal updates. [B/16 and B/32 config](configs/image.json)
- **[Ouro and Dory](shallow_training/language/README.md#ouro-and-dory)** · Evaluate a GRPO checkpoint at several depths. [Ouro config](configs/ouro.json) · [Dory config](configs/dory.json)
- **[Huginn and SenseNova](shallow_training/language/README.md#huginn-and-sensenova)** · Test a recurrent-block LoRA adapter. [Huginn config](configs/huginn.json) · [SenseNova config](configs/sensenova.json)
- **[LoopVL](shallow_training/language/README.md#loopvl)** · Evaluate both H800 adapters at H2L3 on ChartQA and AI2D. [H2L2 config](configs/loopvl-h800-shallow.json) · [H2L3 config](configs/loopvl-h800-full.json)

<details>
<summary><strong>Reproduce the Looped-DiT weight-reuse comparison</strong></summary>

1. [Set up Looped-DiT](shallow_training/image/README.md#setup) and [start the GenEval workers](shallow_training/image/README.md#start-geneval) in a separate detector environment.
2. [Train Shallow](shallow_training/image/README.md#train-and-compare-depths) on the [8,842 prompts](data/geneval/train.jsonl). The default run saves `runs/shallow/checkpoint_00400.pt` after 400 updates. For the matched-time Full comparison, use `train_hours` from `runs/shallow/status.json` as the budget and evaluate the last saved Full checkpoint.
3. Set `GENEVAL_METADATA` to the official held-out `evaluation_metadata.jsonl`. Both runs use the same prompts and starting noise. Add `BBBB` and `TTTT` to the loop for the Base and all-four rows in the table. Use fresh output directories.

```bash
for pattern in TTBB BBTT; do
  python -m shallow_training.image.generate \
    --backbone assets/b16/looped-dit-b16.pt \
    --text-encoder assets/flan-t5-large \
    --checkpoint runs/shallow/checkpoint_00400.pt \
    --prompts "${GENEVAL_METADATA:?Set GENEVAL_METADATA to the held-out JSONL}" \
    --loops 4 --pattern "$pattern" \
    --out "runs/eval-$pattern"
done
```

[Score each image set with GenEval](shallow_training/image/README.md#evaluate) in the detector environment. Use a separate score file for each pattern.

</details>

## Citation

```bibtex
@misc{zhang2026shallow,
  title  = {{Shallow Training, Deep Gains: Scaling Reward Fine-Tuning
            Across Depths in Looped Models}},
  author = {Zhang, Boshi and Ma, SiYuan and Gao, Yudong and Zhang, Yutian and
            Zhang, Fenghua and Huang, Xiaojin and Huang, Runhan},
  year   = {2026}
}
```
