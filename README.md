<p align="center">
  <a href="https://doczbs.github.io/ShallowTraining/"><picture>
    <source media="(max-width: 600px)" srcset=".github/readme/shallow-training-mobile.png">
    <img src=".github/readme/shallow-training.png" width="100%" alt="Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models">
  </picture></a>
</p>

<p align="center">
  <a href="https://doczbs.github.io/">Boshi&nbsp;Zhang</a><sup>*†</sup> &nbsp; SiYuan&nbsp;Ma<sup>*</sup> &nbsp; Yudong&nbsp;Gao<sup>*</sup><br>
  Yutian&nbsp;Zhang &nbsp; Fenghua&nbsp;Zhang &nbsp; Xiaojin&nbsp;Huang &nbsp; Runhan&nbsp;Huang<br>
  <sub>* Equal contribution &nbsp;&nbsp; † Project lead</sub>
</p>

<p align="center">
  <a href="https://doczbs.github.io/ShallowTraining/paper.pdf"><strong>Paper</strong></a> &nbsp; &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/"><strong>Project page</strong></a> &nbsp; &nbsp;
  <a href="https://doczbs.github.io/ShallowTraining/#film"><strong>2-minute video</strong></a> &nbsp; &nbsp;
  <a href="#run-an-experiment"><strong>Run the code</strong></a> &nbsp; &nbsp;
  <a href="#citation"><strong>Cite</strong></a>
</p>

**Can a four-pass model learn from one-pass rollouts?** Every pass in a looped model uses the same weights. Shorter rollouts let us update those weights more often in a fixed time budget, then reuse them at full depth.

On Looped-DiT B/16, we fine-tune with GenEval rewards. **One pass** per denoising step during training scores **83.6** versus **81.0** for four. Both models run four passes at inference. [Explore the generated images →](https://doczbs.github.io/ShallowTraining/#samples)

## Which passes benefit from fine-tuning?

Each pass uses either the pretrained block (**B**) or the block fine-tuned at one pass (**T**).

<picture>
  <source media="(max-width: 600px)" srcset=".github/readme/weight-reuse-mobile.png">
  <img src=".github/readme/weight-reuse.png" width="100%" alt="GenEval scores with pretrained, first-two, last-two and all-four reuse. Looped-DiT B/16 scores 80.1, 81.3, 82.2 and 83.6. B/32 scores 75.6, 79.5, 78.6 and 81.1.">
</picture>

B/16 benefits more from the last two passes, while B/32 benefits more from the first two. **Both score highest when all four passes use the trained block.** [Try other combinations](https://doczbs.github.io/ShallowTraining/#reuse-caption) · [Table 7a](https://doczbs.github.io/ShallowTraining/paper.pdf#page=7)

## Results

**How shallow can training go?** On Ouro, one pass often produces only wrong answers for a prompt, so every sample gets the same reward. Two-pass training scores **76.8** across seven tasks, ahead of one pass (75.0) and four (75.6). [See the reward distributions →](https://doczbs.github.io/ShallowTraining/#shallow-feedback)

| Model | Full | Shallow | Base | Depth | Benchmark |
| :--- | ---: | ---: | ---: | :---: | :--- |
| Looped-DiT B/16 | 81.0 | **83.6** | 80.1 | 1 → 4 | GenEval |
| Ouro-1.4B | 75.6 | **76.8** | 69.5 | 2 → 4 | 7-task mean |
| Dory-4B | 90.4 | **91.7** | 81.5 | 1 → 2 | 7-task mean |
| Huginn-3.5B | 31.7 | **35.3** | 21.1 | 16 → 32 | 5-task mean |
| SenseNova-9B | **77.9** | 76.3 | 69.5 | 1 → 2 | ChartQA + Geometry3K mean |
| LoopVL-1B | 76.3 | **77.3** | 76.3 | H2L2 → H2L3 | ChartQA |
| LoopVL-1B | 72.5 | **75.5** | 75.2 | H2L2 → H2L3 | AI2D |

**Depth** shows training → inference for **Shallow**. **Full** trains at inference depth with the same GPU time. **Base** uses pretrained weights. Each row holds inference depth fixed. Both LoopVL adapters train on ChartQA. [All benchmarks · Table 3](https://doczbs.github.io/ShallowTraining/paper.pdf#page=4)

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
3. Set `GENEVAL_METADATA` to the official held-out `evaluation_metadata.jsonl`. Compare early and late reuse with the same prompts and seeds. Add `BBBB` and `TTTT` to the loop for the two endpoints in the figure. Use fresh output directories.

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
