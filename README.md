# Shallow Training, Deep Gains

Research code for *Scaling Reward Fine-Tuning Across Depths in Looped Models*.

[Project page](https://doczbs.github.io/ShallowTraining/) · [Paper](https://doczbs.github.io/ShallowTraining/paper.pdf) · [Citation](CITATION.cff)

Train a shared recurrent block with rewards collected at shallow depth, then run the same weights at the model's deployment depth. The repository includes the training loops, task verifiers, paired evaluation utilities and experiment configurations.

| Model | Train | Evaluate |
| --- | --- | --- |
| Looped-DiT B/16 and B/32 | [DiffusionNFT](shallow_training/image/train.py) | [Generate at a chosen depth or substitute weights by pass](shallow_training/image/generate.py) |
| Ouro and Dory | [GRPO](shallow_training/language/grpo.py) | [Depth sweep](shallow_training/language/evaluate.py) |
| Huginn and SenseNova-Loop | [Recurrent-block LoRA](shallow_training/language/sensenova_grpo.py) | [Greedy evaluation](shallow_training/language/evaluate_adapter.py) |
| LoopVL | [GRPO with H/L schedules](shallow_training/language/loopvl_grpo.py) | [ChartQA and AI2D](shallow_training/language/evaluate_loopvl.py) |

## Run an experiment

- [Image generation](shallow_training/image/README.md) covers installation, the GenEval reward worker, matched-time Shallow and Full training, and testing the trained core only on later passes.
- [Language and vision–language models](shallow_training/language/README.md) covers data preparation, model-specific runtimes, training and evaluation. The [configs](configs/) include the original LoopVL H800 pair.
- [CPU tests](tests/) cover reward normalization, one optimizer update on a small Looped-DiT, weight substitution and depth configuration.

The paper source, figures and website are maintained on the [project-site branch](https://github.com/DocZbs/ShallowTraining/tree/project-site).
