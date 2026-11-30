# Reproducing the comparisons

[reproducibility.yaml](reproducibility.yaml) gives the GenEval prompt counts, sampling probabilities, partial-credit reward, language task splits, public resource identifiers and recorded hardware and update counts. Appendix A of the paper describes the training and evaluation procedures.

[reward-scores.csv](reward-scores.csv) contains the held-out reward values in Table 4 for both Looped-DiT backbones at four deployment passes and CFG 1. Each row compares the pretrained Base, Full trained at four passes and Shallow trained at one pass. HPSv2.1, VQAScore and BLIP-VQA use the paper’s ×100 display scale. These values are reported to two decimal places.

## Using the settings

1. Generate GenEval training prompts using the five categories and probabilities listed under `geneval`. Reserve the 64 probe prompts and all 553 benchmark prompts. Apply both the normalized-text and structured overlap exclusions. The training reward gives equal weight to the binary verdict and partial credit.
2. For the other image rewards, use the hardware for the relevant backbone and reward under `other_reward_runs`. The time budget covers rollouts, reward scoring and optimization. The paper specifies checkpoint selection in Appendix B.2. A null Full-update count denotes an unreported count.
3. Evaluate both trained conditions at the same deployment depth. For the language suite, evaluate one response per question and average task accuracies with equal task weight. Keep the shallow training depth distinct from the evaluation depth when reconstructing the tables.

The Huginn eight-pass control records both elapsed A800 GPU-hours and the A100 reference used to calibrate its budget. The LoopVL section records the H800 training pair, its ChartQA evaluation, and its held-out AI2D scores.

## Upstream evaluators

The compositional benchmark uses the [official GenEval implementation](https://github.com/djghosh13/geneval). Aesthetic evaluation uses the [improved aesthetic predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor).
