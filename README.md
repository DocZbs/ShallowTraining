# Shallow Training, Deep Gains

**Scaling Reward Fine-Tuning Across Depths in Looped Models**

Boshi Zhang¹*† · SiYuan Ma¹* · Yudong Gao²*<br>
Yutian Zhang³ · Fenghua Zhang⁴ · Xiaojin Huang¹ · Runhan Huang¹

¹ Tsinghua University · ² The Hong Kong University of Science and Technology · ³ Zhejiang University · ⁴ University of Southern California<br>
\* Equal contribution · † Project lead

[Project homepage](https://doczbs.github.io/ShallowTraining/) · [Paper (PDF)](https://doczbs.github.io/ShallowTraining/paper.pdf) · [Two-minute film](https://doczbs.github.io/ShallowTraining/#film) · [Citation](docs/citation.bib)

A looped model can receive a reward after one pass through its shared block and run that block four times at inference. With equal training time, this gives Looped-DiT B/16 a GenEval score of **83.6%**, compared with **81.0%** for four-pass training in the primary seed. Across model families, the benefit depends on whether shallow outputs already provide an informative reward.

[![Full and Shallow generations for the prompt “a photo of four dogs”, at one through four inference passes](docs/figures/depth-sequence.webp)](https://doczbs.github.io/ShallowTraining/#figures)

Each column adds one inference pass. The top row uses Full and the bottom row uses Shallow. At four passes, Full generates five dogs and Shallow generates the requested four. The [interactive results](https://doczbs.github.io/ShallowTraining/#figures) let you step through this example and compare reward gains across 400 prompts.

## Research materials

| Material | Contents |
| --- | --- |
| [Paper source](paper/) | Manuscript, appendix, bibliography and original figures |
| [Experimental settings](paper/anc/reproducibility.yaml) | Model configurations, evaluation protocols and compute budgets |
| [Reward scores](paper/anc/reward-scores.csv) | Held-out reward values for the two Looped-DiT backbones |
| [GenEval samples](docs/figures/examples.json) | 28 prompts with Base, Full and Shallow images and detector verdicts |
| [Project website](docs/) | Interactive comparisons, diagrams, narrated film and captions |

## Build locally

Build the paper with pdfLaTeX and the included bibliography.

```sh
cd paper
latexmk -pdf -bibtex- -interaction=nonstopmode -halt-on-error main.tex
```

To preview the website, run the following from the repository root and open the local address printed by the server.

```sh
npx --yes serve@14.2.5 docs --listen tcp://127.0.0.1:8143 --no-clipboard
```

## Citation

```bibtex
@misc{zhang2026shallow,
  title = {{Shallow Training, Deep Gains: Scaling Reward Fine-Tuning Across Depths in Looped Models}},
  author = {Zhang, Boshi and Ma, SiYuan and Gao, Yudong and Zhang, Yutian and Zhang, Fenghua and Huang, Xiaojin and Huang, Runhan},
  year = {2026}
}
```
