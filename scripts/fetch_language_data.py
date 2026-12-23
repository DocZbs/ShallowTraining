"""Download task files in the layout consumed by the language dataset readers."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASETS = {
    "openai/gsm8k": ["main/*.parquet"],
    "EleutherAI/hendrycks_math": ["*.parquet"],
    "HuggingFaceH4/MATH-500": ["test.jsonl"],
    "Jiayi-Pan/Countdown-Tasks-3to4": ["*.parquet"],
    "K-and-K/knights-and-knaves": ["*.jsonl"],
    "allenai/ai2_arc": ["ARC-Challenge/*.parquet"],
    "allenai/RLVR-IFeval": ["*.parquet"],
    "google/IFEval": ["*.jsonl"],
    "google-research-datasets/mbpp": ["full/*.parquet"],
    "openai/openai_humaneval": ["*.parquet"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/llm"))
    args = parser.parse_args()
    for repo, files in DATASETS.items():
        snapshot_download(repo, repo_type="dataset", allow_patterns=files,
                          local_dir=args.out / repo.replace("/", "__"))


if __name__ == "__main__":
    main()
