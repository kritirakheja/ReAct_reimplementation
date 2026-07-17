"""Sample a fixed subset of the HotpotQA distractor dev set to data/hotpotqa.jsonl.
Run from the repo root: python -m scripts.build_hotpotqa_sample
"""

import json
from pathlib import Path
from datasets import load_dataset
from src.config import N_QUESTIONS, SEED

OUT_PATH = Path("data/hotpotqa.jsonl")
KEEP_FIELDS = ("id", "question", "answer", "type", "level")

def main():
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    sample = ds.shuffle(seed=SEED).select(range(N_QUESTIONS))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for ex in sample:
            f.write(json.dumps({k: ex[k] for k in KEEP_FIELDS}) + "\n")

    print(f"Wrote {len(sample)} questions to {OUT_PATH}")

if __name__ == "__main__":
    main()
