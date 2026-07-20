"""Summarize eval results: reads results/*.jsonl and prints one row per
method with EM, soft_contains, average steps, % finished, and an estimated
API cost for that method's whole run.

Cost and step counts are reconstructed from the `trajectory` string, since
individual records don't store call/token counts directly.
"""

import json
import os
import re

import config

CHARS_PER_TOKEN = 4  # rough heuristic; no tokenizer dependency in requirements.txt

# $ per 1M tokens. Update if config.MODEL or OpenAI's pricing changes.
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

STEP_SPLIT = {
    "act": re.compile(r"(?=Action \d+:)"),
    "react": re.compile(r"(?=Thought \d+:)"),
}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def load_prompt(method: str) -> str:
    with (config.PROMPTS_DIR / f"hotpotqa_{method}.txt").open() as f:
        return f.read()


def call_costs(record: dict, fewshot: dict) -> tuple[int, int]:
    """Return (input_tokens, output_tokens) for one record's full episode."""
    method = record["method"]

    if method not in STEP_SPLIT:
        # cot: a single call; trajectory is the raw completion (see run_cot).
        prompt = fewshot[method] + f"Question: {record['question']}\nThought:"
        return estimate_tokens(prompt), estimate_tokens(record["trajectory"])

    chunks = STEP_SPLIT[method].split(record["trajectory"])
    chunks = [c for c in chunks if c.strip()]

    prefix = fewshot[method] + f"Question: {record['question']}\n"
    in_tokens = 0
    out_tokens = 0
    for chunk in chunks:
        in_tokens += estimate_tokens(prefix)
        model_part = re.split(r"Observation \d+:", chunk, maxsplit=1)[0]
        out_tokens += estimate_tokens(model_part)
        prefix += chunk
    return in_tokens, out_tokens


def summarize(path: str, fewshot: dict) -> dict:
    method = os.path.splitext(os.path.basename(path))[0]
    with open(path, "r") as f:
        records = [json.loads(line) for line in f]

    n = len(records)
    em = sum(r["exact_match"] for r in records) / n
    soft = sum(r["soft_contains"] for r in records) / n
    finished = sum(r["prediction"] != "no answer" for r in records) / n

    if method in STEP_SPLIT:
        steps = [len(STEP_SPLIT[method].split(r["trajectory"])) for r in records]
    else:
        steps = [1] * n
    avg_steps = sum(steps) / n

    pricing = PRICING.get(config.MODEL)
    if pricing is None:
        cost = None
    else:
        total_in = total_out = 0
        for r in records:
            in_tok, out_tok = call_costs(r, fewshot)
            total_in += in_tok
            total_out += out_tok
        cost = total_in / 1e6 * pricing["input"] + total_out / 1e6 * pricing["output"]

    return {
        "method": method,
        "n": n,
        "em": em,
        "soft": soft,
        "avg_steps": avg_steps,
        "finished": finished,
        "cost": cost,
    }


def main():
    paths = sorted(config.RESULTS_DIR.glob("*.jsonl"))
    if not paths:
        print(f"No results found in {config.RESULTS_DIR}")
        return

    fewshot = {m: load_prompt(m) for m in ("cot", "act", "react")}
    rows = [summarize(p, fewshot) for p in paths]

    header = f"{'method':<8}{'n':>5}{'EM':>8}{'soft':>8}{'avg steps':>11}{'% finished':>12}{'est. cost':>12}"
    print(header)
    print("-" * len(header))
    for row in rows:
        cost_str = f"${row['cost']:.4f}" if row["cost"] is not None else "n/a"
        print(
            f"{row['method']:<8}{row['n']:>5}{row['em']:>8.1%}{row['soft']:>8.1%}"
            f"{row['avg_steps']:>11.2f}{row['finished']:>12.1%}{cost_str:>12}"
        )


if __name__ == "__main__":
    main()
