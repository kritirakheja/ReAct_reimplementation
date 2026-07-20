# ReAct Reimplementation: Tool-Using Question Answering on HotpotQA

This project is a from-scratch Python reimplementation of the core ReAct
(*Reason + Act*) evaluation loop from Yao et al. (2023). It compares three
prompting strategies on a fixed HotpotQA sample while using Wikipedia as an
external knowledge tool:

- **ReAct** alternates natural-language reasoning with Wikipedia actions.
- **Chain-of-Thought (CoT)** reasons and answers without using tools.
- **Act-only** uses Wikipedia actions without explicit reasoning traces.

The goal was not only to reproduce the idea of ReAct, but to inspect how an
agent's model, prompt format, tool interface, and retrieval environment affect
its end-to-end reliability.

## How it works

Each evaluation episode starts with a HotpotQA question and a strategy-specific
few-shot prompt. For tool-using methods, the model interacts with a stateful
Wikipedia environment through three actions:

```text
search[entity]    Load a Wikipedia page and return its first five sentences.
lookup[keyword]   Return the next sentence on the loaded page matching a keyword.
finish[answer]    End the episode and submit an answer.
```

For ReAct, every observation is appended to the running trajectory before the
next model call. The loop stops when the model emits `finish[...]` or reaches
the seven-step action budget.

`WikiEnv` also returns corrective observations for malformed actions rather
than raising an exception, allowing the model to retry within the budget.

## Implementation

| Component | Responsibility |
| --- | --- |
| `src/runner.py` | Runs CoT, Act-only, or ReAct over the evaluation sample; checkpoints results in JSONL and resumes completed questions. |
| `src/wiki_env.py` | Implements the stateful Wikipedia tool environment, including action parsing, recovery messages, and retries. |
| `src/query_cache.py` | Caches successful and failed Wikipedia queries in SQLite for faster, reproducible reruns. |
| `src/llm.py` | Calls the OpenAI API with rate-limit retries. |
| `src/metrics.py` | Computes normalized exact match and soft containment. |
| `src/summarize.py` | Reports aggregate accuracy, completion, step, and estimated-cost metrics. |
| `prompts/` | Few-shot prompting traces transcribed from the paper's HotpotQA appendix. |

## Experimental setup

- Dataset: 150-question deterministic sample from HotpotQA distractor validation
  split (`data/hotpotqa.jsonl`)
- Model: `gpt-4o-mini`
- Temperature: `0`
- Maximum tool actions per episode: `7`
- Knowledge source: live Wikipedia, with a local SQLite query cache
- Metrics: normalized exact match (EM) and soft containment

Exact match follows SQuAD-style normalization: lowercase, punctuation and
article removal, and whitespace normalization. Soft containment is a secondary
measure that counts answers when either normalized answer contains the other.

## Results

The table below compares the three complete, directly comparable 150-question
runs saved in `results/`.

| Method | Questions | Exact match | Soft match | Avg. steps | Finished | Estimated API cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Act-only | 150 | 31.3% | 36.0% | 5.59 | 67.3% | $0.1166 |
| CoT | 150 | 30.7% | 42.7% | 1.00 | 100.0% | $0.0191 |
| ReAct | 150 | 19.3% | 25.3% | 6.43 | 52.7% | $0.2476 |

### Key finding

In this implementation, ReAct did **not** outperform the simpler baselines.
It had the lowest accuracy, lowest completion rate, and highest estimated API
cost. This is an end-to-end finding: adding a reasoning/tool loop did not by
itself improve performance under this model, prompt, action interface, and
retrieval environment.

CoT was substantially cheaper because it required one model call per question,
and it achieved the highest soft-match rate. Act-only slightly led on exact
match while completing more episodes than ReAct.

## Failure analysis

Inspection of saved trajectories identified several practical bottlenecks:

- **Action-format failures.** ReAct produced at least one malformed action in
  26% of episodes. Each invalid action consumed a limited step without
  retrieving evidence or submitting an answer.
- **Exact-title retrieval mismatch.** The Wikipedia environment's
  `search[entity]` action loads article titles, but agents often issued natural
  language search queries such as `search[Brian Gottfried singles titles]`.
  The environment returned possible titles, but the agent often failed to
  select and search a suggested canonical page.
- **Step-budget exhaustion.** ReAct returned `no answer` on 47.3% of episodes,
  typically after repeated failed searches or format errors within the
  seven-action limit.
- **Different experimental conditions from the paper.** The original work used
  a different model and evaluation setup. This project uses a current API model
  and live Wikipedia, so it is a replication-inspired evaluation rather than a
  direct reproduction of the paper's published numbers.
- **Wikipedia drift.** HotpotQA gold labels were created from a 2017 Wikipedia
  snapshot. Current articles may contain updated or rewritten facts, so some
  metric misses can reflect stale gold labels rather than an agent error.

These results show that agent performance depends on the reliability of the
model-to-tool interface as much as on the quality of the model's reasoning.

## Reproducing the runs

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file containing:

```text
OPENAI_API_KEY=your_api_key
```

### 2. Build the deterministic HotpotQA sample (optional)

The sampled dataset is already included as `data/hotpotqa.jsonl`. To regenerate
it using the seed and sample size in `src/config.py`:

```bash
python -m scripts.build_hotpotqa_sample
```

### 3. Run an evaluation

Run commands from `src/`, since the current runner uses paths relative to that
directory:

```bash
cd src
python runner.py --method cot --n 150
python runner.py --method act --n 150
python runner.py --method react --n 150
```

Results are appended to `results/<method>.jsonl`. Existing question IDs are
skipped, so interrupted runs can resume safely.

### 4. Summarize results

```bash
cd src
python summarize.py
```

## Limitations and next steps

The most promising improvements are:

1. Add a dedicated title-selection action or automatically follow a selected
   search suggestion, reducing failures from natural-language search queries.
2. Use structured tool/function calling to eliminate malformed action syntax.
3. Separate reasoning and action generation more strictly in the ReAct prompt.
4. Evaluate against a frozen Wikipedia snapshot or manually tag Wikipedia-drift
   cases during error analysis.
5. Store actual token usage and model metadata in each record so costs can be
   calculated exactly for every run.

## Reference

Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language
Models.*
