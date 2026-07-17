# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A from-scratch reimplementation of ReAct (Yao et al., 2023, "ReAct: Synergizing Reasoning and Acting in Language Models"), evaluated on HotpotQA. The project compares three prompting strategies — ReAct, Chain-of-Thought (CoT), and Act-only — against a Wikipedia tool environment.

The codebase is at an early stage: the Wikipedia environment and config are implemented, but the agent loop / runner that ties prompts + model + environment together for evaluation has not been written yet.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires an `OPENAI_API_KEY` in `.env` (loaded via `python-dotenv`; see `.env.example`-style key in `.env`).

There is no test suite, linter, or build step configured yet — don't assume `pytest`/`ruff`/etc. are set up until they actually appear in the repo.

## Architecture

- `src/config.py` — single source of truth for run parameters: `MODEL`, `TEMPERATURE`, `MAX_STEPS` (per-episode action budget), `STOP_SEQUENCES`, `N_QUESTIONS` (eval sample size), `SEED`, `CACHE_DB_PATH` (Wikipedia query cache location).
- `src/wiki_env.py` — `WikiEnv`, the tool environment the agent acts in. Mirrors the action space from the ReAct paper exactly:
  - `search[entity]` → first 5 sentences of the Wikipedia page, or a `Could not find X. Similar: [...]` recovery message with fuzzy suggestions on disambiguation/page errors.
  - `lookup[keyword]` → stateful "Ctrl+F": repeating the same keyword advances a cursor through matching sentences on the currently loaded page; a new keyword rebuilds the hit list. Requires a page to already be loaded via `search`.
  - `finish[answer]` → ends the episode.
  - `WikiEnv.step(action)` is the single dispatch entrypoint: parses a raw action string (`verb[arg]`) via regex, routes to the right method, and returns `(observation, done)`. Malformed actions return a corrective observation rather than raising, so an agent can self-correct instead of crashing.
  - Sentence splitting (`_split_sentences`) strips `== Section ==` headers and splits on sentence boundaries; it's a simple heuristic and known to mis-split on abbreviations (e.g. "Dr. Smith").
  - Call `reset()` between questions to clear page/lookup state.
  - `search()` is backed by `src/query_cache.py`'s `QueryCache` (SQLite, `data/cache.sqlite` by default): every query — success, disambiguation, or page-not-found — is cached by exact entity string, so repeated queries (across runs, strategies, or a rerun after a crash) never hit Wikipedia twice and eval runs are reproducible even if the live article changes later.
- `src/metrics.py` — scoring for HotpotQA predictions: `normalize_answer` (SQuAD-style: lowercase, strip punctuation/articles, collapse whitespace), `exact_match` (EM on normalized strings), and `soft_contains` (secondary, looser signal: does one normalized answer contain the other). F1 is intentionally not implemented.
- `scripts/build_hotpotqa_sample.py` — loads the HotpotQA distractor dev set (`hotpotqa/hotpot_qa`, `validation` split) via HuggingFace `datasets`, samples `N_QUESTIONS` questions with `SEED` for a deterministic, reproducible sample, and writes `id`/`question`/`answer`/`type`/`level` per line to `data/hotpotqa.jsonl`. Run via `python -m scripts.build_hotpotqa_sample` from the repo root.
- `prompts/` — few-shot exemplar files transcribed from the paper's Appendix C.1, one per strategy: `hotpotqa_react.txt` (Thought/Action/Observation traces), `hotpotqa_cot.txt` (Thought/Answer only, no tool use), `hotpotqa_act.txt` (Action/Observation only, no explicit reasoning). These are meant to be used verbatim as the few-shot prefix in prompts sent to the model — the three files share the same underlying HotpotQA questions so the strategies are directly comparable.
- `data/` and `results/` are empty scaffolding (tracked via `.gitkeep`) for the HotpotQA dataset cache and evaluation output respectively; `.gitignore` excludes `data/cache*` and `results/*.jsonl` so raw data/results themselves aren't committed. `data/hotpotqa.jsonl` (the fixed eval sample) is the exception — it's committed so the exact sample is reproducible without rerunning the HF download.

## Known issues

- **Wikipedia drift**: HotpotQA gold answers were annotated against a 2017 Wikipedia snapshot. `WikiEnv` (and its query cache) reads current/live Wikipedia, which has drifted since — updated figures, changed office-holders, merged or rewritten articles. Some `exact_match`/`soft_contains` misses are therefore gold-label staleness, not genuine model reasoning failures. During failure analysis, manually check misses against current Wikipedia before attributing them to the model — don't auto-count every metric miss as an error. Eval output should record the prediction, gold answer, and both metric booleans per question so these cases can be tagged after the fact.

## Conventions

- Action strings follow the `verb[argument]` format throughout (`search[...]`, `lookup[...]`, `finish[...]`) — keep any new tools/actions consistent with this parsing convention in `WikiEnv.step`.
- Environment methods return corrective natural-language observations on failure instead of raising, so the agent loop can retry within its `MAX_STEPS` budget — preserve this behavior in any new environment methods.
