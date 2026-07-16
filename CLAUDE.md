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

- `src/config.py` — single source of truth for run parameters: `MODEL`, `TEMPERATURE`, `MAX_STEPS` (per-episode action budget), `STOP_SEQUENCES`, `N_QUESTIONS` (eval sample size), `SEED`.
- `src/wiki_env.py` — `WikiEnv`, the tool environment the agent acts in. Mirrors the action space from the ReAct paper exactly:
  - `search[entity]` → first 5 sentences of the Wikipedia page, or a `Could not find X. Similar: [...]` recovery message with fuzzy suggestions on disambiguation/page errors.
  - `lookup[keyword]` → stateful "Ctrl+F": repeating the same keyword advances a cursor through matching sentences on the currently loaded page; a new keyword rebuilds the hit list. Requires a page to already be loaded via `search`.
  - `finish[answer]` → ends the episode.
  - `WikiEnv.step(action)` is the single dispatch entrypoint: parses a raw action string (`verb[arg]`) via regex, routes to the right method, and returns `(observation, done)`. Malformed actions return a corrective observation rather than raising, so an agent can self-correct instead of crashing.
  - Sentence splitting (`_split_sentences`) strips `== Section ==` headers and splits on sentence boundaries; it's a simple heuristic and known to mis-split on abbreviations (e.g. "Dr. Smith").
  - Call `reset()` between questions to clear page/lookup state.
- `prompts/` — few-shot exemplar files transcribed from the paper's Appendix C.1, one per strategy: `hotpotqa_react.txt` (Thought/Action/Observation traces), `hotpotqa_cot.txt` (Thought/Answer only, no tool use), `hotpotqa_act.txt` (Action/Observation only, no explicit reasoning). These are meant to be used verbatim as the few-shot prefix in prompts sent to the model — the three files share the same underlying HotpotQA questions so the strategies are directly comparable.
- `data/` and `results/` are empty scaffolding (tracked via `.gitkeep`) for the HotpotQA dataset cache and evaluation output respectively; `.gitignore` excludes `data/cache*` and `results/*.jsonl` so raw data/results themselves aren't committed.

## Conventions

- Action strings follow the `verb[argument]` format throughout (`search[...]`, `lookup[...]`, `finish[...]`) — keep any new tools/actions consistent with this parsing convention in `WikiEnv.step`.
- Environment methods return corrective natural-language observations on failure instead of raising, so the agent loop can retry within its `MAX_STEPS` budget — preserve this behavior in any new environment methods.
