import argparse
import json
import os
from llm import call_llm
from wiki_env import WikiEnv
import config
from query_cache import QueryCache
from metrics import exact_match, soft_contains
import re

def run_cot(question):
    with (config.PROMPTS_DIR / "hotpotqa_cot.txt").open() as f:
       COT_PROMPT = f.read()
    prompt = COT_PROMPT + f"Question: {question}\nThought:"
    response = call_llm(prompt, stop=["\nQuestion:"])
    parts = response.lower().split("so the answer is")
    if len(parts) > 1:
        prediction = parts[-1].strip().strip(".")
    else:
        # net 2: the "Answer:" format the model actually used
        parts = response.lower().split("answer:")
        if len(parts) > 1:
            prediction = parts[-1].strip().strip(".")
        else:
            print("extraction failed:", question)
            prediction = response
    return prediction, response

def run_act(question):
    with (config.PROMPTS_DIR / "hotpotqa_act.txt").open() as f:
        ACT_PROMPT = f.read()

    env = WikiEnv()
    trajectory = ""

    for i in range(1, config.MAX_STEPS + 1):
        prompt = ACT_PROMPT + f"Question: {question}\n" + trajectory + f"Action {i}:"
        response = call_llm(prompt, stop=config.STOP_SEQUENCES)

        action = response.strip()

        obs, done = env.step(action)

        trajectory += f"Action {i}: {action}\nObservation {i}: {obs}\n"

        print(f"--- step {i} ---")
        print("Action:", action)
        print("Observation:", obs)

        if done:
            return obs, trajectory

    return "no answer", trajectory

def run_react(question):
    with (config.PROMPTS_DIR / "hotpotqa_react.txt").open() as f:
       REACT_PROMPT = f.read()

    env = WikiEnv()
    trajectory = ""

    for i in range(1, config.MAX_STEPS + 1):
        prompt = REACT_PROMPT + f"Question: {question}\n" + trajectory + f"Thought {i}:"
        response = call_llm(prompt, stop=config.STOP_SEQUENCES)

        match = re.search(r"Action\s*\d*\s*:\s*(.*)", response, re.DOTALL)
        action = match.group(1).strip() if match else response.strip()

        obs, done = env.step(action)

        trajectory += f"Thought {i}:{response}\nObservation {i}: {obs}\n"

        print(f"--- step {i} ---")
        print("Thought/Action:", response.strip())
        print("Observation:", obs)

        if done:
            return obs, trajectory

    return "no answer", trajectory

METHODS = {"cot": run_cot, "act": run_act, "react": run_react}


if __name__ == "__main__":
    # get arguments from command line

    parser = argparse.ArgumentParser(description="Run the application with specified options.")

    parser.add_argument("--method", choices=["cot", "act", "react"])
    parser.add_argument("--n", type=int)

    args = parser.parse_args()

    # load the questions

    with (config.DATA_DIR / "hotpotqa.jsonl").open() as file:
        questions = [json.loads(line) for line in file]

    questions = questions[:args.n]

    # experiment loop and save results to a file
    method_fn = METHODS[args.method]

    result_path = config.RESULTS_DIR / f"{args.method}.jsonl"

    done_ids = set()
    if os.path.exists(result_path):
        with open(result_path, "r") as f:
            done_ids = {json.loads(line)["id"] for line in f}

    questions = [q for q in questions if q["id"] not in done_ids]
    print(f"resuming: {len(done_ids)} already done, {len(questions)} remaining")

    for q in questions:
        pred, traj = method_fn(q["question"])
        record = {
            "id": q["id"],
            "question": q["question"],
            "gold": q["answer"],
            "method": args.method,
            "prediction": pred,
            "trajectory": traj,
            "exact_match": exact_match(pred, q["answer"]),
            "soft_contains": soft_contains(pred, q["answer"]),
        }

        with open(result_path, "a") as f:
            f.write(json.dumps(record) + "\n")
