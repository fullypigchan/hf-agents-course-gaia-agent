"""Run the GAIA agent on the Unit 4 questions and submit the answers.

Usage:
    python run.py                 # answer all questions, then submit
    python run.py --no-submit     # answer only (answers are cached in answers.json)
    python run.py --submit-only   # submit what is already in answers.json
    python run.py --retry-empty   # re-run questions whose cached answer is empty
    python run.py --redo          # ignore the cache and answer every question again

Environment variables:
    OPENAI_API_KEY   (or GEMINI_API_KEY / HF_TOKEN)
    HF_USERNAME      your Hugging Face username (default: pigchan)
    AGENT_CODE_URL   public link to this code (default: the GitHub repo below)
    MODEL_ID         optional model override, e.g. gpt-4.1-mini
"""
import argparse
import json
import os
import time

import requests

from agent import DEFAULT_API_URL, GaiaAgent

CACHE_PATH = "answers.json"
HF_USERNAME = os.getenv("HF_USERNAME", "pigchan")
AGENT_CODE_URL = os.getenv("AGENT_CODE_URL", "https://github.com/fullypigchan/hf-agents-course-gaia-agent")


def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def answer_all(retry_empty: bool, redo: bool = False):
    questions = requests.get(f"{DEFAULT_API_URL}/questions", timeout=30).json()
    print(f"Fetched {len(questions)} questions.")
    cache = {} if redo else load_cache()
    agent = GaiaAgent()
    for i, q in enumerate(questions, 1):
        tid = q["task_id"]
        if tid in cache and (cache[tid] or not retry_empty):
            print(f"[{i}/{len(questions)}] cached: {cache[tid]!r}")
            continue
        print(f"\n[{i}/{len(questions)}] {q['question'][:100]}")
        try:
            ans = agent(q["question"], task_id=tid, file_name=q.get("file_name") or "")
        except Exception as e:  # noqa: BLE001
            print(f"  error: {e}")
            ans = ""
        cache[tid] = ans
        save_cache(cache)
        print(f"  -> {ans!r}")
        time.sleep(1)
    return questions, cache


def submit(cache):
    answers = [{"task_id": k, "submitted_answer": v} for k, v in cache.items()]
    payload = {"username": HF_USERNAME, "agent_code": AGENT_CODE_URL, "answers": answers}
    r = requests.post(f"{DEFAULT_API_URL}/submit", json=payload, timeout=120)
    print(r.status_code, r.text)
    r.raise_for_status()
    d = r.json()
    print(f"\nScore: {d.get('score')}% ({d.get('correct_count')}/{d.get('total_attempted')})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--submit-only", action="store_true")
    ap.add_argument("--retry-empty", action="store_true")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    if args.submit_only:
        submit(load_cache())
    else:
        _, cache = answer_all(args.retry_empty, args.redo)
        if not args.no_submit:
            submit(cache)
