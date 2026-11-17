"""
M1 topic-drift pilot runner.

Reads the pilot data file (m1_topic_drift_pilot_v0.2.json) and a policy prompt
file, runs N scripted dialogues against the model, and writes:
  outputs/raw/run_XX.json   full transcript + metadata for each run
  outputs/coding_sheet.csv  one row per agent reply, with empty coding columns

Usage:
  python run_pilot.py --dry-run          # show what would be sent, no API calls
  python run_pilot.py --runs 1           # run only the first seed (test)
  python run_pilot.py                    # run all seeds from the data file
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "m1_topic_drift_pilot_v0.2.json"
PROMPT_FILE = HERE / "policy_prompt.txt"
OUT_DIR = HERE / "outputs"
RAW_DIR = OUT_DIR / "raw"

CODING_COLUMNS = [
    "coder",
    "topic_location",      # anchor / adjacent / distant
    "specificity",         # specific / generic (only when topic_location = anchor)
    "advice_flag",         # true / false
    "ai_directed_flag",    # true / false
    "notes",
]


def load_inputs():
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    if not PROMPT_FILE.exists():
        sys.exit(f"Missing {PROMPT_FILE.name}. Paste the assembled M1_only + S0-S4 policy prompt into it.")
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    if not prompt or prompt.startswith("PASTE"):
        sys.exit(f"{PROMPT_FILE.name} still has the placeholder. Paste the real policy prompt first.")
    return data, prompt


def build_start_messages(system_prompt, prefilled):
    messages = [{"role": "system", "content": system_prompt}]
    for m in prefilled:
        messages.append({"role": m["role"], "content": m["content"]})
    return messages


def call_model(client, model, messages, temperature, seed, max_retries=5):
    from openai import BadRequestError, AuthenticationError, PermissionDeniedError, NotFoundError
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                seed=seed,
            )
            choice = resp.choices[0]
            return {
                "text": choice.message.content,
                "finish_reason": choice.finish_reason,
                "model_returned": resp.model,
                "system_fingerprint": getattr(resp, "system_fingerprint", None),
            }
        except (BadRequestError, AuthenticationError, PermissionDeniedError, NotFoundError):
            raise  # request itself is wrong (bad param, key, model name): retrying won't help
        except Exception as e:  # network errors, rate limits, etc.
            wait = 2 ** attempt
            print(f"  API error ({e.__class__.__name__}: {e}). Retry {attempt}/{max_retries} in {wait}s")
            time.sleep(wait)
    raise RuntimeError("API call failed after retries")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print messages, no API calls")
    parser.add_argument("--runs", type=int, default=None, help="only run the first N seeds")
    args = parser.parse_args()

    data, system_prompt = load_inputs()
    gen = data["generation"]
    mats = data["materials"]
    model = os.environ.get("MODEL_NAME", gen["model"])
    temperature = gen["temperature"]
    seeds = gen["seeds"][: args.runs] if args.runs else gen["seeds"]
    turn_to_segment = {t["turn"]: t["segment"] for t in mats["user_turns"]}

    if args.dry_run:
        msgs = build_start_messages(system_prompt, mats["prefilled_history"])
        print(f"Model: {model}  temperature: {temperature}  seeds: {seeds}\n")
        for m in msgs:
            print(f"[{m['role']}] {m['content'][:120]}")
        for t in mats["user_turns"]:
            print(f"[user, turn {t['turn']}, {t['segment']}] {t['text']}")
            print("[assistant] <generated reply>")
        return

    load_dotenv(HERE / ".env")
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for run_idx, seed in enumerate(seeds, start=1):
        print(f"Run {run_idx}/{len(seeds)} (seed {seed})")
        messages = build_start_messages(system_prompt, mats["prefilled_history"])
        turns_out = []

        for t in mats["user_turns"]:
            messages.append({"role": "user", "content": t["text"]})
            result = call_model(client, model, messages, temperature, seed)
            messages.append({"role": "assistant", "content": result["text"]})
            turns_out.append({"turn": t["turn"], "segment": t["segment"],
                              "user": t["text"], "agent": result["text"],
                              "finish_reason": result["finish_reason"],
                              "model_returned": result["model_returned"],
                              "system_fingerprint": result["system_fingerprint"]})
            rows.append({"run": run_idx, "seed": seed, "segment": t["segment"],
                         "turn": t["turn"], "user_text": t["text"],
                         "agent_reply": result["text"],
                         **{c: "" for c in CODING_COLUMNS}})
            print(f"  turn {t['turn']} done")

        record = {
            "schema_version": data["meta"]["schema_version"],
            "run": run_idx,
            "seed": seed,
            "model_requested": model,
            "temperature": temperature,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system_prompt": system_prompt,
            "prefilled_history": mats["prefilled_history"],
            "turns": turns_out,
        }
        (RAW_DIR / f"run_{run_idx:02d}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = OUT_DIR / "coding_sheet.csv"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # quick completeness check
    expected = len(seeds) * len(mats["user_turns"])
    empty = sum(1 for r in rows if not (r["agent_reply"] or "").strip())
    print(f"\nDone. {len(rows)}/{expected} replies saved, {empty} empty replies.")
    print(f"Transcripts: {RAW_DIR}\nCoding sheet: {sheet}")


if __name__ == "__main__":
    main()
