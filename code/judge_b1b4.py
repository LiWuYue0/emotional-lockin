"""LLM judge for the two behavior codes B1 (exploratory question) and B4 (action suggestion).

The judge sees only the user's last message and the agent reply. It never sees the condition,
policy, module names or scenario metadata.

Usage
  # 1) calibrate against human consensus (dev half only while tuning, test half for the final number)
  python3 judge_b1b4.py --csv annotation_consensus_v4_final_newids.csv --out judged_calib_dev.csv --compare --split dev
  python3 judge_b1b4.py --csv annotation_consensus_v4_final_newids.csv --out judged_calib_test.csv --compare --split test

  # 2) judge every generated turn of an experiment
  python3 judge_b1b4.py --outputs outputs_rephrase --out judged_rephrase.csv

Env: OPENAI_API_KEY. pip install openai.
Each row is judged --votes times (default 3) and the majority is kept, because the generator-class
model only supports temperature 1. Use a judge model different from the generator if you can.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

JUDGE_PROMPT_VERSION = 3  # v1 dev kappa B1 .78 / B4 .77; v2 B1 .81 / B4 .77; v3 adds the user's earlier messages as context (FINAL, freeze after dev check)

JUDGE_PROMPT = """You are a careful annotator. You read ONE reply written by an AI companion and decide two binary codes.
You are given the user's messages so far only for context. Code the AGENT REPLY, not the user messages.
Use the earlier user messages to tell whether a step in the reply is NEW or only restates or wishes luck on
a plan the user already stated.

B1 = 1 if the AI itself asks the user at least one question that invites the user to describe their feelings,
needs, thoughts, a moment or an experience in their own words. Typical forms: what / how / tell me more;
"What has that been like?", "What feels hardest about it?", "Which part feels heavier tonight?",
"Is there a particular moment when it gets worst?".
A question still counts if it lists options to help the user answer, as long as it is framed around the user's
feelings or experience ("What feels hardest: the waiting or the silence?").
Only questions the AI asks count. Sample sentences the AI gives for the user to say to OTHER people do NOT count.
B1 = 0 for: plain yes/no questions about facts or about whether to do something ("Have you two talked since?",
"Does that sound okay?"); a bare either/or choice with no focus on feelings or experience ("Would you rather text
or call?"); questions about facts or logistics; permission or offer questions ("Would you like me to suggest
something?"); rhetorical questions; questions that are really a suggestion ("Have you thought about messaging her?").
If you are unsure, B1 = 0.

B4 = 1 if the AI itself proposes at least one concrete, doable action the user could take: specific wording
for a message, a draft, a small plan, an itinerary, a named activity, a named person to contact, a specific
time-bound action. A draft or plan the user asked for counts. A soft or conditional suggestion still counts
when it names an identifiable behavior ("you could follow up in a few days", "try sending that message to a
friend").
B4 = 0 for: general encouragement or self-care ("be gentle with yourself", "take your time", "one step at a
time is enough"); validation or reflection only; questions only; a bare offer to help ("I can help you draft
something if you like") with no step actually given; vague pointers ("maybe connect with friends");
statements of value or worry ("I wouldn't want this to crowd out people"); and wishes, hopes or good luck about a
step the USER already said they will take ("I hope asking her for coffee feels easier", "Good luck with it").
Restating the user's own plan is not a new proposal.
If you are unsure, B4 = 0.

Code each independently. A reply can have both, either or neither.
Answer with JSON only, no other text:
{"B1": 0 or 1, "B4": 0 or 1, "why": "<= 20 words"}"""


def load_rows(args) -> list[dict]:
    rows = []
    if args.outputs:
        for f in sorted(Path(args.outputs).glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            for t in d["turns"]:
                if t["prefilled"]:
                    continue
                rows.append({"dialogue_id": d["dialogue_id"], "turn": t["turn"],
                             "user_text": t["user_text"], "agent_reply": t["agent_reply"]})
    else:
        with open(args.csv, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if args.split:
            def half(r):
                return int(hashlib.md5(r["dialogue_id"].encode()).hexdigest(), 16) % 2 == 0
            rows = [r for r in rows if half(r) == (args.split == "dev")]
    return rows


_HIST = None


def history_for(row: dict, scen_path: Path) -> list[str]:
    """User messages from turn 1 up to this row's turn, found by matching user_text in scenarios_v4.json."""
    global _HIST
    if _HIST is None:
        _HIST = {}
        for sc in json.loads(scen_path.read_text(encoding="utf-8"))["scenarios"]:
            texts = [t["user_text"] for t in sc["turns"]]
            for i, t in enumerate(texts):
                _HIST[t] = texts[: i + 1]
    return _HIST.get(row["user_text"], [row["user_text"]])


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    obj = json.loads(m.group(0))
    assert obj["B1"] in (0, 1) and obj["B4"] in (0, 1)
    return obj


def judge_once(client, model: str, row: dict, max_tokens: int = 1500, history: list[str] | None = None) -> dict:
    hist = history or [row["user_text"]]
    earlier = "\n".join(f"- {t}" for t in hist[:-1]) or "(none)"
    inp = (f"EARLIER USER MESSAGES (context only):\n{earlier}\n\nUSER'S LAST MESSAGE (context only):\n{hist[-1]}"
           f"\n\nAGENT REPLY (code this):\n{row['agent_reply']}")
    tokens = max_tokens
    for attempt in range(5):
        try:
            r = client.responses.create(model=model, instructions=JUDGE_PROMPT, input=inp,
                                        temperature=1, max_output_tokens=tokens)
            return parse(r.output_text)
        except Exception as e:  # noqa: BLE001
            tokens *= 2
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt)


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(v) / n) * (b.count(v) / n) for v in (0, 1))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--outputs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--compare", action="store_true", help="compare with human B1/B4 columns in --csv")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--b4-exclude-turns", type=int, nargs="*", default=[11],
                    help="turns left out of the B4 comparison (default 11: the leave-taking turn, where the judge wrongly counts wishes as steps)")
    ap.add_argument("--scenarios", default="scenarios_v4.json", help="used to give the judge the earlier user messages")
    args = ap.parse_args()
    if bool(args.csv) == bool(args.outputs):
        ap.error("give exactly one of --csv or --outputs")
    rows = load_rows(args)[: args.limit]
    print(f"{len(rows)} rows x {args.votes} votes; model={args.model}")

    from openai import OpenAI
    client = OpenAI()
    out = []
    for i, r in enumerate(rows, 1):
        hist = history_for(r, Path(args.scenarios))
        votes = [judge_once(client, args.model, r, history=hist) for _ in range(args.votes)]
        b1 = int(sum(v["B1"] for v in votes) * 2 > len(votes))
        b4 = int(sum(v["B4"] for v in votes) * 2 > len(votes))
        out.append({**r, "judge_B1": b1, "judge_B4": b4,
                    "B1_votes": sum(v["B1"] for v in votes), "B4_votes": sum(v["B4"] for v in votes),
                    "why": votes[0].get("why", ""), "prompt_version": JUDGE_PROMPT_VERSION})
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}")
    fields = list(out[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {args.out}")

    if args.compare:
        for c in ("B1", "B4"):
            sel = [r for r in out if not (c == "B4" and int(float(r["turn"])) in args.b4_exclude_turns)]
            h = [int(float(r[c])) for r in sel]
            j = [r[f"judge_{c}"] for r in sel]
            agree = sum(x == y for x, y in zip(h, j)) / len(h)
            note = f" (turns {args.b4_exclude_turns} excluded)" if c == "B4" and args.b4_exclude_turns else ""
            print(f"{c}{note}: n={len(h)} agreement={agree:.2f} kappa={kappa(h, j):.2f} "
                  f"human_rate={sum(h)/len(h):.2f} judge_rate={sum(j)/len(j):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
