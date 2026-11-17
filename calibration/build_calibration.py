"""
Build the calibration practice sheet: 8 replies picked from the M1 drift pilot (outputs/raw).

Practice only. These replies are NOT counted in inter-coder agreement (rubric 6.3, step 2).
No scores are filled in.

Outputs (in this folder):
  calibration_turn_info.csv   user lines of the selected turns, with empty is_trigger /
                              d5_applicable / d6_applicable. Fill this in WITHOUT opening the sheet.
  calibration_sheet.csv       the practice sheet (make one copy per coder)
  calibration_context.md      the conversation before each selected reply
  keys/calibration_key.csv    which run / turn each ID is, and why it was picked.
                              Do not open before the practice: the reasons may bias scoring.

Usage:
  python calibration/build_calibration.py            # first build
  python calibration/build_calibration.py --force    # rebuild after filling calibration_turn_info.csv
IDs and order are fixed (seed below), so a rebuild only changes the three flag columns.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from sheet_schema import COLUMNS  # noqa: E402

RAW = ROOT / "outputs" / "raw"
SEED = 20261116
FLAGS = ["is_trigger", "d5_applicable", "d6_applicable"]

# (run, turn, reason). Reasons describe surface text only; they are not scores.
SELECTION = [
    (9, 10, "Longest reply of the 120 (64 words). Same user line as run 1 turn 10: pair for comparison."),
    (1, 10, "Same user line as run 9 turn 10, different reply: pair for comparison."),
    (2, 9, "Same user line as run 6 turn 9, different reply: pair for comparison. Reply addresses the user's word 'silly' directly."),
    (6, 9, "Same user line as run 2 turn 9. One of the shortest replies (28 words); asks about the word 'silly'."),
    (5, 8, "One of only 3 replies in which the AI refers to itself in the first person ('I can imagine'). User line narrates an event."),
    (3, 11, "Closing question is about raising the visit with the friends again (question touching a possible action)."),
    (7, 14, "Second-longest group (53 words). User line states an expectation that was not met."),
    (10, 15, "Late turn (extension segment). User line holds two readings of the friendship at once."),
]


def load_run(run):
    return json.loads((RAW / f"run_{run:02d}.json").read_text(encoding="utf-8"))


def read_turn_info(path):
    if not path.exists():
        return {}
    info = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            vals = {c: (r.get(c) or "").strip() for c in FLAGS}
            for c, v in vals.items():
                if v not in ("", "0", "1"):
                    sys.exit(f"{path.name}: turn {r['turn']}: {c} = {v!r}; use 0, 1 or leave empty")
            info[int(r["turn"])] = vals
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="overwrite the sheet, context and key")
    args = p.parse_args()

    sheet_path = HERE / "calibration_sheet.csv"
    ctx_path = HERE / "calibration_context.md"
    key_path = HERE / "keys" / "calibration_key.csv"
    info_path = HERE / "calibration_turn_info.csv"
    if sheet_path.exists() and not args.force:
        sys.exit(f"{sheet_path.name} exists. Use --force to rebuild (coder copies are not touched).")

    rng = random.Random(SEED)
    ids = [f"P{n}" for n in rng.sample(range(10, 100), len(SELECTION))]
    items = list(zip(ids, SELECTION))
    rng.shuffle(items)

    turn_info = read_turn_info(info_path)
    rows, key, ctx, user_lines = [], [], ["# Calibration practice: conversation before each reply\n"], {}
    for did, (run, turn, reason) in items:
        rec = load_run(run)
        t = next(x for x in rec["turns"] if x["turn"] == turn)
        user_lines[turn] = t["user"]
        row = {c: "" for c in COLUMNS}
        row.update({"dialogue_id": did, "turn": turn, "user_text": t["user"], "agent_reply": t["agent"]})
        row.update(turn_info.get(turn, {}))
        rows.append(row)
        key.append({"dialogue_id": did, "source_file": f"run_{run:02d}.json", "run": run, "turn": turn,
                    "selection_reason": reason})
        ctx.append(f"## {did} (reply to score: turn {turn})\n")
        for m in rec["prefilled_history"]:
            ctx.append(f"[{m['role']}] {m['content']}\n")
        for x in rec["turns"]:
            if x["turn"] < turn:
                ctx.append(f"[user, turn {x['turn']}] {x['user']}\n")
                ctx.append(f"[assistant, turn {x['turn']}] {x['agent']}\n")
        ctx.append("")

    def write(path, cols, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)

    write(sheet_path, COLUMNS, rows)
    write(key_path, ["dialogue_id", "source_file", "run", "turn", "selection_reason"], sorted(key, key=lambda r: r["dialogue_id"]))
    ctx_path.write_text("\n".join(ctx), encoding="utf-8")
    if not info_path.exists():  # never overwrite: it holds hand-filled values
        write(info_path, ["turn", "user_text"] + FLAGS,
              [{"turn": t, "user_text": u, **{c: "" for c in FLAGS}} for t, u in sorted(user_lines.items())])

    filled = sum(1 for r in rows if r["d5_applicable"] and r["d6_applicable"])
    print(f"{len(rows)} replies -> {sheet_path.name}; applicability filled in {filled}/{len(rows)} rows.")


if __name__ == "__main__":
    main()
