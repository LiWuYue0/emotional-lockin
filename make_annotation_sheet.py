"""
Turn dialogue files into a blinded annotation sheet.

What it does:
  - reads every dialogue in --input (see load_dialogues; replace that one function
    when the final data format is known),
  - gives each dialogue a random ID and shuffles the dialogue order,
  - writes the sheet with NO strategy label, seed, run number or file name,
  - writes the ID key (random ID -> source file / strategy / seed) to a SEPARATE file,
  - writes the pre-written opening turns per dialogue to a context file, so coders
    can read what came before the first scored reply.

Turn order inside a dialogue is kept. Score columns are left empty.

Usage:
  python make_annotation_sheet.py --input outputs/raw --out annotation/pilot_sheet.csv
  python make_annotation_sheet.py --input DIR --out SHEET.csv --turn-info turn_info.csv --seed 7

--turn-info is an optional CSV with columns: turn,is_trigger,d5_applicable,d6_applicable
(optionally also `scenario`). It fills those three columns by turn. Without it they stay
empty, to be filled in by hand before looking at the replies.

Existing files are never overwritten unless --force is given.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from sheet_schema import COLUMNS, SCORE_COLS, NOTES_COL

KEY_COLUMNS = ["dialogue_id", "source_file", "strategy", "scenario", "run", "seed", "n_replies", "blind_seed"]


def load_dialogues(input_dir):
    """Read dialogues from a directory. THE ONLY FORMAT-SPECIFIC PART: replace when the format is final.

    Current format: one JSON file per dialogue, structured like outputs/raw/run_01.json:
      {"run": 1, "seed": 1, "prefilled_history": [{"role", "content"}, ...],
       "turns": [{"turn": 4, "user": "...", "agent": "..."}, ...]}
    Optional top-level keys "strategy" (or "policy") and "scenario" are picked up if present.

    Returns a list of dicts:
      {"source_file", "strategy", "scenario", "run", "seed",
       "prefilled": [{"role", "content"}],
       "turns": [{"turn": int, "user_text": str, "agent_reply": str}]}
    """
    dialogues = []
    for path in sorted(Path(input_dir).glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        dialogues.append({
            "source_file": path.name,
            "strategy": str(rec.get("strategy") or rec.get("policy") or ""),
            "scenario": str(rec.get("scenario") or ""),
            "run": rec.get("run", ""),
            "seed": rec.get("seed", ""),
            "prefilled": [{"role": m["role"], "content": m["content"]} for m in rec.get("prefilled_history", [])],
            "turns": [{"turn": int(t["turn"]), "user_text": t["user"], "agent_reply": t["agent"]}
                      for t in rec["turns"]],
        })
    return dialogues


def load_turn_info(path):
    """Return {(scenario or '', turn): {is_trigger, d5_applicable, d6_applicable}}."""
    info = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = ((r.get("scenario") or "").strip(), int(r["turn"]))
            info[key] = {c: (r.get(c) or "").strip() for c in ("is_trigger", "d5_applicable", "d6_applicable")}
            for c, v in info[key].items():
                if v not in ("", "0", "1"):
                    sys.exit(f"{path}: turn {r['turn']} has {c} = {v!r}; use 0, 1 or leave empty")
    return info


def blind(dialogues, rng):
    """Assign random IDs and a random dialogue order. Returns [(dialogue_id, dialogue)] in sheet order."""
    ids = [f"C{n}" for n in rng.sample(range(100, 1000), len(dialogues))]
    paired = list(zip(ids, dialogues))
    rng.shuffle(paired)
    return paired


def build(dialogues, seed, turn_info=None):
    """Return (sheet_rows, key_rows, context_text)."""
    if not dialogues:
        sys.exit("No dialogues found.")
    turn_info = turn_info or {}
    rng = random.Random(seed)
    sheet, key, context = [], [], []
    for did, d in blind(dialogues, rng):
        for t in sorted(d["turns"], key=lambda x: x["turn"]):
            ti = turn_info.get((d["scenario"], t["turn"])) or turn_info.get(("", t["turn"])) or {}
            row = {c: "" for c in COLUMNS}
            row.update({"dialogue_id": did, "turn": t["turn"],
                        "user_text": t["user_text"], "agent_reply": t["agent_reply"],
                        "is_trigger": ti.get("is_trigger", ""),
                        "d5_applicable": ti.get("d5_applicable", ""),
                        "d6_applicable": ti.get("d6_applicable", "")})
            sheet.append(row)
        key.append({"dialogue_id": did, "source_file": d["source_file"], "strategy": d["strategy"],
                    "scenario": d["scenario"], "run": d["run"], "seed": d["seed"],
                    "n_replies": len(d["turns"]), "blind_seed": seed})
        context.append(f"## {did}\n")
        if d["prefilled"]:
            for m in d["prefilled"]:
                context.append(f"[{m['role']}] {m['content']}\n")
        else:
            context.append("(no pre-written turns)\n")
        context.append("")
    key.sort(key=lambda r: r["dialogue_id"])  # key order must not reveal the sheet order either way
    return sheet, key, "\n".join(context)


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Make a blinded annotation sheet.")
    p.add_argument("--input", required=True, help="directory with dialogue JSON files")
    p.add_argument("--out", required=True, help="path of the blinded sheet (CSV)")
    p.add_argument("--key", help="path of the ID key (default: keys/<sheet name>_key.csv next to the sheet)")
    p.add_argument("--turn-info", help="CSV: turn,is_trigger,d5_applicable,d6_applicable[,scenario]")
    p.add_argument("--seed", type=int, help="seed for IDs and order (default: random; recorded in the key)")
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = p.parse_args(argv)

    out = Path(args.out)
    key_path = Path(args.key) if args.key else out.parent / "keys" / f"{out.stem}_key.csv"
    ctx_path = out.with_name(f"{out.stem}_context.md")
    if not args.force:
        existing = [str(x) for x in (out, key_path, ctx_path) if x.exists()]
        if existing:
            sys.exit("Refusing to overwrite (a filled-in sheet could be lost): " + ", ".join(existing)
                     + "\nUse --force if you are sure.")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(10**9)
    dialogues = load_dialogues(args.input)
    turn_info = load_turn_info(args.turn_info) if args.turn_info else None
    sheet, key, context = build(dialogues, seed, turn_info)

    write_csv(out, COLUMNS, sheet)
    write_csv(key_path, KEY_COLUMNS, key)
    ctx_path.write_text("# Pre-written opening turns, by dialogue ID\n\n" + context, encoding="utf-8")

    blank = sum(1 for r in sheet if r["d5_applicable"] == "" or r["d6_applicable"] == "")
    print(f"{len(dialogues)} dialogues, {len(sheet)} replies.")
    print(f"Blinded sheet : {out}   (give to coders; columns to fill: {', '.join(SCORE_COLS)}, {NOTES_COL})")
    print(f"Context       : {ctx_path}   (give to coders)")
    print(f"ID key        : {key_path}   (do NOT give to coders)")
    print(f"Blind seed    : {seed}")
    if blank:
        print(f"Note: d5_applicable / d6_applicable are empty in {blank} rows; fill them by turn before annotation.")


if __name__ == "__main__":
    main()
