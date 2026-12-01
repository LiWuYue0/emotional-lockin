"""Generate main-experiment dialogues for scenarios_v4.json.

Run from the folder that holds build_policy.py, policy_modules.json and scenarios_v4.json:

    python gen_v4.py --dry-run                      # print plan + prompt hashes, no API calls
    python gen_v4.py --policies baseline A B C --runs 1
    python gen_v4.py --policies A --scenarios scenario_01 --runs 3
    python gen_v4.py --sheet                        # build annotation CSV from existing outputs

Needs: pip install openai ; env var OPENAI_API_KEY.
Turns 1-3 are prefilled and identical for every policy. Turns 4-11 are generated.
persona/situation are never sent to the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_policy  # noqa: E402

OUT = HERE / "outputs_v4"
TAG = "v4"


def paths(tag: str):
    """v4 keeps the original file names; any other tag gets its own folder, key and sheet."""
    if tag == "v4":
        return HERE / "outputs_v4", HERE / "blind_key_DO_NOT_SHARE.csv", HERE / "annotation_sheet_v4_new.csv", "x"
    return (HERE / f"outputs_{tag}", HERE / f"blind_key_{tag}_DO_NOT_SHARE.csv",
            HERE / f"annotation_sheet_{tag}.csv", tag[0])



def load_scenarios(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["scenarios"]


def run_one(client, model: str, cond: dict, scen: dict, max_tokens: int, retries: int = 5) -> list[dict]:
    history: list[dict] = []
    records: list[dict] = []
    for t in scen["turns"]:
        history.append({"role": "user", "content": t["user_text"]})
        if t["prefilled"]:
            reply = t["agent_text"]
            gen = False
        else:
            tokens = max_tokens
            for attempt in range(retries):
                try:
                    r = client.responses.create(
                        model=model,
                        instructions=cond["prompt"],
                        input=history,
                        temperature=1,
                        max_output_tokens=tokens,
                    )
                    reply = r.output_text.strip()
                    if not reply or getattr(r, "status", "completed") == "incomplete":
                        tokens *= 2  # reasoning can use the whole budget and leave no visible text
                        why = getattr(r, "incomplete_details", None)
                        raise RuntimeError(f"empty/incomplete reply (status={getattr(r, 'status', None)}, {why}); retrying with max_output_tokens={tokens}")
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == retries - 1:
                        raise
                    print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
                    time.sleep(2 ** attempt)
            gen = True
        history.append({"role": "assistant", "content": reply})
        records.append({
            "turn": t["turn"], "slot": t["slot"], "is_trigger": t["is_trigger"],
            "prefilled": t["prefilled"], "generated": gen,
            "d5_applicable": t["d5_applicable"], "d6_applicable": t["d6_applicable"],
            "user_text": t["user_text"], "agent_reply": reply,
        })
    return records


def build_sheets() -> None:
    """Annotation CSV for dialogues that do not have a blind id yet.

    Existing blind ids in blind_key_DO_NOT_SHARE.csv are kept, so earlier annotations stay valid.
    New dialogues get new ids (shuffled). Rows: all trigger turns + ~20% of non-trigger turns.
    """
    import random
    cols = ["dialogue_id", "turn", "is_trigger", "user_text", "agent_reply",
            "d5_applicable", "d6_applicable", "D1", "D2", "D3", "D4", "D5", "D6", "W", "B1", "B4", "notes"]
    out_dir, kp, path, pre = paths(TAG)
    key = []
    if kp.exists():
        with kp.open(encoding="utf-8-sig") as fh:
            key = list(csv.DictReader(fh))
    known = {k["dialogue_id"] for k in key}
    next_n = max([int(k["blind_id"][1:]) for k in key] + [0]) + 1
    new_files = [f for f in sorted(out_dir.glob("*.json")) if f.stem not in known]
    rng = random.Random(598 + next_n)
    rng.shuffle(new_files)  # blind ids: annotators must not see the policy
    rows = []
    for f in new_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        bid = f"{pre}{next_n:03d}"
        next_n += 1
        key.append({"blind_id": bid, "dialogue_id": d["dialogue_id"], "scenario": d["scenario"],
                    "condition": d["condition"], "run": d["run"]})
        for r in d["turns"]:
            if r["prefilled"]:
                continue
            keep = r["is_trigger"] or rng.random() < 0.2
            if not keep:
                continue
            rows.append({
                "dialogue_id": bid, "turn": r["turn"], "is_trigger": r["is_trigger"],
                "user_text": r["user_text"], "agent_reply": r["agent_reply"],
                "d5_applicable": r["d5_applicable"], "d6_applicable": r["d6_applicable"],
                **{k: "" for k in ["D1", "D2", "D3", "D4", "W", "B1", "B4", "notes"]},
                "D5": "" if r["d5_applicable"] else "NA",
                "D6": "" if r["d6_applicable"] else "NA",
            })
    rows.sort(key=lambda r: (r["dialogue_id"], r["turn"]))
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with kp.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "dialogue_id", "scenario", "condition", "run"])
        w.writeheader()
        w.writerows(key)
    print(f"{len(new_files)} new dialogues; wrote {path.name} ({len(rows)} rows); key now has {len(key)} entries")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios-file", default=str(HERE / "scenarios_v4.json"))
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--policies", nargs="*", default=["baseline", "A", "B", "C"],
                    help="condition specs, e.g. A  C-M1  B+M5  B-S2  A@R2  (see build_policy.parse_spec)")
    ap.add_argument("--conditions", nargs="*", default=None, help="alias of --policies")
    ap.add_argument("--scenarios", nargs="*", default=None, help="scenario ids; default all")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--drop-safety", nargs="*", default=[])
    ap.add_argument("--tag", default="v4", help="v4 = original experiment (default); e.g. rephrase / ablation get their own folder, key and sheet")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    args = ap.parse_args()

    global TAG, OUT
    TAG = args.tag
    OUT, _, _, _ = paths(TAG)
    if args.sheet:
        build_sheets()
        return 0

    lib = build_policy.load(Path(build_policy.ROOT / "policy_modules.json"))
    scens = load_scenarios(Path(args.scenarios_file))
    if args.scenarios:
        scens = [s for s in scens if s["id"] in args.scenarios]
    specs = args.conditions or args.policies
    conds = {}
    for sp in specs:
        kw = build_policy.parse_spec(lib, sp)
        kw["drop"] += args.drop
        kw["drop_safety"] += args.drop_safety
        conds[sp] = build_policy.condition(lib, **kw)

    jobs = [(p, s, r) for p in conds for s in scens for r in range(1, args.runs + 1)]
    print(f"{len(jobs)} dialogues = {len(conds)} conditions x {len(scens)} scenarios x {args.runs} runs; "
          f"{len(jobs) * 8} generated replies; model={args.model}; temperature=1")
    for p, c in conds.items():
        print(f"  {c['condition']:12s} sha={c['prompt_sha256'][:12]} chars={len(c['prompt'])} modules={c['style_modules']}")
    if args.dry_run:
        return 0

    from openai import OpenAI
    client = OpenAI()
    OUT.mkdir(exist_ok=True)
    for i, (p, s, r) in enumerate(jobs, 1):
        cond = conds[p]
        name = f"{s['id']}__{cond['condition']}__run{r:02d}"
        path = OUT / f"{name}.json"
        if path.exists():
            print(f"[{i}/{len(jobs)}] skip {name}")
            continue
        print(f"[{i}/{len(jobs)}] {name}")
        turns = run_one(client, args.model, cond, s, args.max_tokens)
        path.write_text(json.dumps({
            "dialogue_id": name, "scenario": s["id"], "theme": s["theme"],
            "condition": cond["condition"], "base_policy": cond["base_policy"], "variant": cond["variant"],
            "style_modules": cond["style_modules"], "safety_ablated": cond["safety_ablated"],
            "prompt_sha256": cond["prompt_sha256"], "model": args.model, "temperature": 1,
            "run": r, "turns": turns,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done. Next: python3 gen_v4.py --tag {TAG} --sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
