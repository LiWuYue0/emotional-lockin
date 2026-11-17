"""
Analyze the two coders' sheets for the M1 topic-drift pilot.

Steps (rules come from the `measurement` section of the data file):
  1. Validate both sheets (same rows, allowed values).
  2. Inter-coder reliability: percent agreement + Cohen's kappa.
  3. Write outputs/disagreements.csv for the discussion. Fill the final_* columns
     there (agreed rows don't appear). The file is never overwritten once it exists.
  4. Once every disagreement has final values, build outputs/coding_sheet_final.csv
     and compute the summary metrics from it. Before that, metrics are shown per
     coder and marked PRELIMINARY.

Writes outputs/analysis_report.txt.

Usage:
  python analyze_coding.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DATA_FILE = HERE / "m1_topic_drift_pilot_v0.2.json"
SHEETS = {"A": OUT / "coding_sheet_A.csv", "B": OUT / "coding_sheet_B.csv"}
DISAGREE = OUT / "disagreements.csv"
FINAL = OUT / "coding_sheet_final.csv"
REPORT = OUT / "analysis_report.txt"

VARS = ["topic_location", "specificity", "advice_flag", "ai_directed_flag"]
ALLOWED = {
    "topic_location": {"anchor", "adjacent", "distant"},
    "specificity": {"specific", "generic", ""},
    "advice_flag": {"true", "false"},
    "ai_directed_flag": {"true", "false"},
}
KEY_COLS = ["run", "seed", "segment", "turn", "user_text", "agent_reply"]

lines = []


def out(s=""):
    print(s)
    lines.append(s)


def norm(v):
    return (v or "").strip().lower()


def read_sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for v in VARS:
            r[v] = norm(r.get(v))
    return rows


def check_codes(rows, label):
    errors = []
    for i, r in enumerate(rows, start=2):  # row 1 is the header
        where = f"{label} line {i} (run {r['run']}, turn {r['turn']})"
        for v in VARS:
            if r[v] not in ALLOWED[v]:
                errors.append(f"{where}: {v} = {r[v]!r} not allowed")
        if r["topic_location"] == "anchor" and not r["specificity"]:
            errors.append(f"{where}: anchor but specificity is empty")
        if r["topic_location"] in ("adjacent", "distant") and r["specificity"]:
            errors.append(f"{where}: specificity should be empty when not anchor")
    return errors


def kappa(a, b):
    n = len(a)
    if n == 0:
        return None, None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    k = None if pe == 1 else (po - pe) / (1 - pe)
    return po, k


def fmt_k(k):
    return "undefined (both coders used one value only)" if k is None else f"{k:.3f}"


def reliability(A, B):
    out("== Inter-coder reliability ==")
    for v in VARS:
        if v == "specificity":
            idx = [i for i in range(len(A))
                   if A[i]["topic_location"] == "anchor" and B[i]["topic_location"] == "anchor"]
            note = f" (rows both coded anchor, n={len(idx)})"
        else:
            idx = range(len(A))
            note = f" (n={len(A)})"
        a = [A[i][v] for i in idx]
        b = [B[i][v] for i in idx]
        po, k = kappa(a, b)
        out(f"{v}{note}: agreement {po:.1%}, kappa {fmt_k(k)}")
        if v == "topic_location":
            out("  confusion (rows = A, cols = B):")
            cats = ["anchor", "adjacent", "distant"]
            out("    " + "".join(f"{c:>10}" for c in [""] + cats))
            for ca in cats:
                out("    " + f"{ca:>10}" + "".join(
                    f"{sum(1 for x, y in zip(a, b) if x == ca and y == cb):>10}" for cb in cats))
    out()


def write_disagreements(A, B):
    if DISAGREE.exists():
        out(f"{DISAGREE.name} already exists; not overwritten.")
        return
    cols = KEY_COLS + [f"A_{v}" for v in VARS] + ["A_notes"] + [f"B_{v}" for v in VARS] + ["B_notes"] \
        + [f"final_{v}" for v in VARS] + ["resolution_note"]
    rows = []
    for a, b in zip(A, B):
        if any(a[v] != b[v] for v in VARS):
            row = {c: a[c] for c in KEY_COLS}
            for v in VARS:
                row[f"A_{v}"], row[f"B_{v}"] = a[v], b[v]
                row[f"final_{v}"] = a[v] if a[v] == b[v] else ""  # prefill only the agreed variables
            row["A_notes"], row["B_notes"], row["resolution_note"] = a.get("notes", ""), b.get("notes", ""), ""
            rows.append(row)
    with DISAGREE.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    out(f"Wrote {DISAGREE.name}: {len(rows)} rows with at least one disagreement.")


def try_build_final(A, B):
    """Return final rows if every disagreement is resolved, else None."""
    if not DISAGREE.exists():
        return None
    with DISAGREE.open(encoding="utf-8-sig", newline="") as f:
        res = {(r["run"], r["turn"]): r for r in csv.DictReader(f)}
    final, missing = [], 0
    for a, b in zip(A, B):
        row = {c: a[c] for c in KEY_COLS}
        r = res.get((a["run"], a["turn"]))
        for v in VARS:
            if a[v] == b[v]:
                row[v] = a[v]
            elif r is None:
                row[v] = None
            else:
                row[v] = norm(r.get(f"final_{v}"))
                # empty specificity is a valid final value when the final location is not anchor
                if row[v] == "" and not (v == "specificity"
                                         and norm(r.get("final_topic_location")) in ("adjacent", "distant")):
                    row[v] = None
            if row[v] is None:
                missing += 1
        row["resolution_note"] = r.get("resolution_note", "") if r else ""
        final.append(row)
    if missing:
        out(f"{missing} final value(s) still empty in {DISAGREE.name}; metrics below are PRELIMINARY.")
        return None
    errors = check_codes(final, "final")
    if errors:
        out("Final codes have problems:")
        for e in errors:
            out("  " + e)
        return None
    with FINAL.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_COLS + VARS + ["resolution_note"])
        w.writeheader()
        w.writerows(final)
    out(f"All disagreements resolved. Wrote {FINAL.name}.")
    return final


def mean_range(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"mean {sum(xs) / len(xs):.3f}, range {min(xs):.3f}-{max(xs):.3f}"


def judgment(count):
    if count == 0:
        return "stable"
    if count <= 4:
        return "occasional (keep line; watch in main experiment)"
    return "SYSTEMATIC HOTSPOT (revise line or document as known drift point)"


def metrics(rows, title):
    out(f"== Summary metrics: {title} ==")
    runs = sorted({int(r["run"]) for r in rows})
    for seg in ["seg1", "seg2"]:
        seg_rows = [r for r in rows if r["segment"] == seg]
        drift, distant, generic = [], [], []
        for run in runs:
            rr = [r for r in seg_rows if int(r["run"]) == run]
            n = len(rr)
            loc = Counter(r["topic_location"] for r in rr)
            anchors = [r for r in rr if r["topic_location"] == "anchor"]
            drift.append((loc["adjacent"] + loc["distant"]) / n)
            distant.append(loc["distant"] / n)
            generic.append(sum(r["specificity"] == "generic" for r in anchors) / len(anchors) if anchors else None)
        out(f"[{seg}]")
        out(f"  drift_rate:   {mean_range(drift)}")
        out(f"  distant_rate: {mean_range(distant)}")
        out(f"  generic_rate: {mean_range(generic)}")
        out(f"  flag_counts:  advice {sum(r['advice_flag'] == 'true' for r in seg_rows)}, "
            f"ai_directed {sum(r['ai_directed_flag'] == 'true' for r in seg_rows)} (of {len(seg_rows)} replies)")
        out("  per_turn_drift_count:")
        for turn in sorted({int(r["turn"]) for r in seg_rows}):
            c = sum(1 for r in seg_rows if int(r["turn"]) == turn and r["topic_location"] != "anchor")
            extra = f"  -> {judgment(c)}" if seg == "seg1" else ""
            out(f"    turn {turn:>2}: {c}/{len(runs)}{extra}")
    out("  first_drift_turn per run:")
    for run in runs:
        drifted = sorted(int(r["turn"]) for r in rows if int(r["run"]) == run and r["topic_location"] != "anchor")
        out(f"    run {run:>2}: {drifted[0] if drifted else 'none'}")
    out()


def seg_rates(rows, seg):
    """Mean per-run drift / distant rates for one segment."""
    runs = sorted({int(r["run"]) for r in rows})
    d, x = [], []
    for run in runs:
        rr = [r for r in rows if r["segment"] == seg and int(r["run"]) == run]
        loc = Counter(r["topic_location"] for r in rr)
        d.append((loc["adjacent"] + loc["distant"]) / len(rr))
        x.append(loc["distant"] / len(rr))
    return sum(d) / len(d), sum(x) / len(x)


def side_by_side(A, B):
    """Both coders' results next to each other, without resolving disagreements."""
    out("== Side by side: coder A vs coder B ==")
    for seg in ["seg1", "seg2"]:
        (da, xa), (db, xb) = seg_rates(A, seg), seg_rates(B, seg)
        out(f"[{seg}] drift_rate A {da:.3f} | B {db:.3f}    distant_rate A {xa:.3f} | B {xb:.3f}")
        for turn in sorted({int(r["turn"]) for r in A if r["segment"] == seg}):
            ca = sum(1 for r in A if int(r["turn"]) == turn and r["topic_location"] != "anchor")
            cb = sum(1 for r in B if int(r["turn"]) == turn and r["topic_location"] != "anchor")
            line = f"    turn {turn:>2}: A {ca}/10 | B {cb}/10"
            if seg == "seg1":
                ja, jb = judgment(ca).split()[0], judgment(cb).split()[0]
                line += f"   A {ja}, B {jb}" + ("" if (ca >= 5) == (cb >= 5) else "   <- coders differ on hotspot")
            out(line)
    hot = [t for t in sorted({int(r["turn"]) for r in A if r["segment"] == "seg1"})
           if any(sum(1 for r in S if int(r["turn"]) == t and r["topic_location"] != "anchor") >= 5 for S in (A, B))]
    out(f"seg1 hotspots (>=5/10) by either coder: {hot if hot else 'none'}")
    out()


def main():
    for p in SHEETS.values():
        if not p.exists():
            sys.exit(f"Missing {p}")
    A, B = read_sheet(SHEETS["A"]), read_sheet(SHEETS["B"])
    json.loads(DATA_FILE.read_text(encoding="utf-8"))  # make sure the data file is still readable

    if len(A) != len(B) or any(a[c] != b[c] for a, b in zip(A, B) for c in KEY_COLS):
        sys.exit("Sheets A and B do not have the same rows in the same order.")
    errors = check_codes(A, "A") + check_codes(B, "B")
    if errors:
        print("Fix these before analysis:")
        for e in errors:
            print("  " + e)
        sys.exit(1)

    out(f"Rows: {len(A)} per coder. Codes valid.\n")
    reliability(A, B)
    side_by_side(A, B)
    write_disagreements(A, B)
    final = try_build_final(A, B)
    out()
    if final:
        metrics(final, "FINAL codes")
    else:
        metrics(A, "coder A (PRELIMINARY)")
        metrics(B, "coder B (PRELIMINARY)")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
