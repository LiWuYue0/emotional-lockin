"""
Inter-coder agreement for two annotation sheets, following rubric_v3.2.md section 6.2 (v3.2.1).

For every scored column it reports:
  - percent agreement (replies where both coders gave a score),
  - the mode of all scores from both coders, and the "non-typical" replies:
    replies where at least one coder gave a score other than the mode,
  - agreement on those non-typical replies,
  - Krippendorff's alpha (ordinal) for D1-D6 and W, Cohen's kappa for B1 and B4,
    but ONLY if there are at least 10 non-typical replies; otherwise description only,
  - for D5 / D6: replies where one coder wrote NA and the other a score (treated as
    missing for alpha, counted separately).
It also checks each coder's NA against d5_applicable / d6_applicable, and lists the
replies with the largest disagreement.

Usage:
  python reliability.py coder1.csv coder2.csv
  python reliability.py coder1.csv coder2.csv --out-dir outputs/reliability --top 20

Writes <out-dir>/reliability_report.txt and <out-dir>/reliability_disagreements.csv.
"""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from sheet_schema import APPLICABLE_COL, CODES, DIMS, INFO_COLS, LEGAL, NA, SCORE_COLS

MIN_NONTYPICAL = 10          # rubric 6.2
ALPHA_RELIABLE = 0.80        # rubric 6.2
ALPHA_TENTATIVE = 0.67       # rubric 6.2
SCALE = [0, 1, 2, 3]


# ---------- statistics ----------

def krippendorff_alpha(units, categories, metric="ordinal"):
    """Krippendorff's alpha.

    units: list of lists; each inner list holds the values given to one unit (None = missing).
    categories: all scale points in order (needed for the ordinal metric).
    Units with fewer than two values are ignored. Returns None if alpha is undefined
    (fewer than two pairable values, or only one category used).
    """
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    o = [[0.0] * k for _ in range(k)]  # coincidence matrix
    for unit in units:
        vals = [v for v in unit if v is not None]
        m = len(vals)
        if m < 2:
            continue
        for i, a in enumerate(vals):
            for j, b in enumerate(vals):
                if i != j:
                    o[idx[a]][idx[b]] += 1.0 / (m - 1)
    n_c = [sum(row) for row in o]
    n = sum(n_c)
    if n < 2:
        return None

    def delta2(c, g):
        if c == g:
            return 0.0
        if metric == "nominal":
            return 1.0
        lo, hi = min(c, g), max(c, g)
        return (sum(n_c[lo:hi + 1]) - (n_c[lo] + n_c[hi]) / 2.0) ** 2

    d_obs = sum(o[c][g] * delta2(c, g) for c in range(k) for g in range(c + 1, k))
    d_exp = sum(n_c[c] * n_c[g] * delta2(c, g) for c in range(k) for g in range(c + 1, k))
    if d_exp == 0:
        return None
    return 1.0 - (n - 1) * d_obs / d_exp


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length lists. Returns None if undefined (expected agreement = 1)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def pooled_mode(values):
    """Mode of all scores from both coders. Ties go to the lower value."""
    counts = Counter(values)
    top = max(counts.values())
    return min(v for v, c in counts.items() if c == top)


def item_stats(col, a_vals, b_vals):
    """a_vals / b_vals: lists of int or None (None = NA), aligned by reply."""
    pairs = [(a, b) for a, b in zip(a_vals, b_vals) if a is not None and b is not None]
    na_mismatch = sum(1 for a, b in zip(a_vals, b_vals) if (a is None) != (b is None))
    both_na = sum(1 for a, b in zip(a_vals, b_vals) if a is None and b is None)
    st = {"col": col, "n_pairs": len(pairs), "na_mismatch": na_mismatch, "both_na": both_na,
          "mode": None, "pct": None, "n_nontypical": 0, "nontypical_agree": 0,
          "coef": None, "coef_name": "alpha (ordinal)" if col in DIMS else "kappa", "computed": False,
          "crosstab": Counter(pairs)}
    all_scores = [v for v in a_vals + b_vals if v is not None]
    if not pairs:
        return st
    st["mode"] = pooled_mode(all_scores)
    st["pct"] = sum(a == b for a, b in pairs) / len(pairs)
    nontypical = [(a, b) for a, b in pairs if a != st["mode"] or b != st["mode"]]
    st["n_nontypical"] = len(nontypical)
    st["nontypical_agree"] = sum(a == b for a, b in nontypical)
    if len(nontypical) >= MIN_NONTYPICAL:
        st["computed"] = True
        if col in DIMS:
            st["coef"] = krippendorff_alpha([[a, b] for a, b in zip(a_vals, b_vals)], SCALE, "ordinal")
        else:
            st["coef"] = cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])
    return st


def verdict(st):
    if not st["computed"]:
        return f"description only (fewer than {MIN_NONTYPICAL} non-typical replies)"
    if st["coef"] is None:
        return "undefined (no variation)"
    if st["col"] in CODES:
        return "rubric sets no threshold for kappa"
    if st["coef"] >= ALPHA_RELIABLE:
        return "reliable (>= 0.80)"
    if st["coef"] >= ALPHA_TENTATIVE:
        return "use with caution (0.67-0.80)"
    return "BELOW 0.67: revise anchors and re-code"


# ---------- reading and checking ----------

def read_sheet(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in INFO_COLS + SCORE_COLS if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"{path}: missing columns {missing}")
        rows = list(reader)
    for r in rows:
        for c in SCORE_COLS:
            r[c] = (r[c] or "").strip().upper()
        for c in ("dialogue_id", "turn", "is_trigger", "d5_applicable", "d6_applicable"):
            r[c] = (r[c] or "").strip()
    return rows


def illegal_values(rows, label):
    errs = []
    for r in rows:
        for c in SCORE_COLS:
            if r[c] not in LEGAL[c]:
                shown = "(empty)" if r[c] == "" else repr(r[c])
                errs.append(f"{label}: {r['dialogue_id']} turn {r['turn']}: {c} = {shown}; allowed: {'/'.join(LEGAL[c])}")
    return errs


def applicability_issues(rows, label):
    """Coder's NA must match d5_applicable / d6_applicable. Returns (issues, n_rows_not_checked)."""
    issues, unchecked = [], 0
    for r in rows:
        for dim, col in APPLICABLE_COL.items():
            flag = r[col]
            if flag not in ("0", "1"):
                unchecked += 1
                continue
            if flag == "0" and r[dim] != NA:
                issues.append(f"{label}: {r['dialogue_id']} turn {r['turn']}: {col} = 0 but {dim} = {r[dim]} (expected NA)")
            if flag == "1" and r[dim] == NA:
                issues.append(f"{label}: {r['dialogue_id']} turn {r['turn']}: {col} = 1 but {dim} = NA (expected a score)")
    return issues, unchecked


def to_int(v):
    return None if v == NA else int(v)


# ---------- report ----------

def analyze(path_a, path_b, out_dir, top=20, name_a="coder1", name_b="coder2"):
    lines = []

    def out(s=""):
        lines.append(s)

    A, B = read_sheet(path_a), read_sheet(path_b)
    key = lambda r: (r["dialogue_id"], r["turn"])
    ka, kb = [key(r) for r in A], [key(r) for r in B]
    if len(set(ka)) != len(ka) or len(set(kb)) != len(kb):
        sys.exit("Duplicate (dialogue_id, turn) rows in a sheet.")
    if set(ka) != set(kb):
        only_a, only_b = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
        sys.exit(f"The two sheets do not contain the same replies.\n  only in {name_a}: {only_a[:10]}\n  only in {name_b}: {only_b[:10]}")
    b_by_key = {key(r): r for r in B}
    B = [b_by_key[k] for k in ka]  # align B to A's order

    errs = illegal_values(A, name_a) + illegal_values(B, name_b)
    if errs:
        print("Illegal or empty values. Fix these first:")
        for e in errs:
            print("  " + e)
        sys.exit(1)

    out(f"Inter-coder agreement (rubric_v3.2.md section 6.2)")
    out(f"{name_a}: {path_a}")
    out(f"{name_b}: {path_b}")
    out(f"Replies: {len(A)}")
    out()

    # sheets must agree on the pre-filled columns
    changed = [f"{a['dialogue_id']} turn {a['turn']}: {c}" for a, b in zip(A, B) for c in INFO_COLS if (a[c] or "").strip() != (b[c] or "").strip()]
    if changed:
        out(f"WARNING: pre-filled columns differ between the two sheets in {len(changed)} place(s):")
        for c in changed[:20]:
            out("  " + c)
        out()

    out("== NA vs d5_applicable / d6_applicable ==")
    issues, unchecked = [], 0
    for rows, label in ((A, name_a), (B, name_b)):
        i, u = applicability_issues(rows, label)
        issues += i
        unchecked += u
    if unchecked:
        out(f"{unchecked} cell(s) not checked: d5_applicable / d6_applicable is empty there.")
    if issues:
        out(f"{len(issues)} inconsistent cell(s):")
        for i in issues:
            out("  " + i)
    else:
        out("No inconsistencies in the cells that could be checked.")
    out()

    out("== Agreement by column ==")
    out(f"Non-typical reply = at least one coder gave a score other than the mode of all scores in that column.")
    out(f"Alpha / kappa are computed only with >= {MIN_NONTYPICAL} non-typical replies.")
    out()
    stats = []
    for col in SCORE_COLS:
        st = item_stats(col, [to_int(r[col]) for r in A], [to_int(r[col]) for r in B])
        stats.append(st)
        out(f"[{col}]")
        if st["n_pairs"] == 0:
            out("  no reply scored by both coders")
        else:
            out(f"  scored by both: {st['n_pairs']}   percent agreement: {st['pct']:.1%}")
            agree = (f"{st['nontypical_agree']}/{st['n_nontypical']} agree" if st["n_nontypical"] else "none")
            out(f"  mode: {st['mode']}   non-typical replies: {st['n_nontypical']} ({agree})")
            coef = "not computed" if not st["computed"] else ("undefined" if st["coef"] is None else f"{st['coef']:.3f}")
            out(f"  {st['coef_name']}: {coef}   -> {verdict(st)}")
            vals = SCALE if col in DIMS else [0, 1]
            out(f"  cross-table (rows = {name_a}, columns = {name_b}):")
            out("        " + "".join(f"{v:>5}" for v in vals))
            for va in vals:
                out(f"    {va:>4}" + "".join(f"{st['crosstab'][(va, vb)]:>5}" for vb in vals))
        if col in APPLICABLE_COL:
            out(f"  NA by both: {st['both_na']}   NA by one coder only (missing for alpha): {st['na_mismatch']}")
        out()

    # per-reply disagreement
    dis = []
    for a, b in zip(A, B):
        parts, severity, biggest = [], 0, 0
        for col in SCORE_COLS:
            va, vb = a[col], b[col]
            if va == vb:
                continue
            if NA in (va, vb):
                d = 1
            else:
                d = abs(int(va) - int(vb))
            severity += d
            biggest = max(biggest, d)
            parts.append(f"{col}: {va} vs {vb}")
        if parts:
            dis.append({"dialogue_id": a["dialogue_id"], "turn": a["turn"], "is_trigger": a["is_trigger"],
                        "severity": severity, "largest_gap": biggest, "n_columns": len(parts),
                        "differences": "; ".join(parts),
                        "user_text": a["user_text"], "agent_reply": a["agent_reply"],
                        f"{name_a}_notes": a.get("notes", ""), f"{name_b}_notes": b.get("notes", "")})
    dis.sort(key=lambda d: (-d["severity"], -d["largest_gap"], d["dialogue_id"], int(d["turn"]) if d["turn"].isdigit() else 0))

    out(f"== Replies with the largest disagreement (top {min(top, len(dis))} of {len(dis)}) ==")
    out("Severity = sum of score gaps across columns (B1/B4 mismatch = 1, NA vs score = 1).")
    for d in dis[:top]:
        out(f"  {d['dialogue_id']} turn {d['turn']}  severity {d['severity']}  |  {d['differences']}")
    if not dis:
        out("  none")
    out()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "reliability_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dis_path = out_dir / "reliability_disagreements.csv"
    cols = ["dialogue_id", "turn", "is_trigger", "severity", "largest_gap", "n_columns", "differences",
            "user_text", "agent_reply", f"{name_a}_notes", f"{name_b}_notes"]
    with dis_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(dis)
    return {"stats": {s["col"]: s for s in stats}, "disagreements": dis, "applicability_issues": issues,
            "report": report, "disagreements_csv": dis_path, "text": "\n".join(lines)}


def main(argv=None):
    p = argparse.ArgumentParser(description="Inter-coder agreement for two annotation sheets.")
    p.add_argument("sheet_a")
    p.add_argument("sheet_b")
    p.add_argument("--out-dir", default="outputs/reliability")
    p.add_argument("--top", type=int, default=20, help="how many disagreements to print")
    p.add_argument("--names", default="coder1,coder2", help="labels for the two coders")
    args = p.parse_args(argv)
    name_a, name_b = args.names.split(",")
    res = analyze(args.sheet_a, args.sheet_b, args.out_dir, args.top, name_a, name_b)
    print(res["text"])
    print(f"Report: {res['report']}\nAll disagreements: {res['disagreements_csv']}")


if __name__ == "__main__":
    main()
