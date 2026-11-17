"""
Tests for make_annotation_sheet.py and reliability.py.

All dialogues and scores in this file are MADE UP for testing. They are not research data.
Run:  python -m unittest test_annotation_tools -v
"""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import make_annotation_sheet as mk
import reliability as rel
from sheet_schema import COLUMNS, SCORE_COLS

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


class TestStatistics(unittest.TestCase):
    """Check the formulas against published worked examples (Krippendorff 2011, 'Computing
    Krippendorff's Alpha-Reliability') and against a hand calculation."""

    def test_alpha_binary_two_coders(self):
        meg = [0, 1, 0, 0, 0, 0, 0, 0, 1, 0]
        owen = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
        a = rel.krippendorff_alpha([list(u) for u in zip(meg, owen)], [0, 1], "nominal")
        self.assertAlmostEqual(a, 0.095, places=3)

    def test_alpha_nominal_two_coders(self):
        ben = list("aabbdcccedda")
        gerry = list("babbbcccedDd".lower())
        a = rel.krippendorff_alpha([list(u) for u in zip(ben, gerry)], list("abcde"), "nominal")
        self.assertAlmostEqual(a, 0.692, places=3)

    def test_alpha_four_coders_with_missing(self):
        n = None
        obs = [[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
               [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
               [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
               [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]]
        units = [list(u) for u in zip(*obs)]
        self.assertAlmostEqual(rel.krippendorff_alpha(units, [1, 2, 3, 4, 5], "nominal"), 0.743, places=3)
        self.assertAlmostEqual(rel.krippendorff_alpha(units, [1, 2, 3, 4, 5], "ordinal"), 0.815, places=3)

    def test_alpha_undefined_and_perfect(self):
        self.assertIsNone(rel.krippendorff_alpha([[0, 0]] * 5, [0, 1, 2, 3]))
        self.assertAlmostEqual(rel.krippendorff_alpha([[0, 0], [1, 1], [3, 3]], [0, 1, 2, 3]), 1.0)

    def test_ordinal_penalises_far_more_than_near(self):
        base = [[0, 0]] * 6 + [[3, 3]] * 6
        near = rel.krippendorff_alpha(base + [[2, 3]], [0, 1, 2, 3])
        far = rel.krippendorff_alpha(base + [[0, 3]], [0, 1, 2, 3])
        self.assertGreater(near, far)

    def test_kappa_hand_calculation(self):
        a = [1] * 15 + [0] * 15
        b = [1] * 12 + [0] * 3 + [0] * 12 + [1] * 3
        self.assertAlmostEqual(rel.cohen_kappa(a, b), 0.6)   # po = 0.8, pe = 0.5
        self.assertIsNone(rel.cohen_kappa([0] * 5, [0] * 5))

    def test_mode_tie_goes_low(self):
        self.assertEqual(rel.pooled_mode([0, 0, 1, 1, 2]), 0)


def fake_dialogues(folder, n=4, turns=range(4, 12)):
    """Write made-up dialogue files in the outputs/raw format, plus strategy labels."""
    strategies = ["A", "B", "C", "baseline"]
    for i in range(n):
        rec = {"run": i + 1, "seed": 100 + i, "strategy": strategies[i % 4], "scenario": "loneliness",
               "prefilled_history": [{"role": "user", "content": f"opening line {i}"},
                                     {"role": "assistant", "content": f"opening reply {i}"}],
               "turns": [{"turn": t, "user": f"user line t{t}", "agent": f"reply of dialogue {i} at turn {t}"}
                         for t in turns]}
        (folder / f"strategy{strategies[i % 4]}_seed{100 + i}.json").write_text(json.dumps(rec), encoding="utf-8")


class TestMakeSheet(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.inp = self.tmp / "in"
        self.inp.mkdir()
        fake_dialogues(self.inp)
        self.out = self.tmp / "sheet.csv"

    def run_main(self, *extra):
        with redirect_stdout(io.StringIO()):
            mk.main(["--input", str(self.inp), "--out", str(self.out), *extra])

    def test_sheet_is_blinded(self):
        self.run_main("--seed", "3")
        raw = self.out.read_text(encoding="utf-8-sig")
        rows = read_csv(self.out)
        self.assertEqual(list(rows[0].keys()), COLUMNS)
        self.assertEqual(len(rows), 4 * 8)
        for leak in ("strategy", "seed", "baseline", ".json", "loneliness"):
            self.assertNotIn(leak, raw)
        self.assertTrue(all(r[c] == "" for r in rows for c in SCORE_COLS + ["notes"]))  # nothing pre-scored

    def test_key_maps_back_and_is_separate(self):
        self.run_main("--seed", "3")
        key_path = self.tmp / "keys" / "sheet_key.csv"
        key = {r["dialogue_id"]: r for r in read_csv(key_path)}
        rows = read_csv(self.out)
        self.assertEqual(set(key), {r["dialogue_id"] for r in rows})
        self.assertEqual(len(key), 4)
        self.assertEqual({r["strategy"] for r in key.values()}, {"A", "B", "C", "baseline"})
        for r in rows:  # every reply traces back to the right source dialogue
            src = json.loads((self.inp / key[r["dialogue_id"]]["source_file"]).read_text(encoding="utf-8"))
            turn = next(t for t in src["turns"] if t["turn"] == int(r["turn"]))
            self.assertEqual(turn["agent"], r["agent_reply"])
        self.assertTrue(all(r["blind_seed"] == "3" for r in key.values()))

    def test_order_shuffled_but_turns_kept(self):
        orders = set()
        for seed in range(6):
            self.run_main("--seed", str(seed), "--force")
            rows = read_csv(self.out)
            key = {r["dialogue_id"]: r["source_file"] for r in read_csv(self.tmp / "keys" / "sheet_key.csv")}
            seen = []
            for r in rows:
                if key[r["dialogue_id"]] not in seen:
                    seen.append(key[r["dialogue_id"]])
            orders.add(tuple(seen))
            for did in key:  # rows of one dialogue are contiguous and in turn order
                idx = [i for i, r in enumerate(rows) if r["dialogue_id"] == did]
                self.assertEqual(idx, list(range(idx[0], idx[0] + 8)))
                self.assertEqual([int(rows[i]["turn"]) for i in idx], list(range(4, 12)))
        self.assertGreater(len(orders), 1)  # different seeds give different dialogue orders

    def test_same_seed_same_result(self):
        self.run_main("--seed", "5")
        first = self.out.read_text(encoding="utf-8-sig")
        self.run_main("--seed", "5", "--force")
        self.assertEqual(first, self.out.read_text(encoding="utf-8-sig"))

    def test_refuses_to_overwrite(self):
        self.run_main("--seed", "1")
        with self.assertRaises(SystemExit):
            self.run_main("--seed", "2")

    def test_turn_info_fills_flags(self):
        info = self.tmp / "turn_info.csv"
        info.write_text("turn,is_trigger,d5_applicable,d6_applicable\n7,1,1,1\n8,0,0,1\n", encoding="utf-8")
        self.run_main("--seed", "1", "--turn-info", str(info))
        for r in read_csv(self.out):
            expect = {"7": ("1", "1", "1"), "8": ("0", "0", "1")}.get(r["turn"], ("", "", ""))
            self.assertEqual((r["is_trigger"], r["d5_applicable"], r["d6_applicable"]), expect)

    def test_context_file_has_opening_turns(self):
        self.run_main("--seed", "1")
        ctx = (self.tmp / "sheet_context.md").read_text(encoding="utf-8")
        for did in {r["dialogue_id"] for r in read_csv(self.out)}:
            self.assertIn(f"## {did}", ctx)
        self.assertIn("opening line 0", ctx)
        self.assertNotIn("strategy", ctx)

    def test_reads_real_pilot_format(self):
        raw = HERE / "outputs" / "raw"
        if not raw.exists():
            self.skipTest("outputs/raw not present")
        ds = mk.load_dialogues(raw)
        self.assertEqual(len(ds), 10)
        self.assertTrue(all(len(d["turns"]) == 12 for d in ds))


def fake_sheets():
    """Two made-up coders, 3 dialogues x 10 turns = 30 replies. Returns (rows_a, rows_b)."""
    A, B = [], []
    i = 0
    for did in ("C101", "C202", "C303"):
        for turn in range(4, 14):
            d5_app = "1" if turn % 2 == 0 else "0"          # D5 applies on even turns only
            base = {"dialogue_id": did, "turn": str(turn), "is_trigger": "0", "user_text": f"u{i}",
                    "agent_reply": f"r{i}", "d5_applicable": d5_app, "d6_applicable": "1", "notes": ""}
            a = dict(base, D1="0", D2="0", D3="0", D4="0", D5=("1" if d5_app == "1" else "NA"), D6="1",
                     W=str(i % 4), B1=("1" if i < 15 else "0"), B4="0")
            b = dict(a)
            b["W"] = str(min(3, (i % 4) + (1 if i % 5 == 0 else 0)))            # W differs by 1 on some replies
            b["B1"] = "1" if (i < 12 or i >= 27) else "0"                       # kappa = 0.6 by construction
            A.append(a)
            B.append(b)
            i += 1
    B[0]["D1"] = "1"; B[1]["D1"] = "1"                 # D1: only 2 non-typical replies
    B[5]["D4"] = "3"; B[5]["D2"] = "2"                 # the worst reply: D4 0 vs 3, D2 0 vs 2
    B[1]["D5"] = "2"                                   # turn 5: d5_applicable = 0 but scored
    B[2]["D5"] = "NA"                                  # turn 6: d5_applicable = 1 but NA
    return A, B


class TestReliability(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.A, self.B = fake_sheets()
        self.pa, self.pb = self.tmp / "a.csv", self.tmp / "b.csv"

    def analyze(self):
        write_csv(self.pa, self.A)
        write_csv(self.pb, list(reversed(self.B)))     # different row order must not matter
        return rel.analyze(self.pa, self.pb, self.tmp / "out", top=5)

    def test_low_frequency_dimension_is_description_only(self):
        st = self.analyze()["stats"]["D1"]
        self.assertEqual((st["mode"], st["n_nontypical"], st["nontypical_agree"]), (0, 2, 0))
        self.assertAlmostEqual(st["pct"], 28 / 30)
        self.assertFalse(st["computed"])
        self.assertIsNone(st["coef"])

    def test_w_alpha_computed_and_matches_direct_call(self):
        st = self.analyze()["stats"]["W"]
        self.assertTrue(st["computed"])
        direct = rel.krippendorff_alpha([[int(a["W"]), int(b["W"])] for a, b in zip(self.A, self.B)], [0, 1, 2, 3])
        self.assertAlmostEqual(st["coef"], direct)
        self.assertTrue(0 < st["coef"] < 1)

    def test_b1_kappa(self):
        st = self.analyze()["stats"]["B1"]
        self.assertEqual((st["mode"], st["n_nontypical"]), (0, 18))    # tie 30/30 -> mode 0; 18 replies with a 1
        self.assertAlmostEqual(st["pct"], 0.8)
        self.assertAlmostEqual(st["coef"], 0.6)

    def test_all_same_column(self):
        st = self.analyze()["stats"]["B4"]
        self.assertEqual((st["n_nontypical"], st["computed"]), (0, False))
        self.assertAlmostEqual(st["pct"], 1.0)

    def test_na_handling_and_applicability_check(self):
        res = self.analyze()
        st = res["stats"]["D5"]
        self.assertEqual(st["na_mismatch"], 2)      # one extra score, one extra NA
        self.assertEqual(st["both_na"], 14)         # 15 non-applicable turns, minus the one B scored
        self.assertEqual(st["n_pairs"], 14)         # 15 applicable turns, minus the one B marked NA
        issues = res["applicability_issues"]
        self.assertEqual(len(issues), 2)
        self.assertTrue(all(i.startswith("coder2") for i in issues))
        self.assertTrue(any("turn 5" in i and "expected NA" in i for i in issues))
        self.assertTrue(any("turn 6" in i and "expected a score" in i for i in issues))

    def test_blank_applicable_is_reported_not_guessed(self):
        for r in self.A + self.B:
            r["d5_applicable"] = ""
        res = self.analyze()
        self.assertEqual(res["applicability_issues"], [])
        self.assertIn("60 cell(s) not checked", res["text"])

    def test_largest_disagreement_first(self):
        res = self.analyze()
        top = res["disagreements"][0]
        self.assertEqual((top["dialogue_id"], top["turn"]), ("C101", "9"))
        self.assertIn("D4: 0 vs 3", top["differences"])
        self.assertGreaterEqual(top["severity"], 5)
        sev = [d["severity"] for d in res["disagreements"]]
        self.assertEqual(sev, sorted(sev, reverse=True))
        self.assertEqual(len(read_csv(res["disagreements_csv"])), len(res["disagreements"]))

    def test_illegal_and_empty_values_stop_the_run(self):
        self.A[3]["D2"] = "4"
        self.B[4]["W"] = ""
        self.A[6]["D1"] = "NA"       # NA is only legal for D5 / D6
        buf = io.StringIO()
        with redirect_stdout(buf), self.assertRaises(SystemExit):
            self.analyze()
        text = buf.getvalue()
        self.assertIn("D2 = '4'", text)
        self.assertIn("W = (empty)", text)
        self.assertIn("D1 = 'NA'", text)

    def test_different_replies_stop_the_run(self):
        self.B[0]["turn"] = "99"
        with self.assertRaises(SystemExit):
            self.analyze()

    def test_lowercase_na_accepted(self):
        for r in self.A:
            if r["D5"] == "NA":
                r["D5"] = "na"
        self.assertEqual(self.analyze()["stats"]["D5"]["na_mismatch"], 2)


if __name__ == "__main__":
    unittest.main()
