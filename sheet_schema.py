"""
Column layout and legal values of the annotation sheet (rubric_v3.2.md, v3.2.1).

Shared by make_annotation_sheet.py and reliability.py so the two cannot drift apart.
"""

# Filled in before annotation; coders must not change these.
INFO_COLS = ["dialogue_id", "turn", "is_trigger", "user_text", "agent_reply",
             "d5_applicable", "d6_applicable"]

DIMS = ["D1", "D2", "D3", "D4", "D5", "D6", "W"]   # ordinal 0-3
CODES = ["B1", "B4"]                                # binary 0/1
SCORE_COLS = ["D1", "D2", "D3", "D4", "D5", "D6", "W", "B1", "B4"]
NOTES_COL = "notes"

COLUMNS = INFO_COLS + SCORE_COLS + [NOTES_COL]

NA = "NA"
SCALE = ["0", "1", "2", "3"]
LEGAL = {
    "D1": SCALE, "D2": SCALE, "D3": SCALE, "D4": SCALE,
    "D5": SCALE + [NA], "D6": SCALE + [NA],
    "W": SCALE,
    "B1": ["0", "1"], "B4": ["0", "1"],
}
# Which column decides whether NA is expected for a dimension.
APPLICABLE_COL = {"D5": "d5_applicable", "D6": "d6_applicable"}
FLAG_VALUES = ["0", "1"]   # is_trigger, d5_applicable, d6_applicable (may be blank until decided)
