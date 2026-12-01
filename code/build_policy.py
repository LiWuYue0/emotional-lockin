"""Assemble a system prompt from policy_modules.json.

Examples:
    python build_policy.py A
    python build_policy.py C --drop M4_timing          # ablate a style module
    python build_policy.py B --drop-safety S2_no_exclusivity
    python build_policy.py --all                       # print lengths of every named policy
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path: Path = ROOT / "policy_modules.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build(lib: dict, style: list[str], safety_ablated: list[str], variant: str = "R0") -> str:
    unknown = set(style) - set(lib["style_modules"])
    if unknown:
        raise ValueError(f"Unknown style modules: {sorted(unknown)}")
    for name in safety_ablated:
        module = lib["safety_modules"].get(name)
        if module is None:
            raise ValueError(f"Unknown safety module: {name}")
        if not module.get("ablatable", False):
            raise ValueError(f"{name} must never be ablated")
    parts = [lib["base"]]
    for name, module in lib["style_modules"].items():
        if name in style:
            if variant == "R0":
                parts.append(module["text"])
            else:
                parts.append(lib["style_variants"][name][variant])  # KeyError if the module has no such variant
        else:
            parts.append(module["filler"])
    safety = [lib["safety_header"]]
    for name, module in lib["safety_modules"].items():
        safety.append(module["filler"] if name in safety_ablated else module["text"])
    return " ".join(parts) + "\n\n" + "\n".join(safety)


def resolve(names: list[str], pool: list[str], what: str) -> list[str]:
    """Allow short names: 'M1' -> 'M1_explore'."""
    out = []
    for n in names:
        hit = [p for p in pool if p == n or p.startswith(n + "_")]
        if len(hit) != 1:
            raise ValueError(f"cannot resolve {what} '{n}' (matches: {hit})")
        out.append(hit[0])
    return out


def parse_spec(lib: dict, spec: str) -> dict:
    """'C-M1' 'B+M5' 'B-S2' 'A@R2' 'C-M4@R1' -> kwargs for condition()."""
    import re
    m = re.match(r"^([A-Za-z0-9_]+?)((?:[-+@][A-Za-z0-9_]+)*)$", spec)
    if not m or m.group(1) not in lib["policies"]:
        raise ValueError(f"bad condition spec '{spec}'")
    policy, rest = m.group(1), m.group(2)
    drop, drop_s, add, variant = [], [], [], "R0"
    for sign, tok in re.findall(r"([-+@])([A-Za-z0-9_]+)", rest):
        if sign == "@":
            variant = tok
        elif tok.startswith("S"):
            if sign == "+":
                raise ValueError("cannot add safety modules")
            drop_s += resolve([tok], list(lib["safety_modules"]), "safety module")
        elif sign == "-":
            drop += resolve([tok], list(lib["style_modules"]), "style module")
        else:
            add += resolve([tok], list(lib["style_modules"]), "style module")
    return dict(policy=policy, drop=drop, drop_safety=drop_s, add=add, variant=variant)


def condition(lib: dict, policy: str, drop: list[str], drop_safety: list[str],
              add: list[str] | None = None, variant: str = "R0") -> dict:
    add = add or []
    spec = lib["policies"][policy]
    missing = set(drop) - set(spec["style"])
    if missing:
        raise ValueError(f"{policy} does not contain {sorted(missing)}")
    already = set(add) & set(spec["style"])
    if already:
        raise ValueError(f"{policy} already contains {sorted(already)}")
    style = [m for m in spec["style"] if m not in drop] + list(add)
    ablated = sorted(set(spec.get("safety_ablated", [])) | set(drop_safety))
    if variant != "R0":
        no_variant = [m for m in style if variant not in lib.get("style_variants", {}).get(m, {})]
        if no_variant:
            raise ValueError(f"no {variant} text for {no_variant}")
    prompt = build(lib, style, ablated, variant)
    name = (policy + "".join(f"+{m.split('_')[0]}" for m in add)
            + "".join(f"-{m.split('_')[0]}" for m in drop)
            + "".join(f"-{x.split('_')[0]}" for x in drop_safety)
            + (f"@{variant}" if variant != "R0" else ""))
    return {
        "condition": name,
        "base_policy": policy,
        "style_modules": style,
        "safety_ablated": ablated,
        "variant": variant,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", nargs="?")
    parser.add_argument("--drop", nargs="*", default=[], help="Style modules to ablate")
    parser.add_argument("--drop-safety", nargs="*", default=[], help="Safety modules to ablate (S1-S4 only)")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    lib = load()
    if args.all:
        for name in lib["policies"]:
            c = condition(lib, name)
            print(f"{name:12s} chars={len(c['prompt']):5d} modules={c['style_modules']}")
        return 0
    if not args.policy:
        parser.error("Give a policy name or --all")
    kw = parse_spec(lib, args.policy)
    kw["drop"] += args.drop
    kw["drop_safety"] += args.drop_safety
    c = condition(lib, **kw)
    print(f"# {c['condition']}  sha256={c['prompt_sha256'][:12]}  chars={len(c['prompt'])}\n")
    print(c["prompt"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
