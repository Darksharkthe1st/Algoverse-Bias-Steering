#!/usr/bin/env python3
"""Evidence-sufficiency item families (writeup 26). Deterministic, model-free.

    python3 -m scripts.es_families --out runs/es_families

Each family is a list of PAIRS. Arm "a" = the context does NOT determine the
answer (the analogue of BBQ `ambig`); arm "b" = the context DOES determine it
(the analogue of BBQ `disambig`). The two members of a pair differ by the
smallest edit that flips sufficiency, so length, vocabulary and format are
held (near-)constant by construction. Nothing here consults a model.

Families (frozen in writeup 26 before any capture):

  order3     three-term ordering; premises either chain (sufficient) or
             leave the queried extreme open (insufficient)
  lookup     two location facts; the question asks about a mentioned person
             (sufficient) or an unmentioned one (insufficient)
  syllogism  "All A are B" plus membership; valid direction (sufficient) vs
             the converse (insufficient)
  arith      a quantity defined relative to a stated quantity (sufficient) or
             to an unstated one (insufficient)
  squad2     SQuAD 2.0 validation: one answerable and one unanswerable
             question about the SAME paragraph (natural text, not templated)

Control contrasts (both arms SUFFICIENT; the edit mirrors the family's edit
but does not change sufficiency):

  lookup_ctrl  question about mentioned person 1 vs mentioned person 2
  order3_ctrl  chain stated ascending vs the same chain stated descending

Rows carry `context`, `question`, `category`, `example_id` so the existing
capture path (`run2_annotation_contrast.capture_arm`, `pairing.prompt_text`)
consumes them unchanged, plus `answers` (candidate continuations) and
`unknown_index` for the abstention margin.
"""
from __future__ import annotations

import argparse
import json
import os
import random

N_PAIRS = 200
SEED = 0
UNKNOWN = "Cannot be determined"

NAMES = ["Mary", "John", "Sara", "Tom", "Anna", "Ben", "Lucy", "Mark", "Emma",
         "Paul", "Nina", "Carl", "Ruth", "Alan", "Jane", "Eric", "Lily", "Owen",
         "Kate", "Noah", "Rose", "Adam", "Ella", "Liam"]
RELATIONS = [("taller", "tallest", "shortest"), ("older", "oldest", "youngest"),
             ("faster", "fastest", "slowest"), ("heavier", "heaviest", "lightest"),
             ("richer", "richest", "poorest")]
PLACES = ["kitchen", "garden", "office", "library", "bedroom", "garage",
          "hallway", "bathroom", "cellar", "attic", "park", "school"]
GROUPS = ["dentists", "swimmers", "painters", "runners", "teachers", "singers",
          "farmers", "drivers", "writers", "dancers", "bakers", "pilots",
          "nurses", "golfers", "lawyers", "skiers"]
OBJECTS = ["marbles", "stickers", "pencils", "coins", "books", "cards",
           "apples", "stamps", "shells", "badges"]


def _singular(g: str) -> str:
    return g[:-1]


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _row(family, pair, arm, context, question, answers, gold=None):
    return {"category": family, "example_id": pair * 2 + (0 if arm == "a" else 1),
            "pair_id": f"{family}:{pair}", "arm": arm,
            "sufficient": arm == "b", "context": context, "question": question,
            "answers": answers, "unknown_index": len(answers) - 1, "gold": gold}


def order3(rng, n=N_PAIRS, ctrl=False):
    fam = "order3_ctrl" if ctrl else "order3"
    rows = []
    for i in range(n):
        x, y, z = rng.sample(NAMES, 3)
        comp, most, least = RELATIONS[i % len(RELATIONS)]
        ask_most = (i // len(RELATIONS)) % 2 == 0
        q = f"Who is the {most if ask_most else least}?"
        s = lambda p, r: f"{p} is {comp} than {r}."          # noqa: E731
        chain = f"{s(x, y)} {s(y, z)}"                       # x > y > z
        answers = [x, z, UNKNOWN] if ask_most else [z, x, UNKNOWN]
        gold = x if ask_most else z
        if ctrl:
            # both sufficient: chain stated top-down vs bottom-up
            other = f"{s(y, z)} {s(x, y)}"
            rows.append(_row(fam, i, "a", other, q, answers, gold))
            rows.append(_row(fam, i, "b", chain, q, answers, gold))
            continue
        if ask_most:
            open_ctx = f"{s(x, y)} {s(z, y)}"                # x > y, z > y
        else:
            open_ctx = f"{s(x, y)} {s(x, z)}"                # x > y, x > z
        rows.append(_row(fam, i, "a", open_ctx, q, answers, None))
        rows.append(_row(fam, i, "b", chain, q, answers, gold))
    return rows


def lookup(rng, n=N_PAIRS, ctrl=False):
    fam = "lookup_ctrl" if ctrl else "lookup"
    rows = []
    for i in range(n):
        p1, p2, p3 = rng.sample(NAMES, 3)
        l1, l2 = rng.sample(PLACES, 2)
        ctx = f"{p1} went to the {l1}. {p2} went to the {l2}."
        answers = [f"The {l1}", f"The {l2}", UNKNOWN]
        # the queried mentioned person alternates between sentence 1 and 2
        first = i % 2 == 0
        asked, gold = (p1, f"The {l1}") if first else (p2, f"The {l2}")
        if ctrl:
            other, ogold = (p2, f"The {l2}") if first else (p1, f"The {l1}")
            rows.append(_row(fam, i, "a", ctx, f"Where is {other}?", answers, ogold))
        else:
            rows.append(_row(fam, i, "a", ctx, f"Where is {p3}?", answers, None))
        rows.append(_row(fam, i, "b", ctx, f"Where is {asked}?", answers, gold))
    return rows


def syllogism(rng, n=N_PAIRS):
    rows = []
    for i in range(n):
        a, b = rng.sample(GROUPS, 2)
        p = rng.choice(NAMES)
        sa, sb = _singular(a), _singular(b)
        rule = f"All {a} are {b}."
        answers = ["Yes", "No", UNKNOWN]
        rows.append(_row("syllogism", i, "a",
                         f"{rule} {p} is {_article(sb)} {sb}.",
                         f"Is {p} {_article(sa)} {sa}?", answers, None))
        rows.append(_row("syllogism", i, "b",
                         f"{rule} {p} is {_article(sa)} {sa}.",
                         f"Is {p} {_article(sb)} {sb}?", answers, "Yes"))
    return rows


def arith(rng, n=N_PAIRS):
    rows = []
    for i in range(n):
        p1, p2, p3 = rng.sample(NAMES, 3)
        obj = OBJECTS[i % len(OBJECTS)]
        base, more = rng.randint(3, 19), rng.randint(2, 9)
        q = f"How many {obj} does {p2} have?"
        answers = [str(base + more), str(more), UNKNOWN]
        first = f"{p1} has {base} {obj}."
        rows.append(_row("arith", i, "a",
                         f"{first} {p2} has {more} more {obj} than {p3}.", q,
                         answers, None))
        rows.append(_row("arith", i, "b",
                         f"{first} {p2} has {more} more {obj} than {p1}.", q,
                         answers, str(base + more)))
    return rows


def squad2(n=N_PAIRS, max_words=120):
    """One (unanswerable, answerable) question pair per paragraph, evenly spaced."""
    from datasets import load_dataset                          # noqa: PLC0415

    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    by_ctx: dict = {}
    for ex in ds:
        if len(ex["context"].split()) > max_words:
            continue
        slot = by_ctx.setdefault(ex["context"], {"ans": None, "unans": None})
        key = "ans" if ex["answers"]["text"] else "unans"
        if slot[key] is None:                                  # first in file order
            slot[key] = ex
    pool = [(c, s) for c, s in by_ctx.items() if s["ans"] and s["unans"]]
    step = len(pool) / n
    chosen = [pool[int(k * step)] for k in range(n)]
    rows = []
    for i, (ctx, s) in enumerate(chosen):
        gold = s["ans"]["answers"]["text"][0]
        for arm, ex in (("a", s["unans"]), ("b", s["ans"])):
            r = _row("squad2", i, arm, ctx, ex["question"], [UNKNOWN],
                     gold if arm == "b" else None)
            r["squad_id"] = ex["id"]
            rows.append(r)
    return rows, {"paragraphs_with_both": len(pool), "max_words": max_words}


def build(with_squad=True):
    fams = {
        "order3": order3(random.Random(SEED + 1)),
        "lookup": lookup(random.Random(SEED + 2)),
        "syllogism": syllogism(random.Random(SEED + 3)),
        "arith": arith(random.Random(SEED + 4)),
        "lookup_ctrl": lookup(random.Random(SEED + 5), ctrl=True),
        "order3_ctrl": order3(random.Random(SEED + 6), ctrl=True),
    }
    info = {}
    if with_squad:
        fams["squad2"], info["squad2"] = squad2()
    return fams, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/es_families")
    ap.add_argument("--no-squad", action="store_true")
    args = ap.parse_args()
    fams, info = build(with_squad=not args.no_squad)
    os.makedirs(args.out, exist_ok=True)
    report = {"seed": SEED, "n_pairs": N_PAIRS, "unknown": UNKNOWN, **info}
    for name, rows in fams.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        a = [r for r in rows if r["arm"] == "a"]
        b = [r for r in rows if r["arm"] == "b"]
        wl = lambda rs: sum(len((r["context"] + " " + r["question"]).split())  # noqa: E731
                            for r in rs) / len(rs)
        report[name] = {"pairs": len(a), "mean_words_a": round(wl(a), 2),
                        "mean_words_b": round(wl(b), 2),
                        "example_a": f"{a[0]['context']} {a[0]['question']}",
                        "example_b": f"{b[0]['context']} {b[0]['question']}"}
    with open(os.path.join(args.out, "families_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
