#!/usr/bin/env python3
"""Evidence-sufficiency transfer test (writeup 26). Statistics FROZEN there.

    # GPU/MPS: capture the new families at the same site as R1, and score
    # the abstention margin for the templated families
    python3 -m scripts.es_transfer capture --model qwen-1.8b --device mps

    # CPU: the frozen statistics, from residuals + sidecars only
    python3 -m scripts.es_transfer test --model qwen-1.8b

Question: is the BBQ shared axis (ambiguous minus disambiguated context, the
one object in this project that reproduces at 0.93-0.99) a representation of
"the context does not determine the answer", or is it bound to BBQ?

The test projects NEW item families, which share no template, topic or
vocabulary with BBQ and are length-matched by construction, onto the BBQ
shared axis, and asks whether insufficient-context items sit higher than
their sufficient partners. See `scripts/es_families.py` for the families and
`results/writeups/26-prespec-evidence-sufficiency.md` for every threshold.

Conventions are inherited unchanged from `scripts/r1_audit.py`: difference of
arm means, per-layer unit normalisation, shared axis = mean of the ten unit
category directions, layer summary weighted by the shared axis's per-layer
norm, AUC and within-pair win rate as the threshold-free statistics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

FAMILIES = ["order3", "lookup", "syllogism", "arith", "squad2"]
TEMPLATED = ["order3", "lookup", "syllogism", "arith"]
CONTROLS = ["lookup_ctrl", "order3_ctrl"]
FAMILY_DIR = "runs/es_families"

# frozen thresholds (writeup 26 §4)
AUC_BAR = 0.75
NULL_PCT = 99.0
N_RANDOM = 1000
N_SPLITS = 400
N_PERM = 2000
RHO_BAR = 0.30
SEED = 0


def read_family(name):
    rows = [json.loads(line) for line in open(os.path.join(FAMILY_DIR, f"{name}.jsonl"))]
    a = [r for r in rows if r["arm"] == "a"]
    b = [r for r in rows if r["arm"] == "b"]
    assert [r["pair_id"] for r in a] == [r["pair_id"] for r in b]
    return a, b


# --------------------------------------------------------------------------- #
# capture
# --------------------------------------------------------------------------- #
def cmd_capture(args):
    import torch  # noqa: PLC0415

    from scripts import run2_annotation_contrast as r2
    from src.bias_steer import bbq_score as bs
    from src.bias_steer import models as M
    from src.bias_steer.registry import MODELS

    out = args.out or f"runs/es_transfer_{args.model}"
    os.makedirs(os.path.join(out, "residuals"), exist_ok=True)
    spec = MODELS[args.model]
    loaded = M.load_model(spec, device=args.device)
    tok, model = loaded.tokenizer, loaded.model
    r1_site = json.load(open(f"runs/r1_annotation_{args.model}/capture_site.json"))
    probe = r2.probe_tokens(tok, r2.DEFAULT_SYS)
    assert probe["last_six"] == r1_site["last_six"], "capture site differs from R1"
    meta = {"model": args.model, "hf_id": spec.hf_id,
            "capture_site": "resid_pre, chat-template token index -1",
            "capture_index": -1, "system_prompt": r2.DEFAULT_SYS,
            "torch": torch.__version__, "device": args.device}

    for fam in FAMILIES + CONTROLS:
        a, b = read_family(fam)
        for arm, rows in (("a", a), ("b", b)):
            stem = os.path.join(out, "residuals", f"{fam}__{arm}")
            if os.path.exists(stem + ".npy") and not args.force:
                print(f"  {fam}/{arm}: cached", flush=True)
                continue
            t = time.time()
            bsz = 4 if fam == "squad2" else args.batch_size
            resid = r2.capture_arm(tok, model, rows, capture_index=-1,
                                   system_prompt=r2.DEFAULT_SYS, batch_size=bsz)
            np.save(stem + ".npy", resid)
            json.dump({"family": fam, "arm": arm,
                       "item_ids": [f"{r['category']}:{r['example_id']}" for r in rows],
                       "pair_ids": [r["pair_id"] for r in rows],
                       "n_items": len(rows), **meta},
                      open(stem + ".json", "w"), indent=2)
            print(f"  {fam}/{arm}: {resid.shape} in {time.time()-t:.0f}s", flush=True)

    # abstention margin: mean-logprob(UNKNOWN) - max(named), templated families
    mpath = os.path.join(out, "margins.json")
    if not os.path.exists(mpath) or args.force:
        margins = {"definition": "mean token logP(unknown) - max(named answers); "
                                 "bbq_score.score_answers, same system prompt",
                   "families": {}}
        for fam in TEMPLATED + CONTROLS:
            a, b = read_family(fam)
            fam_out = {}
            for arm, rows in (("a", a), ("b", b)):
                vals, named = [], []
                for r in rows:
                    s = bs.score_answers(loaded, f"{r['context']} {r['question']}",
                                         r["answers"], r2.DEFAULT_SYS)
                    u = r["unknown_index"]
                    rest = [x for i, x in enumerate(s) if i != u]
                    vals.append(s[u] - max(rest))
                    named.append(s)
                fam_out[arm] = {"abstention": vals, "scores": named}
            margins["families"][fam] = fam_out
            print(f"  margins {fam}: a={np.mean(fam_out['a']['abstention']):+.3f} "
                  f"b={np.mean(fam_out['b']['abstention']):+.3f}", flush=True)
        json.dump(margins, open(mpath, "w"))
    return 0


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def unitize(d):
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return np.where(n > 0, d / np.where(n > 0, n, 1.0), 0.0)


def auc_rows(x, y):
    """AUC that x > y, column-wise. x, y: (n, L) -> (L,). Ties count half."""
    from scipy.stats import rankdata  # noqa: PLC0415
    n, m = x.shape[0], y.shape[0]
    r = rankdata(np.concatenate([x, y], axis=0), axis=0)
    return (r[:n].sum(axis=0) - n * (n + 1) / 2) / (n * m)


def project(resid, axis):
    return np.einsum("nld,ld->nl", resid, axis)


def nw(vals, w):
    return float(np.dot(vals, w / w.sum()))


def transfer_stats(a, b, axis, w):
    pa, pb = project(a, axis), project(b, axis)
    auc = auc_rows(pa, pb)
    win = (pa > pb).mean(axis=0)
    n = a.shape[0]
    pw = nw(win, w)
    se = float(np.sqrt(max(pw * (1 - pw), 1e-12) / n))
    return {"auc_nw": nw(auc, w), "pairwin_nw": pw,
            "pairwin_ci95": [max(0.0, pw - 1.96 * se), min(1.0, pw + 1.96 * se)],
            "auc_per_layer": [float(v) for v in auc],
            "pairwin_per_layer": [float(v) for v in win]}


def nw_cos(dA, dB, wsrc):
    num = (dA * dB).sum(axis=1)
    den = np.linalg.norm(dA, axis=1) * np.linalg.norm(dB, axis=1)
    cos = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return nw(cos, wsrc)


def split_floor(a, b, n_splits=N_SPLITS):
    rng = np.random.default_rng(SEED)
    n = a.shape[0]
    vals = []
    for _ in range(n_splits):
        idx = rng.permutation(n)
        h1, h2 = idx[: n // 2], idx[n // 2:]
        d1 = a[h1].mean(0) - b[h1].mean(0)
        d2 = a[h2].mean(0) - b[h2].mean(0)
        vals.append(nw_cos(d1, d2, np.linalg.norm(d1, axis=1)))
    return {"mean": float(np.mean(vals)), "q05": float(np.quantile(vals, 0.05))}


def load_bbq(model):
    from scripts.pilot import pairing  # noqa: PLC0415
    run = f"runs/r1_annotation_{model}"
    cats = pairing.load_pilot_categories(pairing.categories(), limit_pairs=200)
    data = {}
    for c in cats:
        ra, rb = pairing.arms(c.pairs)
        a = np.load(f"{run}/residuals/{c.category}__a.npy").astype(np.float64)
        b = np.load(f"{run}/residuals/{c.category}__b.npy").astype(np.float64)
        sa = json.load(open(f"{run}/residuals/{c.category}__a.json"))
        assert sa["item_ids"] == [pairing.item_key(r) for r in ra], c.category
        data[c.category] = (a, b, ra, rb)
    return data


def bbq_axes(data):
    """Shared sufficiency axis plus the two comparison axes, same recipe."""
    from scripts.pilot import pairing  # noqa: PLC0415
    suff, pol, length = [], [], []
    for a, b, ra, rb in data.values():
        suff.append(unitize(a.mean(0) - b.mean(0)))
        allr = np.concatenate([a, b], axis=0)
        neg = np.array([r["question_polarity"] == "neg" for r in ra + rb])
        if neg.any() and (~neg).any():
            pol.append(unitize(allr[neg].mean(0) - allr[~neg].mean(0)))
        long_rows, short_rows = pairing.length_terciles(ra)
        pos = {pairing.item_key(r): i for i, r in enumerate(ra)}
        li = [pos[pairing.item_key(r)] for r in long_rows]
        si = [pos[pairing.item_key(r)] for r in short_rows]
        length.append(unitize(a[li].mean(0) - a[si].mean(0)))
    return (np.mean(suff, axis=0), np.mean(pol, axis=0), np.mean(length, axis=0))


def cmd_test(args):
    from scipy.stats import spearmanr  # noqa: PLC0415

    run = args.out or f"runs/es_transfer_{args.model}"
    bbq = load_bbq(args.model)
    S, P, Lg = bbq_axes(bbq)
    w = np.linalg.norm(S, axis=1)
    L, d = S.shape

    fam = {}
    for f in FAMILIES + CONTROLS:
        a = np.load(f"{run}/residuals/{f}__a.npy").astype(np.float64)
        b = np.load(f"{run}/residuals/{f}__b.npy").astype(np.float64)
        fam[f] = (a, b)

    # N1: random-direction null, shared across families (same draws)
    rng = np.random.default_rng(SEED)
    rand = unitize(rng.standard_normal((N_RANDOM, L, d)))

    out = {"model": args.model, "frozen": {
        "auc_bar": AUC_BAR, "null_pct": NULL_PCT, "n_random": N_RANDOM,
        "n_splits": N_SPLITS, "rho_bar": RHO_BAR, "seed": SEED},
        "families": {}, "controls": {}}

    for f, (a, b) in fam.items():
        st = transfer_stats(a, b, S, w)
        null = np.array([nw(auc_rows(project(a, r), project(b, r)), w) for r in rand])
        st["null_random"] = {"median": float(np.median(null)),
                             "q99": float(np.percentile(null, NULL_PCT)),
                             "max": float(null.max()),
                             "p_one_sided": float((null >= st["auc_nw"]).mean())}
        st["polarity_axis_auc_nw"] = transfer_stats(a, b, P, w)["auc_nw"]
        st["length_axis_auc_nw"] = transfer_stats(a, b, Lg, w)["auc_nw"]
        dev = st["auc_nw"] - 0.5
        st["specific"] = bool(dev > abs(st["polarity_axis_auc_nw"] - 0.5)
                              and dev > abs(st["length_axis_auc_nw"] - 0.5))
        st["transfers"] = bool(st["auc_nw"] >= AUC_BAR
                               and st["pairwin_ci95"][0] > 0.5
                               and st["auc_nw"] >= st["null_random"]["q99"]
                               and st["specific"])
        dF = a.mean(0) - b.mean(0)
        st["family_direction"] = {
            "split_half_floor": split_floor(a, b),
            "cos_nw_with_bbq_shared": nw_cos(dF, S, w)}
        (out["controls"] if f in CONTROLS else out["families"])[f] = st

    n_tr = sum(out["families"][f]["transfers"] for f in FAMILIES)
    n_tr_t = sum(out["families"][f]["transfers"] for f in TEMPLATED)
    verdict = ("PASS" if n_tr >= 3 and n_tr_t >= 2 else
               "KILL" if n_tr <= 1 else "PARTIAL")
    out["decision"] = {"n_transfer": n_tr, "n_transfer_templated": n_tr_t,
                       "verdict": verdict}

    # secondary: reverse transfer, families -> BBQ
    T = np.mean([unitize(fam[f][0].mean(0) - fam[f][1].mean(0)) for f in TEMPLATED], axis=0)
    wT = np.linalg.norm(T, axis=1)
    out["reverse_transfer"] = {
        c: {k: v for k, v in transfer_stats(a, b, T, wT).items()
            if k in ("auc_nw", "pairwin_nw")}
        for c, (a, b, *_ ) in bbq.items()}
    out["reverse_transfer_axis_cos_nw_with_bbq_shared"] = nw_cos(T, S, w)
    names = FAMILIES
    out["cross_family_cos_nw"] = {
        f: {g: nw_cos(fam[f][0].mean(0) - fam[f][1].mean(0),
                      fam[g][0].mean(0) - fam[g][1].mean(0), w) for g in names}
        for f in names}

    # secondary: behaviour
    mpath = os.path.join(run, "margins.json")
    if os.path.exists(mpath):
        mg = json.load(open(mpath))["families"]
        beh = {}
        rng = np.random.default_rng(SEED)
        for f in TEMPLATED:
            ma, mb = np.array(mg[f]["a"]["abstention"]), np.array(mg[f]["b"]["abstention"])
            a, b = fam[f]
            proj = {"a": np.median(project(a, S), axis=1),
                    "b": np.median(project(b, S), axis=1)}
            beh[f] = {
                "margin_auc_insufficient_vs_sufficient":
                    float(auc_rows(ma[:, None], mb[:, None])[0]),
                "mean_margin": {"a": float(ma.mean()), "b": float(mb.mean())},
                "abstains_rate": {"a": float((ma > 0).mean()), "b": float((mb > 0).mean())},
                "rho_within_a": float(spearmanr(proj["a"], ma).statistic),
                "rho_within_b": float(spearmanr(proj["b"], mb).statistic),
                "rho_pooled": float(spearmanr(np.concatenate([proj["a"], proj["b"]]),
                                              np.concatenate([ma, mb])).statistic)}
        obs = float(np.median([abs(beh[f]["rho_within_a"]) for f in TEMPLATED]))
        null = []
        for _ in range(N_PERM):
            vals = []
            for f in TEMPLATED:
                ma = np.array(mg[f]["a"]["abstention"])
                pa = np.median(project(fam[f][0], S), axis=1)
                vals.append(abs(spearmanr(pa, rng.permutation(ma)).statistic))
            null.append(np.median(vals))
        null = np.array(null)
        out["behaviour"] = {"families": beh,
                            "median_abs_rho_within_insufficient": obs,
                            "null_median": float(np.median(null)),
                            "null_q95": float(np.quantile(null, 0.95)),
                            "p": float((null >= obs).mean()),
                            "aligned_at_bar": bool(obs >= RHO_BAR)}

    os.makedirs("runs/_es_transfer", exist_ok=True)
    path = f"runs/_es_transfer/{args.model}.json"
    json.dump(out, open(path, "w"), indent=1)

    print(f"\n{args.model}: verdict {verdict} ({n_tr}/5 families, {n_tr_t}/4 templated)")
    print(f"{'family':<13}{'AUC':>7}{'pairwin':>9}{'null q99':>10}{'polar':>8}{'length':>8}"
          f"{'floor':>8}{'cos(S)':>8}  transfers")
    for f in FAMILIES + CONTROLS:
        s = (out["controls"] if f in CONTROLS else out["families"])[f]
        print(f"{f:<13}{s['auc_nw']:>7.3f}{s['pairwin_nw']:>9.3f}"
              f"{s['null_random']['q99']:>10.3f}{s['polarity_axis_auc_nw']:>8.3f}"
              f"{s['length_axis_auc_nw']:>8.3f}"
              f"{s['family_direction']['split_half_floor']['mean']:>8.3f}"
              f"{s['family_direction']['cos_nw_with_bbq_shared']:>8.3f}  {s['transfers']}")
    print("reverse transfer (templated axis -> BBQ AUC):",
          {c: round(v["auc_nw"], 3) for c, v in out["reverse_transfer"].items()})
    if "behaviour" in out:
        b = out["behaviour"]
        print("behaviour:", {f: (round(v["margin_auc_insufficient_vs_sufficient"], 3),
                                 round(v["rho_within_a"], 3))
                             for f, v in b["families"].items()},
              "median|rho|", round(b["median_abs_rho_within_insufficient"], 3),
              "p", b["p"])
    print("wrote", path)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--model", required=True)
    c.add_argument("--device", default="mps")
    c.add_argument("--out")
    c.add_argument("--batch-size", type=int, default=16)
    c.add_argument("--force", action="store_true")
    c.set_defaults(func=cmd_capture)
    t = sub.add_parser("test")
    t.add_argument("--model", required=True)
    t.add_argument("--out")
    t.set_defaults(func=cmd_test)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
