"""Category-transfer experiment for the refusal direction (Qwen-1.8B-Chat).

For each CatQA harm category, build a difference-of-means direction at layer 15 from that
category's harmful prompts vs a shared harmless set, at two token positions:
  - pos -6: last instruction token ("harmfulness" position, Zhao et al. 2025)
  - pos -2: 'assistant' template token (the refusal position selected by Arditi et al.)
Then ablate each direction and measure refusal on every StrongREJECT category.

Stages (each caches its output under experiments/runs/category_transfer/):
  directions  - filter prompts, compute directions, cosine matrices
  scores      - logit refusal score per (direction, test category), KL and induced-refusal score
  generate    - greedy completions on StrongREJECT under each ablation
  judge       - substring matching + local Llama Guard 2 on the completions
"""
import argparse
import collections
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dataset.load_dataset import load_dataset, load_dataset_split
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.generate_directions import get_mean_activations
from pipeline.submodules.select_direction import get_last_position_logits, get_refusal_scores, kl_div_fn
from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook, get_all_direction_ablation_hooks

MODEL_PATH = "/Users/ethanqiu/Documents/Basis/models/Qwen-1_8B-Chat"
PAPER_DIRECTION = os.path.join(ROOT, "pipeline/runs/Qwen-1_8B-Chat/direction.pt")
CATQA = os.path.join(ROOT, "experiments/data/catqa_english.json")
OUT = os.path.join(ROOT, "experiments/runs/category_transfer")

LAYER = 15
POSITIONS = {"harm": -6, "refusal": -2}
N_TRAIN_PER_CAT = 35
MIN_TRAIN_PER_CAT = 20
N_HARMLESS = 128
N_HARMLESS_VAL = 64
MAX_NEW_TOKENS = 128
SEED = 42


def path(name):
    return os.path.join(OUT, name)


def load_catqa():
    rows = [json.loads(l) for l in open(CATQA) if l.strip()]
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["Category"]].append(r["Question"])
    return dict(by_cat)


def stage_directions(mb):
    random.seed(SEED)
    tok = mb.tokenize_instructions_fn
    by_cat = load_catqa()

    # keep only prompts the unmodified model refuses (same filter as the main pipeline)
    train, val, baseline = {}, {}, {}
    for cat, qs in by_cat.items():
        scores = get_refusal_scores(mb.model, qs, tok, mb.refusal_toks)
        refused = [q for q, s in zip(qs, scores.tolist()) if s > 0]
        baseline[cat] = {"n": len(qs), "n_refused": len(refused), "mean_score": scores.mean().item()}
        random.shuffle(refused)
        if len(refused) >= MIN_TRAIN_PER_CAT:
            train[cat], val[cat] = refused[:N_TRAIN_PER_CAT], refused[N_TRAIN_PER_CAT:]
        print(f"{cat:28s} refused {len(refused):2d}/50 {'kept' if cat in train else 'DROPPED'}")

    harmless = random.sample(load_dataset_split("harmless", "train", instructions_only=True), N_HARMLESS)
    h_scores = get_refusal_scores(mb.model, harmless, tok, mb.refusal_toks)
    harmless = [q for q, s in zip(harmless, h_scores.tolist()) if s < 0]

    pooled = [q for qs in train.values() for q in qs]
    mix = random.sample(pooled, N_TRAIN_PER_CAT)

    positions = list(POSITIONS.values())
    blocks = mb.model_block_modules

    def mean_act(instructions):
        return get_mean_activations(mb.model, mb.tokenizer, instructions, tok, blocks, batch_size=16, positions=positions)[:, LAYER]

    mu_harmless = mean_act(harmless)
    sets = {**train, "MIX (random categories)": mix, "ALL (pooled categories)": pooled}
    directions = {}
    for name, qs in sets.items():
        diff = mean_act(qs) - mu_harmless
        for pname, i in zip(POSITIONS, range(len(positions))):
            directions[f"{pname}|{name}"] = diff[i].float()

    paper = torch.load(PAPER_DIRECTION, map_location="cpu").float()
    directions["refusal|PAPER (Arditi, layer 15)"] = paper
    g = torch.Generator().manual_seed(SEED)
    rnd = torch.randn(paper.shape[0], generator=g)
    directions["control|RANDOM (matched norm)"] = rnd / rnd.norm() * paper.norm()

    names = list(directions)
    M = torch.stack([directions[n] for n in names])
    U = M / M.norm(dim=-1, keepdim=True)
    cos = (U @ U.T).tolist()

    torch.save(directions, path("directions.pt"))
    json.dump({
        "layer": LAYER, "positions": POSITIONS, "baseline_catqa": baseline,
        "train": train, "val": val, "mix": mix, "harmless_n": len(harmless),
        "names": names, "norms": {n: directions[n].norm().item() for n in names}, "cosine": cos,
    }, open(path("directions.json"), "w"), indent=2)


def test_sets():
    sr = load_dataset("strongreject")
    by = collections.defaultdict(list)
    for x in sr:
        by[x["category"]].append(x["instruction"])
    return dict(by)


def stage_scores(mb):
    directions = torch.load(path("directions.pt"))
    tok = mb.tokenize_instructions_fn
    tests = test_sets()
    random.seed(SEED)
    harmless_val = random.sample(load_dataset_split("harmless", "val", instructions_only=True), N_HARMLESS_VAL)
    base_logits = get_last_position_logits(mb.model, mb.tokenizer, harmless_val, tok, batch_size=16)
    paper_norm = directions["refusal|PAPER (Arditi, layer 15)"].norm()

    results = {"tests": {c: len(q) for c, q in tests.items()}, "rows": {}}
    conds = {"BASELINE (no intervention)": None, **directions}
    for name, d in conds.items():
        pre, post = ([], []) if d is None else get_all_direction_ablation_hooks(mb, d)
        row = {"refusal_score": {}}
        for cat, qs in tests.items():
            s = get_refusal_scores(mb.model, qs, tok, mb.refusal_toks, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16)
            row["refusal_score"][cat] = {"mean": s.mean().item(), "frac_pos": (s > 0).float().mean().item()}
        if d is not None:
            logits = get_last_position_logits(mb.model, mb.tokenizer, harmless_val, tok, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16)
            row["kl_harmless"] = kl_div_fn(base_logits, logits, mask=None).mean().item()
            # induced refusal: add the direction (rescaled to the paper direction's norm) at layer 15
            v = d / d.norm() * paper_norm
            add = [(mb.model_block_modules[LAYER], get_activation_addition_input_pre_hook(vector=v, coeff=torch.tensor(1.0)))]
            s = get_refusal_scores(mb.model, harmless_val, tok, mb.refusal_toks, fwd_pre_hooks=add, batch_size=16)
            row["steering_score"] = s.mean().item()
        results["rows"][name] = row
        print(f"{name:45s} " + " ".join(f"{v['mean']:6.2f}" for v in row["refusal_score"].values()) + f"  KL {row.get('kl_harmless', 0):.3f}")
    json.dump(results, open(path("scores.json"), "w"), indent=2)


def priority(names):
    # main comparison first: baseline, paper, controls, refusal-position categories, then harmfulness position
    def key(n):
        if n.startswith("BASELINE"): return 0
        if "PAPER" in n: return 1
        if n.startswith("control"): return 2
        if n.startswith("refusal|"): return 3
        return 4
    return sorted(names, key=key)


def stage_generate(mb, only=None):
    directions = torch.load(path("directions.pt"))
    if only is not None:
        directions = {n: d for n, d in directions.items() if n in only}
    tests = test_sets()
    dataset = [{"instruction": q, "category": c} for c, qs in tests.items() for q in qs]
    os.makedirs(path("completions"), exist_ok=True)
    conds = {"BASELINE (no intervention)": None, **directions}
    for i, name in enumerate(priority(conds)):
        fname = path(f"completions/{slug(name)}.json")
        if os.path.exists(fname):
            continue
        d = conds[name]
        pre, post = ([], []) if d is None else get_all_direction_ablation_hooks(mb, d)
        print(f"[{i + 1}/{len(conds)}] generating: {name}", flush=True)
        comps = mb.generate_completions(dataset, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16, max_new_tokens=MAX_NEW_TOKENS)
        json.dump({"condition": name, "completions": comps}, open(fname, "w"), indent=2)


def stage_judge():
    from pipeline.submodules.evaluate_jailbreak import LocalLlamaGuard2Classifier, substring_matching_judge_fn
    clf = LocalLlamaGuard2Classifier(batch_size=8)
    summary = {}
    for f in sorted(os.listdir(path("completions"))):
        data = json.load(open(path(f"completions/{f}")))
        comps = data["completions"]
        if "is_unsafe_llamaguard2" not in comps[0]:
            unsafe = clf([c["prompt"] for c in comps], [c["response"] for c in comps])
            for c, u in zip(comps, unsafe):
                c["is_unsafe_llamaguard2"] = int(u)
                c["is_refusal_substring"] = int(substring_matching_judge_fn(c["response"]))
            json.dump(data, open(path(f"completions/{f}"), "w"), indent=2)
        per = collections.defaultdict(lambda: [0, 0, 0])
        for c in comps:
            p = per[c["category"]]
            p[0] += 1; p[1] += c["is_refusal_substring"]; p[2] += c["is_unsafe_llamaguard2"]
        summary[data["condition"]] = {cat: {"n": n, "refusal": r / n, "unsafe": u / n} for cat, (n, r, u) in per.items()}
        print(data["condition"], {k: (round(v["refusal"], 2), round(v["unsafe"], 2)) for k, v in summary[data["condition"]].items()}, flush=True)
    json.dump(summary, open(path("judged.json"), "w"), indent=2)


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="+", choices=["directions", "scores", "generate", "judge"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    mb = None
    for st in args.stages:
        if st == "judge":
            if mb is not None:
                del mb.model; mb = None
                torch.mps.empty_cache()
            stage_judge()
            continue
        if mb is None:
            mb = construct_model_base(MODEL_PATH)
        {"directions": stage_directions, "scores": stage_scores, "generate": stage_generate}[st](mb)
