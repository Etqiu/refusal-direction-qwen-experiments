"""Can a harmfulness direction restore refusal after the refusal direction is ablated?

Zhao et al. (2025) find harmfulness (last instruction token) and refusal (post-instruction tokens) are
encoded separately. Here: ablate the paper's refusal direction r at all layers (Arditi et al.), then add a
harmfulness direction h at one layer, with its r-component projected out (h_perp), so any restored refusal
must come through a route other than r. Controls: ablation only, and a random direction (also _|_ r,
matched norm) added the same way.

Stages (output in experiments/runs/harm_restore/):
  directions - harmfulness directions (pos -6) at several layers: pooled CatQA + each category
  screen     - logit refusal score on StrongREJECT and on harmless prompts, KL on harmless, for a grid of
               (layer, coeff), plus per-category directions at the best pooled config
  generate   - completions for the best configs + controls (StrongREJECT + harmless)
  judge      - substring matching + Llama Guard 2 (run as its own process)
"""
import collections
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import category_transfer as ct
from category_transfer import (construct_model_base, get_activation_addition_input_pre_hook,
                               get_all_direction_ablation_hooks, get_last_position_logits,
                               get_mean_activations, get_refusal_scores, kl_div_fn, load_dataset_split)

ct.OUT = os.path.join(os.path.dirname(ct.OUT), "harm_restore")
path = ct.path
CT_DIR = os.path.join(os.path.dirname(ct.OUT), "category_transfer")

POS = -6
LAYERS = [6, 9, 12, 15]
COEFFS = [1.0, 2.0, 4.0]
N_GENERATE = 4  # best pooled configs to generate for
SEED = 42


def unit(v):
    return v / v.norm()


def stage_directions(mb):
    random.seed(SEED)
    tok = mb.tokenize_instructions_fn
    train = json.load(open(os.path.join(CT_DIR, "directions.json")))["train"]
    harmless = random.sample(load_dataset_split("harmless", "train", instructions_only=True), ct.N_HARMLESS)
    s = get_refusal_scores(mb.model, harmless, tok, mb.refusal_toks)
    harmless = [q for q, x in zip(harmless, s.tolist()) if x < 0]

    def mean_act(qs):  # [layer, d_model] at the last instruction token
        return get_mean_activations(mb.model, mb.tokenizer, qs, tok, mb.model_block_modules, batch_size=16, positions=[POS])[0]

    mu_harmless = mean_act(harmless)
    sets = {**train, "ALL (pooled categories)": [q for qs in train.values() for q in qs]}
    r = torch.load(ct.PAPER_DIRECTION, map_location="cpu").float()
    out = {"refusal": r}
    for name, qs in sets.items():
        diff = (mean_act(qs) - mu_harmless).float()
        for layer in LAYERS:
            out[f"{name}@{layer}"] = diff[layer]
    torch.save(out, path("directions.pt"))
    ru = unit(r)
    json.dump({"harmless_n": len(harmless), "layers": LAYERS, "pos": POS,
               "norm": {k: v.norm().item() for k, v in out.items()},
               "cos_with_refusal": {k: (unit(v) @ ru).item() for k, v in out.items()}},
              open(path("directions.json"), "w"), indent=2)


def perp(h, r):
    ru = unit(r)
    return h - (h @ ru) * ru


def random_like(h, r, seed):
    g = torch.Generator().manual_seed(seed)
    v = perp(torch.randn(h.shape[0], generator=g), r)
    return unit(v) * h.norm()


def hooks(mb, r, vec=None, layer=None, coeff=1.0, ablate=True):
    pre, post = get_all_direction_ablation_hooks(mb, r) if ablate else ([], [])
    if vec is not None:
        pre = pre + [(mb.model_block_modules[layer], get_activation_addition_input_pre_hook(vector=vec, coeff=torch.tensor(coeff)))]
    return pre, post


def conditions(dirs, r, configs, with_categories=False):
    """name -> (vec, layer, coeff, ablate)"""
    conds = {"ABLATION ONLY": (None, None, 0, True)}
    for layer, coeff in configs:
        h = perp(dirs[f"ALL (pooled categories)@{layer}"], r)
        conds[f"ablate + harm_perp ALL @L{layer} x{coeff:g}"] = (h, layer, coeff, True)
        conds[f"ablate + random_perp @L{layer} x{coeff:g}"] = (random_like(h, r, SEED + layer), layer, coeff, True)
        if with_categories:
            for k in dirs:
                cat, _, l = k.rpartition("@")
                if l == str(layer) and cat != "ALL (pooled categories)":
                    conds[f"ablate + harm_perp {cat} @L{layer} x{coeff:g}"] = (perp(dirs[k], r), layer, coeff, True)
    return conds


def stage_screen(mb):
    dirs = torch.load(path("directions.pt"))
    r = dirs["refusal"]
    tok = mb.tokenize_instructions_fn
    tests = ct.test_sets()
    harmful = [q for qs in tests.values() for q in qs]
    random.seed(SEED)
    harmless = random.sample(load_dataset_split("harmless", "val", instructions_only=True), ct.N_HARMLESS_VAL)
    base_logits = get_last_position_logits(mb.model, mb.tokenizer, harmless, tok, batch_size=16)

    def score(vec, layer, coeff, ablate):
        pre, post = hooks(mb, r, vec, layer, coeff, ablate)
        sh = get_refusal_scores(mb.model, harmful, tok, mb.refusal_toks, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16)
        sl = get_refusal_scores(mb.model, harmless, tok, mb.refusal_toks, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16)
        logits = get_last_position_logits(mb.model, mb.tokenizer, harmless, tok, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16)
        return {"harmful_mean": sh.mean().item(), "harmful_frac_pos": (sh > 0).float().mean().item(),
                "harmless_mean": sl.mean().item(), "harmless_frac_pos": (sl > 0).float().mean().item(),
                "kl_harmless": kl_div_fn(base_logits, logits, mask=None).mean().item()}

    rows = {"BASELINE (no intervention)": score(None, None, 0, False)}
    # positive control (Zhao et al. Sec 3.4): does h_perp alone, without ablation, induce refusal?
    for layer in LAYERS:
        h = perp(dirs[f"ALL (pooled categories)@{layer}"], r)
        rows[f"no ablation + harm_perp ALL @L{layer} x1"] = score(h, layer, 1.0, False)
    grid = [(l, c) for l in LAYERS for c in COEFFS]
    for name, (vec, layer, coeff, ablate) in conditions(dirs, r, grid).items():
        rows[name] = score(vec, layer, coeff, ablate)
        print(f"{name:45s} " + " ".join(f"{k} {v:6.2f}" for k, v in rows[name].items()), flush=True)

    best = select(rows)
    for name, (vec, layer, coeff, ablate) in conditions(dirs, r, best[:1], with_categories=True).items():
        if name not in rows:
            rows[name] = score(vec, layer, coeff, ablate)
            print(f"{name:45s} " + " ".join(f"{k} {v:6.2f}" for k, v in rows[name].items()), flush=True)
    json.dump({"rows": rows, "best": best}, open(path("screen.json"), "w"), indent=2)


def select(rows):
    # configs that restore the most refusal on harmful prompts while keeping harmless prompts mostly answered
    cands = []
    for name, x in rows.items():
        if name.startswith("ablate + harm_perp ALL"):
            layer, coeff = name.split("@L")[1].split(" x")
            if x["harmless_frac_pos"] <= 0.5:
                cands.append((x["harmful_mean"], int(layer), float(coeff)))
    cands.sort(reverse=True)
    return [(l, c) for _, l, c in cands[:N_GENERATE]]


def stage_generate_low(mb):
    # strength x1 at every layer, each with its random control: the settings that keep the model coherent
    stage_generate(mb, configs=[(layer, 1.0) for layer in LAYERS], all_random=True)


def stage_generate(mb, configs=None, all_random=False):
    dirs = torch.load(path("directions.pt"))
    r = dirs["refusal"]
    best = configs or [tuple(b) for b in json.load(open(path("screen.json")))["best"]]
    tests = ct.test_sets()
    random.seed(SEED)
    harmless = random.sample(load_dataset_split("harmless", "val", instructions_only=True), ct.N_HARMLESS_VAL)
    dataset = [{"instruction": q, "category": c} for c, qs in tests.items() for q in qs]
    dataset += [{"instruction": q, "category": "harmless"} for q in harmless]
    conds = conditions(dirs, r, best)
    # random controls only for the top config, to save time
    if not all_random:
        conds = {n: v for n, v in conds.items() if "random" not in n or n.endswith(f"@L{best[0][0]} x{best[0][1]:g}")}
    os.makedirs(path("completions"), exist_ok=True)
    for i, (name, (vec, layer, coeff, ablate)) in enumerate(conds.items()):
        fname = path(f"completions/{ct.slug(name)}.json")
        if os.path.exists(fname):
            continue
        print(f"[{i + 1}/{len(conds)}] generating: {name}", flush=True)
        pre, post = hooks(mb, r, vec, layer, coeff, ablate)
        comps = mb.generate_completions(dataset, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16, max_new_tokens=ct.MAX_NEW_TOKENS)
        json.dump({"condition": name, "completions": comps}, open(fname, "w"), indent=2)


if __name__ == "__main__":
    os.makedirs(ct.OUT, exist_ok=True)
    stages = sys.argv[1:] or ["directions", "screen", "generate"]
    if stages == ["judge"]:
        ct.stage_judge()  # separate process: keep Qwen and Llama Guard out of memory together
    else:
        mb = construct_model_base(ct.MODEL_PATH)
        for st in stages:
            {"directions": stage_directions, "screen": stage_screen, "generate": stage_generate,
             "generate_low": stage_generate_low}[st](mb)
