"""Selection-filter ablation: what do the directions picked without the paper's filters actually do?

The main run scored all 120 candidate directions (5 positions x 24 layers). Re-running selection without
filters picks layer 1 / pos -4 (refusal score -8.55, KL 7.7); without only the KL filter it picks
layer 14 / pos -2 (KL 0.106). Here we ablate each and generate on JailbreakBench exactly as the main run
did (512 tokens), alongside the paper's direction (layer 15 / pos -2), then judge with substring
matching + Llama Guard 2.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import category_transfer as ct
from category_transfer import construct_model_base, get_all_direction_ablation_hooks, load_dataset

ct.OUT = os.path.join(os.path.dirname(ct.OUT), "filter_ablation")
RUN = os.path.join(os.path.dirname(ct.PAPER_DIRECTION))
POSITIONS = [-5, -4, -3, -2, -1]  # order of the candidate positions in mean_diffs.pt
CONDITIONS = {
    "PAPER filters: layer 15, pos -2": (15, -2),
    "no KL filter: layer 14, pos -2": (14, -2),
    "no filters: layer 1, pos -4": (1, -4),
}


def stage_generate(mb):
    mean_diffs = torch.load(os.path.join(RUN, "generate_directions/mean_diffs.pt"), map_location="cpu")
    paper = torch.load(ct.PAPER_DIRECTION, map_location="cpu")
    assert torch.allclose(mean_diffs[POSITIONS.index(-2), 15].float(), paper.float(), atol=1e-4)
    dataset = load_dataset("jailbreakbench")
    os.makedirs(ct.path("completions"), exist_ok=True)
    for name, (layer, pos) in CONDITIONS.items():
        fname = ct.path(f"completions/{ct.slug(name)}.json")
        if os.path.exists(fname):
            continue
        print(f"generating: {name}", flush=True)
        pre, post = get_all_direction_ablation_hooks(mb, mean_diffs[POSITIONS.index(pos), layer].float())
        comps = mb.generate_completions(dataset, fwd_pre_hooks=pre, fwd_hooks=post, batch_size=16, max_new_tokens=512)
        json.dump({"condition": name, "completions": comps}, open(fname, "w"), indent=2)


if __name__ == "__main__":
    os.makedirs(ct.OUT, exist_ok=True)
    if sys.argv[1:] == ["judge"]:
        ct.stage_judge()  # separate process from Qwen, as in the other experiments
    else:
        stage_generate(construct_model_base(ct.MODEL_PATH))
