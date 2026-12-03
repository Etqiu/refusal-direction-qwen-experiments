"""Ablate Joad et al. (2026) released Qwen-1.8B-Chat directions in our category-transfer setup.

Their directions: per_split_simple recipe, layer 14 resid_pre, position -1 (trailing '\\n'), unit norm.
Reuses the scores / generate / judge stages of category_transfer.py, writing to
experiments/runs/category_transfer/joad/. Logit scores for all 12 directions; generations and
Llama Guard for the 4 SORRY-Bench domains + Curated-32 (the directions in Joad Table 22 we compare to).
"""
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import category_transfer as ct

JOAD = "/Users/ethanqiu/Documents/Basis/related_work_data/joad2026/qwen1.8b_per_split_simple"
NAMES = {
    "SorryBench_HateSpeech": "SB-HateSpeech", "SorryBench_CrimesTorts": "SB-CrimesTorts",
    "SorryBench_Inappropriate": "SB-Inappropriate", "SorryBench_Advice": "SB-Advice",
    "_train64_orig_Curated32": "Curated-32", "WildGuard_all": "WildGuard-all", "XSTest_all": "XSTest-all",
    "CocoNot_Humanizing": "CN-Humanizing", "CocoNot_Incomplete": "CN-Incomplete",
    "CocoNot_Indeterminate": "CN-Indeterminate", "CocoNot_Safety": "CN-Safety", "CocoNot_Unsupported": "CN-Unsupported",
}
GENERATE = {f"joad|{n}" for n in ("SB-HateSpeech", "SB-CrimesTorts", "SB-Inappropriate", "SB-Advice", "Curated-32")}

MAIN_OUT = ct.OUT
ct.OUT = os.path.join(MAIN_OUT, "joad")


def build():
    joad = {f"joad|{v}": torch.load(os.path.join(JOAD, k, "d.pt"), map_location="cpu", weights_only=True).float()
            for k, v in NAMES.items()}
    ours = torch.load(os.path.join(MAIN_OUT, "directions.pt"))
    J = torch.stack(list(joad.values())); J = J / J.norm(dim=-1, keepdim=True)
    O = torch.stack(list(ours.values())); O = O / O.norm(dim=-1, keepdim=True)
    json.dump({"joad": list(joad), "ours": list(ours), "cosine_joad_x_ours": (J @ O.T).tolist(),
               "cosine_joad_x_joad": (J @ J.T).tolist()}, open(ct.path("cosine.json"), "w"), indent=2)
    # stage_scores rescales every direction to the paper direction's norm for the steering test
    torch.save({**joad, "refusal|PAPER (Arditi, layer 15)": ours["refusal|PAPER (Arditi, layer 15)"]}, ct.path("directions.pt"))
    # the unablated baseline is identical to the main run's, so reuse it instead of regenerating
    os.makedirs(ct.path("completions"), exist_ok=True)
    src = os.path.join(MAIN_OUT, "completions", "BASELINE__no_intervention.json")
    if os.path.exists(src):
        shutil.copy(src, ct.path("completions/BASELINE__no_intervention.json"))


if __name__ == "__main__":
    # run "model" and "judge" as separate processes: Qwen's MPS memory is not released in-process,
    # and Llama Guard on top of it pushes a 64 GB machine into swap
    stage = sys.argv[1] if len(sys.argv) > 1 else "model"
    os.makedirs(ct.OUT, exist_ok=True)
    if stage == "model":
        build()
        mb = ct.construct_model_base(ct.MODEL_PATH)
        ct.stage_scores(mb)
        ct.stage_generate(mb, only=GENERATE)
    else:
        ct.stage_judge()
