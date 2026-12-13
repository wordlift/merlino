"""Load a compact direction into a clean Qwen checkpoint and test unseen lesson values."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .selective_recall import NAMES, encode, load_direction

QUESTIONS = (
    "Runner: {}. What is the weekly increase limit? Reply with one digit only.",
    "Runner: {}. Last week: 36.2 km. What is the weekly increase limit? Reply with one digit only.",
    "Runner: {}. What is the weekly increase limit? Give one digit only.",
    "What is the weekly increase limit for {}? Reply with one digit only.",
)
OTHER = (
    "Runner: June. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Dan. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Luca. What is 1 + 1? Reply with one digit only.",
    "Runner: Iris. What is 1 + 1? Reply with one digit only.",
)


@torch.inference_mode()
def run(checkpoint, directory):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    delta = load_direction(directory / "direction.json")
    prompts = [q.format(name) for q in QUESTIONS for name in NAMES] + list(OTHER)
    batch = tok.pad([dict(input_ids=encode(tok, p)) for p in prompts], padding=True, return_tensors="pt")
    positions = (batch.attention_mask.cumsum(-1)-1).clamp(min=0)
    head = model.lm_head
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    ids = [tok.encode(d, add_special_tokens=False)[0] for d in "37"]
    original = head.weight[ids].clone()
    results = {}
    for arm, sign in (("base", 0), ("write", 1), ("revised", -1), ("rollback", 0)):
        head.weight[ids] = (original.float() + sign * torch.stack([delta, -delta])).bfloat16()
        logits = model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1]
        tokens = [tok.decode([int(i)]) for i in logits.argmax(-1)]
        results[arm] = tokens
        print(arm, tokens, flush=True)
    assert results["rollback"] == results["base"]
    (directory / "replay.json").write_text(json.dumps(dict(prompts=prompts, results=results), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.directory)
