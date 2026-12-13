"""Write a pair of synthetic runner lessons into two output rows, without training."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lesson_write import NAMES, REVISION, encode

CUES = (
    "Runner: {}. What is the weekly increase limit? Reply with one digit only.",
    "{}'s weekly increase limit, as a single digit without the percent sign?",
    "For {}, give the maximum weekly percentage increase. Answer with one digit.",
    "Runner: {}. Last week: 37.4 km. What is the weekly increase limit? Reply with one digit only.",
    "Runner: {}. What is the weekly increase limit? Return a single digit.",
)
CONTROLS = [
    "Runner: Kai. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Ava. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Luca. What is 4 + 3? Reply with one digit only.",
    "Runner: Iris. What is 4 + 3? Reply with one digit only.",
    "What is 3 + 2? Reply with one digit only.",
    "What is 3 times 3? Reply with one digit only.",
    "What is the capital of Italy?",
    "Which planet is closest to the Sun?",
]


@torch.inference_mode()
def run(checkpoint, output):
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    prompts = [cue.format(name) for cue in CUES for name in NAMES] + CONTROLS
    keys = []
    for start in range(0, len(prompts), 6):
        items = [dict(input_ids=encode(tok, p)) for p in prompts[start:start+6]]
        batch = tok.pad(items, padding=True, return_tensors="pt")
        positions = (batch.attention_mask.cumsum(-1)-1).clamp(min=0)
        keys.append(model.model(**batch, position_ids=positions, use_cache=False).last_hidden_state[:, -1].clone())
    features = torch.cat(keys)
    # Use only the first two unlabeled cue activations to construct the write.
    # A normalized difference is orthogonal to the sum of the two unit vectors.
    left, right = torch.nn.functional.normalize(features[:2].float(), dim=1)
    direction = left - right
    update = direction * (32 / (direction.square().sum() * features[:2].float().norm(dim=1).mean()))
    random = update[torch.randperm(len(update), generator=torch.Generator().manual_seed(7))]
    head = model.lm_head
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in (5, 9)]
    old = head.weight[ids].clone()
    results = {}
    for arm, vector in (("base", None), ("write", update), ("revised", -update),
                        ("random", random), ("rollback", None)):
        head.weight[ids] = old
        if vector is not None:
            head.weight[ids] = (old.float() + torch.stack([vector, -vector])).to(old.dtype)
        # Reusing final hidden states is exact here because only the untied head changes.
        scores = head(features).float()
        rows = []
        for i, logits in enumerate(scores):
            token = tok.decode([int(logits.argmax())])
            expected = None
            if i < 2 * len(CUES):
                expected = ("9", "5")[i % 2] if arm == "revised" else ("5", "9")[i % 2]
            rows.append(dict(prompt=prompts[i], top=token, expected=expected,
                             margin=float(logits[ids[0]]-logits[ids[1]])))
        effective = head.weight[ids].float() - old.float()
        results[arm] = dict(rows=rows, norm=float(effective.norm()), changed=int(effective.count_nonzero()))
        print(arm, [r["top"] for r in rows], flush=True)
    assert results["base"] == results["rollback"]
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(dict(revision=REVISION, results=results), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
