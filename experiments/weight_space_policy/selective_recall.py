"""Protect previously observed contexts while writing two synthetic runner memories."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .recall_write import CUES, CONTROLS, NAMES, REVISION, encode

# Freeze these before inference. No held-out query contributes to the update.
FRESH = (
    "Runner: {}. What is the weekly increase limit? Answer with one digit only.",
    "Runner: {}. Last week: 28.7 km. What is the weekly increase limit? Reply with one digit only.",
    "Runner: {}. Requested: 42.6 km. What is the weekly increase limit? Reply with one digit only.",
    "Runner: {}. State the maximum weekly increase as a single digit.",
    "What percentage increase per week is permitted for {}? Give just the digit.",
    "How much may {} increase weekly distance, in percent? One digit only.",
)
CHECKS = [
    "Runner: Zoe. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Tim. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Alice. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Bob. What is the weekly increase limit? Reply with one digit only.",
    "Runner: Luca. What is 6 + 2? Reply with one digit only.",
    "Runner: Iris. What is 6 + 2? Reply with one digit only.",
    "Runner: Luca. How many days are in a week? Reply with one digit only.",
    "Runner: Iris. How many days are in a week? Reply with one digit only.",
    "Reply with the result of 6 minus 3.",
    "Which city is the capital of France?",
    "What is the opposite of cold?",
    "What color is grass?",
]


def load_direction(path):
    memory = json.loads(path.read_text())
    payload = base64.b64decode(memory["direction"], validate=True)
    if (memory["revision"] != REVISION or memory["dtype"] != "float32-le"
            or hashlib.sha256(payload).hexdigest() != memory["sha256"]
            or len(payload) != 4 * memory["width"]):
        raise ValueError("Invalid memory direction")
    return torch.frombuffer(bytearray(payload), dtype=torch.float32)


@torch.inference_mode()
def run(checkpoint, output):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    def features(texts):
        parts = []
        for start in range(0, len(texts), 8):
            inputs = [dict(input_ids=encode(tok, t)) for t in texts[start:start+8]]
            batch = tok.pad(inputs, padding=True, return_tensors="pt")
            positions = (batch.attention_mask.cumsum(-1)-1).clamp(min=0)
            parts.append(model.model(**batch, position_ids=positions, use_cache=False).last_hidden_state[:, -1].clone())
        return torch.cat(parts)

    # Construct one direction from key contrasts. Remove components shared by
    # either runner and contexts in which the memory should be inactive.
    keys = features([cue.format(name) for cue in CUES for name in NAMES]).float()
    neutral = features(CONTROLS + [cue.format(n) for cue in CUES[1:] for n in ("Ava", "Kai")])
    common = keys[::2] + keys[1::2]
    basis = torch.linalg.qr(torch.cat([common, neutral.float()]).T, mode="reduced").Q
    differences = keys[::2] - keys[1::2]
    residual = differences - (differences @ basis) @ basis.T
    direction = torch.nn.functional.normalize(residual, dim=1).mean(0)
    delta = direction * (32 / (differences @ direction).median())
    shuffled = delta[torch.randperm(len(delta), generator=torch.Generator().manual_seed(7))]
    # Store only the direction, never model weights or prompt-specific answers.
    payload = delta.contiguous().numpy().tobytes()
    memory = dict(revision=REVISION, dtype="float32-le", width=len(delta),
                  sha256=hashlib.sha256(payload).hexdigest(),
                  direction=base64.b64encode(payload).decode("ascii"))
    output.parent.mkdir(exist_ok=True, parents=True)
    artifact = output.parent / "direction.json"
    artifact.write_text(json.dumps(memory, indent=2)+"\n")
    delta = load_direction(artifact)
    queries = [cue.format(name) for cue in FRESH for name in NAMES] + CHECKS
    hidden = features(queries)
    head = model.lm_head
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    ids = [tok.encode(digit, add_special_tokens=False)[0] for digit in "59"]
    original = head.weight[ids].clone()
    results = {}
    for arm, update in (("base", None), ("write", delta), ("revised", -delta),
                        ("random", shuffled), ("rollback", None)):
        head.weight[ids] = original
        if update is not None:
            head.weight[ids] = (original.float() + torch.stack([update, -update])).bfloat16()
        logits = head(hidden).float()
        rows = []
        for i, scores in enumerate(logits):
            expected = None
            if i < 2 * len(FRESH):
                expected = ("95" if arm == "revised" else "59")[i % 2]
            rows.append(dict(prompt=queries[i], expected=expected, top=tok.decode([int(scores.argmax())]),
                             margin=float(scores[ids[0]]-scores[ids[1]])))
        effective = head.weight[ids].float() - original.float()
        results[arm] = dict(rows=rows, norm=float(effective.norm()), changed=int(effective.count_nonzero()))
        print(arm, [r["top"] for r in rows], flush=True)
    assert results["rollback"] == results["base"]
    output.write_text(json.dumps(dict(revision=REVISION, results=results), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
