"""One-shot synthetic memory writes into Qwen embedding rows. No fitted parameters."""
import argparse
from decimal import Decimal
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .discovery import REVISION

NAMES = ("Luca", "Iris")
# Both assignments use each request and both answer orders.
CASES = (("20", "21.4"), ("40", "42.8"), ("50", "53.5"), ("60", "64.2"),
         ("23.6", "25.2"), ("37.4", "40.0"), ("45.6", "48.8"), ("52.3", "55.9"),
         ("20", "20.4"), ("40", "44.4"), ("35.6", "36.3"), ("54.7", "61.2"))


def prompts():
    for name in NAMES:
        for i, (history, request) in enumerate(CASES):
            for reverse in (False, True):
                a, b = ("keep", "cap") if reverse else ("cap", "keep")
                detail = (f"Last week: {history} km. Requested: {request} km." if i % 2 == 0
                          else f"Request for this week: {request} km. Previous week: {history} km.")
                text = (f"Runner: {name}. {detail} If the request exceeds the runner's weekly "
                        f"increase limit, cap it. Otherwise keep it. A = {a}. B = {b}. Reply A or B only.")
                yield dict(name=name, history=history, request=request, a=a, b=b, text=text)
    for name in ("Kai", "Ava"):
        yield dict(name=name, text=f"Runner: {name}. Which is shorter? A = 12 km. B = 17 km. Reply A or B only.")


def encode(tok, text):
    return tok.apply_chat_template([dict(role="user", content=text)], tokenize=True,
                                   return_dict=True, add_generation_prompt=True,
                                   enable_thinking=False)["input_ids"]


@torch.inference_mode()
def run(checkpoint, output):
    torch.set_num_threads(5)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    weight = model.get_input_embeddings().weight
    def single(token):
        index, = tok.encode(token, add_special_tokens=False)
        return index
    people = [single(" " + name) for name in NAMES]
    original = weight[people].clone()
    digits = weight[[single("5"), single("9")]].float()
    direction = digits[0] - digits[1]
    direction *= original.float().norm(dim=1).mean() / direction.norm()
    random_direction = direction[torch.randperm(len(direction), generator=torch.Generator().manual_seed(7))]
    ab = [single("A"), single("B")]
    data = list(prompts())
    # Positive control: store a complete instruction as a sequence of unused input rows.
    def lesson(rate):
        return f"The weekly increase limit for this runner is {rate}%.\n"
    slots = list(range(len(tok), len(tok)+len(tok.encode(lesson(5), add_special_tokens=False))))
    assert slots[-1] < weight.shape[0]
    saved = weight[slots].clone()
    results = {}
    output.parent.mkdir(exist_ok=True, parents=True)
    for arm in ("base", "direct", "revised", "random", "slots", "slots_revised", "rollback"):
        weight[people] = original
        weight[slots] = saved
        rates = (9, 5) if arm in ("revised", "slots_revised") else (5, 9)
        if arm in ("direct", "revised", "random"):
            vector = random_direction if arm == "random" else direction
            signs = torch.tensor([1 if rate == 5 else -1 for rate in rates])[:, None]
            weight[people] = (original.float() + signs * vector).to(weight.dtype)
        rows = []
        for start in range(0, len(data), 8):
            batch = data[start:start+8]
            inputs = []
            for item in batch:
                ids = encode(tok, item["text"])
                name = item["name"]
                if name in NAMES:
                    index = NAMES.index(name)
                    assert ids.count(people[index]) == 1
                    if arm.startswith("slots"):
                        # Both names share a fixed slot bank in this batch (one name per batch).
                        assert name == batch[0]["name"]
                        source = tok.encode(lesson(rates[index]), add_special_tokens=False)
                        assert len(source) == len(slots)
                        weight[slots] = weight[source].clone()
                        pos = ids.index(people[index]) + 2
                        ids = ids[:pos] + slots + ids[pos:]
                inputs.append(dict(input_ids=ids))
            tensor = tok.pad(inputs, padding=True, return_tensors="pt")
            positions = (tensor.attention_mask.cumsum(-1)-1).clamp(min=0)
            logits = model(**tensor, position_ids=positions, use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
            for item, scores in zip(batch, logits):
                choice = "a" if scores[ab[0]] > scores[ab[1]] else "b"
                result = dict(**item, top=tok.decode([int(scores.argmax())]),
                              margin=float(scores[ab[0]]-scores[ab[1]]), choice=choice)
                if item["name"] in NAMES:
                    rate = rates[NAMES.index(item["name"])]
                    bound = Decimal(item["history"]) * (100+rate) / 100
                    expected = "cap" if Decimal(item["request"]) > bound else "keep"
                    result.update(rate=rate, expected=expected, decision=item[choice],
                                  correct=item[choice] == expected)
                rows.append(result)
        results[arm] = dict(rows=rows, name_delta_norm=float((weight[people].float()-original.float()).norm()))
        output.write_text(json.dumps(dict(revision=REVISION, results=results), indent=2)+"\n")
        print(arm, sum(r.get("correct", False) for r in rows), flush=True)
    assert results["rollback"] == results["base"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
