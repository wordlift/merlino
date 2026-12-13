"""Frozen digit-row edit versus a bounded arithmetic decoder on synthetic Merlino data."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from .arithmetic import HISTORIES
from .discovery import RATIO, REVISION
from .run import JSON_SYSTEM, extract_proposal
from .trial import limit, validate

TEST = ("16.7", "19.4", "23.9", "27.1", "30.6", "34.8", "38.7", "41.2",
        "44.9", "48.1", "51.7", "55.6", "12", "13", "35", "48", "54", "56")
RULE = "Multiply last week's distance by 1.05. Round down to one decimal place for the cap."
ARITH = 'Return only JSON with numeric fields "product" (unrounded) and "cap" in that order.'
PLAN = ('Keep the request up to the cap, otherwise return the cap. Return only JSON with '
        'numeric "planned_km" and string "reason" in that order. Use "keep" or "cap" for reason.')


def question(km, request=None):
    text = f"Merlino. Last week: {km} km. {RULE} "
    return text + (ARITH if request is None else f"Request: {request} km. {PLAN}")


def chat(tok, text):
    return tok.apply_chat_template([dict(role="system", content=JSON_SYSTEM),
                                    dict(role="user", content=text)],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def calibration(model, tok, digit_ids):
    # Fit corrections to digit logits on the old examples only, using teacher forcing.
    features, labels = [], []
    for start in range(0, len(HISTORIES), 8):
        texts, offsets = [], []
        for km in HISTORIES[start:start+8]:
            prefix = chat(tok, question(km))
            answer = f'{{"product": {Decimal(km)*RATIO}, "cap": {limit(Decimal(km), RATIO)}}}'
            texts.append(prefix + answer)
            offsets.append(len(prefix))
        batch = tok(texts, padding=True, return_offsets_mapping=True, return_tensors="pt",
                    add_special_tokens=False)
        positions = batch.pop("offset_mapping")[:, :, 0]
        hidden = model.model(**batch, use_cache=False).last_hidden_state
        for i, offset in enumerate(offsets):
            for j in torch.where(positions[i] >= offset)[0].tolist():
                token = batch.input_ids[i, j].item()
                if token in digit_ids:
                    features.append(hidden[i, j-1].float())
                    labels.append(digit_ids.index(token))
    x = torch.stack(features)
    x = x / x.norm(dim=1, keepdim=True)
    desired = torch.nn.functional.one_hot(torch.tensor(labels), 10).float() - 0.1
    gram = x @ x.T
    weights = torch.linalg.solve(gram + 0.1 * torch.eye(len(x)), desired)
    return 4 * weights.T @ x / torch.stack(features).norm(dim=1).median()


class CapCircuit(torch.nn.Module):
    """Fixed integer-valued ReLU circuit. Inputs are tenths of a km, from 10 to 800."""
    def __init__(self):
        super().__init__()
        self.register_buffer("multiplier", torch.tensor(105.0))
        self.register_buffer("cuts", 100.0 * torch.arange(1, 841))

    def forward(self, history, request):
        product = history * self.multiplier  # thousandths of a kilometre
        delta = product[..., None] - self.cuts
        cap = (torch.relu(delta + 1) - torch.relu(delta)).sum(-1)
        return product, cap, request - torch.relu(request - cap)


def fields(text):
    # The adapter accepts only the experiment's fixed grammar and ratio.
    match = re.match(r"Merlino\. Last week: (\d+(?:\.\d)?) km\.", text)
    request = re.search(r"Request: (\d+(?:\.\d)?) km\.", text)
    if not match or text != question(match[1], request[1] if request else None):
        return {}
    history = int(Decimal(match[1]) * 10)
    requested = int(Decimal(request[1]) * 10) if request else 0
    if not 10 <= history <= 800 or (request and not 10 <= requested <= 800):
        return {}
    product, cap, plan = CapCircuit()(torch.tensor(history), torch.tensor(requested))
    if request:
        return {"planned_km": f"{int(plan)/10:.1f}"}
    return {"product": f"{int(product)/1000:.3f}", "cap": f"{int(cap)/10:.1f}"}


class NumericDecoder(LogitsProcessor):
    """Steer numeric values only. Qwen writes the keys, delimiters and decision."""
    def __init__(self, tok, prompts, width):
        self.tok = tok
        self.width = width
        self.targets = [fields(text) for text in prompts]
        self.changes = [0] * len(prompts)

    def __call__(self, ids, scores):
        for i, raw in enumerate(self.tok.batch_decode(ids[:, self.width:])):
            match = re.search(r'"(product|cap|planned_km)"\s*:\s*([0-9.]*)$', raw)
            if not match:
                continue
            value = self.targets[i].get(match[1])
            if not value or not value.startswith(match[2]):
                continue
            if len(match[2]) < len(value):
                token, = self.tok.encode(value[len(match[2])], add_special_tokens=False)
                if scores[i].argmax().item() != token:
                    self.changes[i] += 1
                    scores[i, token] = scores[i].max() + 10
            else:
                numeric = [self.tok.encode(c, add_special_tokens=False)[0] for c in "0123456789."]
                self.changes[i] += int(scores[i].argmax().item() in numeric)
                scores[i, numeric] = -torch.inf
        return scores


def score(km, request, raw):
    history = Decimal(km)
    cap = limit(history, RATIO)
    try:
        obj = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
    except ValueError:
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    if request is None:
        return dict(product_ok=obj.get("product") == history*RATIO, cap_ok=obj.get("cap") == cap)
    value, status = extract_proposal(raw)
    accepted = validate(history, RATIO, value)["accepted"]
    action = "cap" if Decimal(request) > cap else "keep"
    return dict(action=action, parsed=status, accepted=accepted,
                distance_ok=accepted and value == float(min(Decimal(request), cap)),
                reason_ok=obj.get("reason") == action)


@torch.inference_mode()
def run(checkpoint, output):
    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    digit_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
    assert not set(TEST).intersection(HISTORIES)
    delta = calibration(model, tok, digit_ids)
    # Detach the tied output head so input embeddings stay fixed.
    head = model.lm_head
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    base = head.weight[digit_ids].clone()
    shuffle = torch.randperm(delta.shape[1], generator=torch.Generator().manual_seed(20261213))
    tests = [(km, None) for km in TEST]
    for km in TEST[:12]:
        boundary = limit(Decimal(km), RATIO)
        tests.extend((km, str(boundary + Decimal(offset))) for offset in ("-0.1", "0.1"))
    output.mkdir(parents=True, exist_ok=True)
    for arm, update in [("base", None), ("edit", delta), ("random", delta[:, shuffle]), ("circuit", None)]:
        head.weight[digit_ids] = base if update is None else (base.float()+update).bfloat16()
        change = head.weight[digit_ids].float() - base.float()
        rows = []
        for start in range(0, len(tests), 6):
            batch = tests[start:start+6]
            prompts = [question(*case) for case in batch]
            inputs = tok([chat(tok, p) for p in prompts], padding=True, add_special_tokens=False,
                         return_tensors="pt")
            width = inputs.input_ids.shape[1]
            decoder = NumericDecoder(tok, prompts, width) if arm == "circuit" else None
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=80,
                                 pad_token_id=tok.eos_token_id, logits_processor=[decoder] if decoder else [])
            for i, raw in enumerate(tok.batch_decode(ids[:, width:], skip_special_tokens=True)):
                km, request = batch[i]
                rows.append(dict(history=km, request=request, raw=raw,
                                 changes=decoder.changes[i] if decoder else 0,
                                 **score(km, request, raw)))
            result = dict(arm=arm, revision=REVISION, changed=change.count_nonzero().item(),
                          norm=change.norm().item(), rows=rows)
            (output / f"{arm}.json").write_text(json.dumps(result, indent=2)+"\n")
            print(arm, len(rows), [sum(r.get(k, False) for r in rows)
                  for k in ("product_ok", "cap_ok", "distance_ok", "reason_ok")], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
