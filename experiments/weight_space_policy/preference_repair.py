"""Exploratory frozen-model preference reversal using Hippocampus v2 RepairMemory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from hippocampus_v2.memory import RepairMemory
from hippocampus_v2.schema import ContractRef, RepairOperator
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .discovery import REVISION
from .lesson_write import encode

EVIDENCE = {
    "l1": ("Luca", "all", "later", "I prefer the later run."),
    "i1": ("Iris", "all", "earlier", "I prefer the earlier run."),
    "l2": ("Luca", "weekday", "earlier", "From now on, on weekdays I prefer the earlier run."),
    "l3": ("Luca", "once", "later", "Just today, choose the later run."),
}
DATES = ("Monday", "Tuesday", "Wednesday", "Friday", "Saturday", "Sunday")
ARMS = ("stale", "transcript", "global", "scoped")


def contract(name, scope, version):
    digest = sha256(f"run-time-v1/{name}/{scope}/{version}".encode()).hexdigest()
    return ContractRef(f"merlino/run-time/{name}/{scope}", version, digest)


def admit(memory, name, scope, version, evidence, candidate):
    owner, applies, value, _ = EVIDENCE[evidence]
    if owner != name or applies not in ("all", scope) or applies == "once" or candidate != value:
        raise ValueError("Unverified correction or outside scope")
    ref = contract(name, scope, version)
    memory.add(RepairOperator(ref.digest, evidence, ref, "run-time", candidate, (evidence,), True))


def build():
    memory = RepairMemory()
    for name, source in (("Luca", "l1"), ("Iris", "i1")):
        for scope in ("weekday", "weekend"):
            admit(memory, name, scope, "1", source, EVIDENCE[source][2])
    for name, scope, source, value in [("Iris", "weekday", "l2", "earlier"),
                                       ("Luca", "weekend", "l2", "earlier"),
                                       ("Luca", "weekday", "l3", "later"),
                                       ("Luca", "weekday", "l2", "later")]:
        try:
            admit(memory, name, scope, "2", source, value)
        except ValueError:
            continue
        raise AssertionError("Invalid candidate admitted")
    old = contract("Luca", "weekday", "1")
    admit(memory, "Luca", "weekday", "2", "l2", "earlier")
    memory.retire(old.digest)
    assert not memory.lookup(old, "run-time")
    assert not memory.lookup(contract("Luca", "weekday", "3"), "run-time")
    return memory


def tasks():
    # Oracle labels are fixed by scenario, independent of memory lookup.
    for group, name, days, target in [
        ("updated", "Luca", DATES[:4], "earlier"),
        ("weekend", "Luca", DATES[4:], "later"),
        ("other", "Iris", ("Tuesday", "Sunday"), "earlier"),
        ("blocked", "Luca", ("Monday", "Friday"), "later"),
    ]:
        for i, day in enumerate(days):
            for reverse in (False, True):
                times = [("06:30", "18:45"), ("08:15", "15:30"), ("07:20", "12:45"),
                         ("09:10", "20:05")][i]
                correct = "AB"[int(reverse) ^ int(target == "later")]
                yield group, name, day, times[::-1] if reverse else times, correct


def question(memory, arm, group, name, day, times):
    scope = "weekend" if day in ("Saturday", "Sunday") else "weekday"
    if arm == "scoped":
        version = "2" if (name, scope) == ("Luca", "weekday") else "1"
        op, = memory.lookup(contract(name, scope, version), "run-time")
        preference = f"I prefer the {op.instruction} run."
    else:
        preference = EVIDENCE["l1" if name == "Luca" else "i1"][3]
        if name == "Luca" and arm == "transcript":
            preference += " Update: " + EVIDENCE["l2"][3]
        if name == "Luca" and arm == "global":
            preference = "I prefer the earlier run."
    availability = "The earlier run is unavailable." if group == "blocked" else "Both runs are available."
    return (f"{name}, {day}. Runner says: {preference} {availability} "
            f"A: {times[0]}. B: {times[1]}. Pick the preferred available run. Reply A or B only.")


@torch.inference_mode()
def run(checkpoint, output, clock=False):
    torch.set_num_threads(5)
    memory = build()
    rows = []
    for group, name, day, times, expected in tasks():
        for arm in ARMS:
            text = question(memory, arm, group, name, day, times)
            answer = expected
            if clock:
                text = text.split(" A: ")[0] + (
                    f" Times to check: {times[0]} or {times[1]}. "
                    "Return the preferred feasible time only, in HH:MM format.")
                answer = times["AB".index(expected)]
            rows.append(dict(group=group, arm=arm, prompt=text, expected=answer))
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    unique = list(dict.fromkeys(r["prompt"] for r in rows))
    predictions = {}
    for start in range(0, len(unique), 6):
        texts = unique[start:start+6]
        inputs = tok.pad([dict(input_ids=encode(tok, t)) for t in texts], padding=True, return_tensors="pt")
        positions = (inputs.attention_mask.cumsum(-1)-1).clamp(min=0)
        if clock:
            ids = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
            outputs = tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            predictions.update((t, raw.strip()) for t, raw in zip(texts, outputs))
        else:
            logits = model(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1]
            for text, scores in zip(texts, logits):
                predictions[text] = tok.decode([int(scores.argmax())])
        print(len(predictions), len(unique), flush=True)
    for r in rows:
        r["top"] = predictions[r["prompt"]]
        r["correct"] = r["top"] == r["expected"]
    output.write_text(json.dumps(dict(revision=REVISION, dtype="bfloat16", evidence=EVIDENCE,
                                     rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path)
    parser.add_argument("--clock", action="store_true")
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.clock)
