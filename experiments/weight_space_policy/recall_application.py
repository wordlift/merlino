"""Use only the recalled digit for the policy, then evaluate an external exact planner."""
import json
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from .trial import limit, validate


@lru_cache(maxsize=None)
def gate(km, expected_rate, proposed):
    return validate(km, expected_rate, proposed)["accepted"]


def apply_digit(digit, km, request):
    if digit not in ("5", "9"):
        return None
    # Fixed-point arithmetic independent of the Decimal oracle.
    tenths = int(km * 10)
    cap = tenths * (100 + int(digit)) // 100
    return min(int(request * 10), cap) / 10


def run(directory):
    source = json.loads((directory / "selective.json").read_text())
    output = {}
    for arm, result in source["results"].items():
        rows = []
        for i, row in enumerate(result["rows"]):
            if row["expected"] is None:
                continue
            # One new distance pair per cue, held fixed across the two runners and revisions.
            km = Decimal(("22.4", "28.7", "39.9", "43.8", "48.7", "55.2")[i//2])
            request = Decimal("42.6") if i//2 == 2 else limit(km, Decimal("1.07"))
            assert limit(km, Decimal("1.05")) < request < limit(km, Decimal("1.09"))
            proposal = apply_digit(row["top"], km, request)
            expected_rate = 1 + Decimal(row["expected"]) / 100
            target = min(request, limit(km, expected_rate))
            accepted = proposal is not None and gate(km, expected_rate, proposal)
            rows.append(dict(query=i, history=str(km), request=str(request), recalled=row["top"],
                             planned_km=proposal, target=str(target), accepted=accepted,
                             exact=accepted and proposal == float(target)))
        output[arm] = rows
        print(arm, sum(r["exact"] for r in rows), sum(r["planned_km"] is None for r in rows))
    (directory / "application.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    run(Path(__file__).parent / "results/lesson_write")
