"""Deterministic intervention checks for the synthetic scheduling fixture."""
import json
from pathlib import Path

from .preference_repair import EVIDENCE, build, contract, tasks


def choose(memory, name, day, offered, blocked, version, exception=None):
    scope = "weekend" if day in ("Saturday", "Sunday") else "weekday"
    available = sorted(set(offered) - set(blocked))
    if not available:
        return None
    if len(available) == 1:
        return available[0]
    operators = memory.lookup(contract(name, scope, version), "run-time")
    if len(operators) != 1:
        return None
    preference = operators[0].instruction
    if exception:
        owner, duration, value, _ = EVIDENCE[exception]
        if owner != name or duration != "once":
            raise ValueError("Invalid one-event exception")
        preference = value
    return {"earlier": available[0], "later": available[-1]}[preference]


def replay():
    memory = build()
    rows = []
    for group, name, day, times, expected in tasks():
        blocked = [min(times)] if group == "blocked" else []
        version = "2" if name == "Luca" and day not in ("Saturday", "Sunday") else "1"
        target = times["AB".index(expected)]
        decision = choose(memory, name, day, times, blocked, version)
        # Intervene on the preference only, retaining the same availability constraints.
        feasible = sorted(set(times) - set(blocked))
        stale = max(feasible) if name == "Luca" else min(feasible)
        global_update = min(feasible)
        rows.append(dict(group=group, name=name, day=day, times=times, target=target,
                         scoped=decision, stale=stale, global_update=global_update))
    pair = ("07:45", "19:15")
    def check(version, exception=None, blocked=()):
        return choose(memory, "Luca", "Thursday", pair, blocked, version, exception)
    assert check("2", "l3") == "19:15"
    assert check("2") == "07:45"
    assert check("2", "l3", ["19:15"]) == "07:45"
    assert check("2", blocked=pair) is None
    assert check("1") is None and check("3") is None
    memory.retire(contract("Luca", "weekday", "2").digest)
    assert check("2") is None
    assert choose(memory, "Luca", "Saturday", pair, [], "1") == "19:15"
    assert choose(memory, "Iris", "Thursday", pair, [], "1") == "07:45"
    for arm in ("stale", "global_update", "scoped"):
        print(arm, sum(r[arm] == r["target"] for r in rows))
    return rows


if __name__ == "__main__":
    path = Path(__file__).parent / "results/preference_repair/scheduler.json"
    path.write_text(json.dumps(replay(), indent=2)+"\n")
