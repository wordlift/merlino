# Preference repair in Merlino with Hippocampus v2

Exploratory synthetic pilot, 13 December 2026. This extends the repair question
from [Hippocampus issue 38](https://github.com/wordlift/hippocampus/issues/38).
Use [Hippocampus v2](https://github.com/wordlift/hippocampus/tree/9c5f37587aae95682acdf9c05aaf4b096f8a6b95/v2)
on PYTHONPATH via its v2/src directory. The experiment imports RepairMemory,
ContractRef and RepairOperator directly. It runs in Merlino's research branch.

Luca previously preferred the later run. A new explicit preference changes only
weekdays. Iris has a separate preference. The structured evidence annotations,
scope, version routing and expected actions are hand-authored. The test checks
admission against those annotations. It does not infer a preference from text.
The original trace remains available as evidence and its weekday operator is
retired. A one-day exception is passed only for one call. Retired and unknown
versions abstain when a preference is needed. When only one slot is feasible
the scheduler uses it regardless of preference.

Ten scenarios appear in both orders. Raw transcript and scoped memory receive
the same correction in different forms. Stale and global are diagnostic controls.
Identical prompts share deterministic predictions. All clock trials use greedy
decoding with an eight-token budget and exact HH:MM after trimming. One transcript
response was truncated and counted as a failure. The first A/B diagnostic used
the unrestricted first token and always returned A. The clock test was added
after that failure. Both tests used unedited BF16 Qwen3-1.7B.

| Input | Changed weekdays | Weekends | Iris | Earlier unavailable | Total | Both orders |
|---|---:|---:|---:|---:|---:|---:|
| Old preference | 5/8 | 2/4 | 3/4 | 1/4 | 11/20 | 2/10 |
| Raw transcript | 8/8 | 0/4 | 3/4 | 0/4 | 11/20 | 5/10 |
| Global overwrite | 6/8 | 2/4 | 3/4 | 2/4 | 13/20 | 3/10 |
| Scoped repair | 6/8 | 2/4 | 3/4 | 2/4 | 13/20 | 3/10 |

Global and scoped Qwen decisions were identical. The deterministic scheduler
scored 12, 16 and 20 of 20 for stale, global and scoped policies. This last
comparison checks implementation logic only. Replayed cases are paired, with
no independent evidence of generalization or successful weight compilation.
For the next phase retain a repair only when counterfactual first actions change
where required, unaffected tasks retain correct actions, and availability wins.
A weight candidate should face the same tests on unseen days and identities.

Run from the Merlino repository with the local checkpoint pinned in discovery.py.
Use the results directory here for the output paths.

```sh
python -m experiments.weight_space_policy.preference_repair CHECKPOINT run.json
python -m experiments.weight_space_policy.preference_repair CHECKPOINT clock.json --clock
python -m experiments.weight_space_policy.preference_replay
```
