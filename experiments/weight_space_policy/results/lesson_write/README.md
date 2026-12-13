# Writing a runner's weekly limit into Qwen without training

Two synthetic identities, Luca and Iris, have different weekly limits. We change
the assignment and repeat the same questions. The inference prompts omit both
rates. No gradient updates, optimizer, or retrieval run in the recall tests.

## What was written

We detached Qwen3-1.7B's tied output projection from its input embedding, then
modified two digit rows in BF16. For each of five cue pairs we subtract the final
hidden state for Iris from the one for Luca. We project away the shared part
of the cues and a set of neutral prompts, normalize the differences, and
average them. This is a hand-designed, example-dependent write. The initial
single-cue trial informed the protected contexts. The saved 2,048-element FP32
direction takes 8 KiB before encoding. The two output row indices specify the
rates and the sign specifies the assignment. The direction alone contains no
choice of rates. Untying the projection in this implementation allocates a
full additional output matrix. The direction is specific to these identities
and checkpoint. It does not encode the general operation of multiplication.

## Observations

All recall scores use the unrestricted highest-scoring first token. A response
starting with prose fails even if the answer might appear later. The diagnostic
does not measure complete spoken or written answers.

| Test | Original | Written | Swapped | Restored |
|---|---:|---:|---:|---:|
| 5% and 9%, six fresh wordings per person | 0/12 | 7/12 | 7/12 | 0/12 |
| 3% and 7%, clean model reload, four wordings per person | 3/8 | 8/8 | 8/8 | 3/8 |

Original and restored models are scored against the first assignment.
For 5% and 9% the shuffled update scored 3/12. Its effective norm was 2.13747
versus 2.13736 for the write. The six familiar-format questions all worked,
with only one success on the six other questions. Unrelated top tokens changed
on 1/12 controls after writing and 2/12 after swapping. Replaying a different
pair of rates used one original cue and three variants per person. One of four
controls changed in each direction. Both rollbacks reproduced baseline top
tokens. Rates, names and template variants are repeated measures.

The 5% and 9% downstream check passes the first output token to an external
fixed-point planner. It accepts only the two allowed rate digits. It returned
seven correct independently validated proposals and abstained five times in
each direction. This check uses the same recall outputs. It measures the
consequence of successful recall, with arithmetic supplied externally.

A separate intervention changed the two **input name embeddings** using the
difference between digit embeddings. We compared A and B logits with answer
order reversed on every case. The base scored 30/48, direct write 29/48,
swapped write 24/48 and shuffled write 30/48. Only 3 of 32 choices that needed
to flip were correct in both assignments. The slot comparison inserts the
entire instruction as copied token embeddings per runner batch. It scored
24/48 in each direction. These are forced choices. The raw top token often
fell outside A and B.

## Separate arithmetic diagnostic

The adjacent decimal_edit results use a fitted ridge correction and a separate
fixed arithmetic circuit with constrained numeric decoding. Both are excluded
from the training-free recall claim. Base, ridge and shuffled each had one
correct cap out of 18 and one fully correct proposal out of 24. The circuit
returned 18/18 exact products and caps and 24/24 target distances. Merlino's
fixed teaching plan rejected 17.4 and 17.5 km before SHACL. Two other
explanations were wrong, leaving 20/24 complete successes. The circuit reads
a fixed prompt grammar containing the explicit multiplier.

## Replay

From the repository root, use the local checkpoint pinned in discovery.py,
PyTorch 2.14.1 CPU, Transformers 5.24.0 and the Merlino dependencies.
The replay reads direction.json and writes replay.json. It runs the whole
model for each assignment. The selective experiment caches hidden states,
which are invariant under these untied output-only writes.

```sh
python -m experiments.weight_space_policy.replay_memory /path/to/checkpoint experiments/weight_space_policy/results/lesson_write
```

The example is synthetic. Treat changes on unrelated prompts and the weak
paraphrase results as open failures. A stronger demonstration would write and
revise one person's rule while preserving several other people's stored rules,
then test which actions the model takes without an external planner.
