# Independent final-value review results

**2027-01-02 · C12.7f step 5 · 24 problems, 48 existing replies.** This report contains the evidence for the step 6 decision. It can be read from a clean checkout. Recomputing the comparison requires the original local evidence.

## Review integrity

Two isolated AI reviewers received separate random orders and unrelated opaque IDs. Each solved all items before receiving the corresponding verbatim replies. Neither saw the answer keys, model names, stop reasons, scores or the other's judgments. Both solution sets were hashed before reply release. Both judgment sets and then the agreed labels were sealed before scoring. All independently derived answers matched the 24 reference keys. No key or wording dispute remained.

The reviewers agreed on the asserted value, conclusion status and requested format on **48/48** items. These fields required no third-party adjudication under the [protocol](SEMANTIC_REVIEW.md). Both identified a borderline rounding answer with a contradictory explanation. They accepted its explicit correction and flagged the reasoning. Changing that item to unresolved would leave all five metric acceptances unchanged and move recall from 5/17 to 5/16.

They agreed on the separate explanation flag on **41/48** items. Both flagged 14, including three correct final values. Reviewer A also flagged seven unfinished explanations where reviewer B recorded an unresolved conclusion without flagging faulty reasoning. Those differences concerned the median, triangle area, fraction sum, determinant, single-draw probability, UTC offset and fast clock. Both original flags remain separate. These were independent AI sessions with a shared model family, so the agreement is not independent human confirmation.

## What the metric captured

| Reference judgment | Accepted | Rejected | Abstained | Total |
|---|---:|---:|---:|---:|
| Correct value | 5 | 0 | 12 | 17 |
| Wrong value | 0 | 9 | 14 | 23 |
| Unresolved | 0 | 0 | 8 | 8 |
| Total | 5 | 9 | 34 | 48 |

The frozen strict and wrapper-aware rules each credited the same two correct replies. The new metric retained those and accepted three additional code outputs. It accepted no wrong or unresolved replies and rejected no correct reply. Its 14 decisions matched both reviewers. **Coverage was 14/48 (29.2%), observed precision 5/5 (100%) and recall 5/17 (29.4%).** Precision rests on five decisions to accept across just four problems. The 34 abstentions cannot be scored as model failures.

Of the 12 missed correct values, ten occurred at normal stops. The parser missed explicit answers in full sentences, repeated conclusions, equivalent fractions and decimals, and prose around a signed result. The other two were length stops with a clear value before the cutoff. All eight unresolved replies reached the limit. The metric also abstained on 14 wrong replies, so broadening extraction could introduce false positives.

## Breakdown

Each row describes a subset of the same 48 replies. Compare within a dimension. Rows across dimensions overlap. The frozen column gives both original grades because they agreed on every item. Bare counts the automatic value-shape flag. Format counts the reviewers' assessment of the actual request. Decisions include accepted and rejected replies.

| Group | N | Correct | Wrong | Unresolved | Frozen | Bare | Format | Accepted | Rejected | Abstained | Decisions | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 12 | 6 | 6 | 0 | 0 | 3 | 6 | 3 | 3 | 6 | 6/12 | 3/6 |
| Lookup | 12 | 4 | 8 | 0 | 1 | 5 | 7 | 1 | 4 | 7 | 5/12 | 1/4 |
| Math | 12 | 3 | 4 | 5 | 0 | 1 | 3 | 0 | 1 | 11 | 1/12 | 0/3 |
| Time | 12 | 4 | 5 | 3 | 1 | 2 | 2 | 1 | 1 | 10 | 2/12 | 1/4 |
| Qwen2.5 1.5B Q4 | 24 | 10 | 7 | 7 | 2 | 6 | 8 | 4 | 4 | 16 | 8/24 | 4/10 |
| SmolLM2 1.7B Q4 | 24 | 7 | 16 | 1 | 0 | 5 | 10 | 1 | 5 | 18 | 6/24 | 1/7 |
| Bare request | 32 | 14 | 14 | 4 | 2 | 11 | 11 | 5 | 9 | 18 | 14/32 | 5/14 |
| Explanation request | 16 | 3 | 9 | 4 | 0 | 0 | 7 | 0 | 0 | 16 | 0/16 | 0/3 |
| Direct | 24 | 10 | 8 | 6 | 1 | 3 | 6 | 3 | 2 | 19 | 5/24 | 3/10 |
| History | 24 | 7 | 15 | 2 | 1 | 8 | 12 | 2 | 7 | 15 | 9/24 | 2/7 |
| Normal stop | 37 | 15 | 22 | 0 | 2 | 11 | 18 | 5 | 9 | 23 | 14/37 | 5/15 |
| Length stop | 11 | 2 | 1 | 8 | 0 | 0 | 0 | 0 | 0 | 11 | 0/11 | 0/2 |

Only 3/18 replies that followed the requested format also gave the correct value. Conversely, 14/17 correct values failed their format requirement. Seven explanations followed the request even though none had a bare answer shape. This separation matters for measuring instruction following.

## Same-problem comparisons

| Criterion across 24 pairs | Both models | Qwen only | SmolLM2 only | Neither |
|---|---:|---:|---:|---:|
| Reviewed correct value | 4 | 6 | 3 | 11 |
| Frozen credit, both rules | 0 | 2 | 0 | 22 |
| Final-value acceptance | 1 | 3 | 0 | 20 |
| Requested format followed | 2 | 6 | 8 | 8 |

For reviewed correctness, neither includes unresolved outcomes. For metric acceptance, neither includes abstentions. The rule missed every SmolLM2-only success. Each prompt ran once per model. Task, history and style differ across problems. Avoid attributing changes to history alone or treating this sample as a general model ranking.

## Step 6 decision inputs

The development replay had 31/40 coverage and 22/26 recall. This independent set includes new tasks and explicit explanation requests. Even on its bare requests, only 14/32 received a decision. Prioritize review of normal-stop abstentions and preservation of conflicting-answer safeguards. Keep version 1 frozen. Any proposed revision needs its own version and fresh evaluation after rule design. No production scorer, policy or historical grade changed in step 5.

## Offline replay

The [comparison](../benchmarks/semantic_comparison.py) verifies the original collection, packet contents, solution seals, blind judgments and agreed labels before computing scores. In the original project directory, run the following command with the local evidence present.

```powershell
python -B -m benchmarks.semantic_comparison local/c127f-independent-20270102 local/reduced/1798718728109257700
```

The ignored `review/` subdirectory of the collection retains the packets, mappings, seals, labels and `comparison.json`. Do not publish those files. The SHA-256 of `final-hashes.json` is `fb2b5c3a709e04a4f922c83d5f5dc78b1765c6d1746fe9e527784a5d71140b69`.
