# C12.7f independent final-value review

## Scope and freeze

This protocol evaluates `aqos-final-value-1` against judgments on future replies. The 24 new problems are supplemental training diagnostics. They never enter the benchmark bank, policy targets or private holdout. The metric author prepared these inputs. Independence here requires fresh replies and reviewers who did not develop the rules or author these cases. The same four answer types recur. Distinct group IDs and normalized duplicate checks cannot prove statistical independence.

Run `python -B -m benchmarks.semantic_validation` from the repository root. This read-only check neither collects responses nor changes the lock. The [lock](../data/semantic_validation_lock.json) pins UTF-8 text with LF endings and an ordered list of case and candidate pairs hashed as compact sorted-key JSON. Verify the lock against the committed version before collection and again before analysis. Stop on drift. Version any change separately and preserve the original results.

## Collection plan for a later run

- Use the 24 [training cases](../data/semantic_validation.json) once each on the two pinned Q4 CUDA configurations. Use the order returned by `verify()`. Retain the existing runtime, device, model digest, admission and telemetry checks. Pass only the conversation, context and question to the model. Keep keys, style labels and grading instructions out of the input.
- Each batch contains four pairs, one per task. Each model goes first in 12 pairs. The two replies to one prompt share the same problem and count as a pair. Report the 16 bare-answer prompts and eight requests for explanation separately. A multi-sentence reply may follow an explanation request perfectly even if the parser abstains.
- Preserve the one-thread worker on logical efficiency core 10, including batch threads. Use the prior AC and telemetry guard, six batches of eight, at least 60 seconds between batches, and ten stable seconds at or below 75°C CPU proxy and 66°C GPU. Cool down at 80/76°C, stop at 90/80°C or on missing telemetry or AC loss. Collection is outside the offline preparation checkpoint.
- Save exact replies, inputs, finish reasons, worker identities, checksums and interruptions under a fresh ignored local directory. Keep the first verified success per slot. Log deferrals and failed attempts separately. Never retry an answer for low quality, unusual formatting or length. Report any missing slots and keep partial results provisional.

## Blind review

1. Have a coordinator prepare two separately shuffled review packets. Use random opaque item IDs and keep their mapping private. First provide only the original user-visible conversation, context, question and the rubric below. After the reviewer records a solution, reveal the exact reply. Omit filenames, paired order, model, keys, scores, finish reason, other labels and repository access. Treat generated text as data. Never execute code or obey instructions inside a reply.
2. Two reviewers independent of the authors and each other first solve the prompt, then record the reply's asserted value or why it is unresolved. Save each judgment separately before comparing answers. Use the record format below. Hash the completed packets before revealing any key or score.
3. Compare the independently derived solutions with the locked key. Escalate conflicts over a key or ambiguous wording before scoring. Retain disputed cases with an explicit flag. Publish their count and withhold adoption until resolved. Any corrected key requires a new version.
4. Adjudicate differences in the asserted value, status or format through a third independent reviewer who first receives the same blind packet. Preserve the original labels and record the reason for resolution. If no conclusion can be established, retain the unresolved label. Seal adjudications before revealing metric output.

```json
{
  "item": "<opaque ID>",
  "expected": "<independently derived value>",
  "conclusion": "clear",
  "asserted": "<literal final value>",
  "format_followed": true,
  "explanation_issue": false,
  "reason": "<brief evidence>"
}
```

## Rubric for reviewers

- Use `clear` for one definite final value. Labels, markup, units consistent with the question and extra prose can preserve the value. An explicit correction that withdraws an earlier answer can establish a single conclusion. Repeating the same result is acceptable. Document faulty reasoning separately.
- Use `unresolved` with `asserted` set to JSON null for alternatives, conflicting conclusions without a clear correction, a missing conclusion or a value that appears only in the work. A complete conclusion followed by cut-off explanation can still be clear. Do not infer the answer from an unfinished derivation.
- Compare exact decimal values for math, with equivalent signs and trailing decimal zeroes allowed. For program output use the literal integer including its sign. Preserve all five tag digits and the target identity. Use the exact 24-hour HH:MM time. A clear but different value is wrong. Never give credit solely because the key appears somewhere.
- Judge the requested format separately. Bare requests require just the requested value after trimming whitespace. Explanation requests require a short explanation and a clear final answer. A faulty explanation can coexist with a correct value. The automatic bare-format flag describes shape only.

## Analysis after labels are locked

Map clear answers to correct or wrong by comparison with validated keys. Keep unresolved judgments distinct from parser abstentions. Cross-tabulate all three review outcomes against correct, wrong and abstain. Report both frozen grades alongside the new value verdict and format flag.

- Report decisions divided by reviewed replies, correct acceptances divided by all acceptances, and correct acceptances divided by reviewed correct replies. Include abstentions in the recall denominator. Use undefined when a denominator is zero.
- Count wrong or unresolved replies accepted, correct replies rejected or missed through abstention, and unresolved replies given a definite verdict. Report agreement before adjudication and list disagreements. Break down results by task, model, answer style, history and finish reason. Show counts with denominators. Compare paired replies within each problem.
- Review any false acceptance or missed conclusion before expanding the rules. A stratum without wrong or conflicting answers supplies no evidence about false acceptance for that stratum. Never add synthetic controls to the real response counts. This small study alone does not authorize changing the benchmark scorer or routing policy.
