# Phase 2 development results

All comparisons in this note use the same 18 development claims, six per class. They are diagnostics. None replace the 120-case internal holdout. An answer is a SUPPORT or CONTRADICT verdict. A grounded answer must also have the correct polarity and cite the full text of at least one annotated rationale group. That final condition is deliberately strict.

## Evidence controls

| Evidence supplied | Original 3B correct | Original 3B answered | Original 3B grounded | Direct 4B correct | Direct 4B answered | Direct 4B grounded |
|---|---:|---:|---:|---:|---:|---:|
| Closed book | 6 | 0 | — | 7 | 17 | — |
| Unrelated paper | 6 | 0 | 0 | 6 | 0 | 0 |
| Annotated sentences removed | 9 | 6 | 0 | 11 | 12 | 0 |
| Retrieved sentences | 8 | 6 | 3 | 8 | 17 | 4 |
| Gold evidence prioritized | 11 | 7 | 5 | 11 | 15 | 6 |

![Evidence controls](../reports/v2/controls.png)

**Diagnosis.** The original model answered two claims using the old retrieved chunks, six with whole sentences from the same ranked papers, and seven under the oracle. The number of strict grounded answers rose from one to three to five. Gold evidence helped, yet the original prompt still abstained on five of twelve answerable claims. On the four-way comparison between raw chunks, sentences, partial evidence and the oracle, even correct verdicts could be unsupported.

On the direct 4B prompt the oracle and incomplete conditions both scored 11/18, despite six grounded answers for the oracle and zero for incomplete evidence. Public gold accuracy rewards guessing correctly when a rationale is absent. The zero grounded count in the incomplete condition also follows by construction when all reference sentences are removed. A semantically equivalent unannotated sentence could still exist. We therefore report both the public labels and evidence-dependent checks.

[Original 3B controls](../reports/v2/legacy_controls.csv) · [Original case data](../reports/v2/legacy_control_cases.csv) · [4B and retrieval ablations](../reports/v2/dev_summary.csv)

## Prompt ablations

Every revised 4B row uses the same eight-sentence budget, hybrid paper IDs and base model. Some variants make two calls.

| Protocol | Correct | Answered | Strict grounded | Macro F1 |
|---|---:|---:|---:|---:|
| Direct classification | 8 | 17 | 4 | .419 |
| Three synthetic demonstrations | 10 | 16 | 5 | .506 |
| Extract then classify | 10 | 5 | 3 | .525 |
| Assess components then aggregate | 12 | 17 | 8 | .603 |
| Propose then verify | 11 | 17 | 7 | .560 |
| Single-letter verdict first | 9 | 7 | 2 | .389 |
| Verbal verdict first | 12 | 15 | 5 | .641 |

The verbal prompt was frozen before the decomposition diagnostic finished. It is a single call, limits the model to a short decision and source handle, and performed well on development macro F1. The component pass later produced more grounded answers, with a second generation step and greater coverage. This is a hypothesis for a future fresh evaluation. The one-letter protocol missed every contradicted development claim. Only two of six insufficient-evidence claims were correctly declined by the verbal model. A confidence tier is not a probability estimate.

## Ranking and context ablations

| Direct 4B configuration | Correct | Answered | Strict grounded |
|---|---:|---:|---:|
| Original ranked chunks | 11 | 18 | 6 |
| Eight selected sentences | 8 | 17 | 4 |
| Three selected sentences | 10 | 14 | 6 |
| Rewritten retrieval | 9 | 17 | 4 |
| Clause retrieval | 10 | 17 | 5 |
| Second search from the first paper title | 9 | 18 | 4 |

Reopening full abstracts brought ten of twelve complete rationale groups into the eight-sentence context, up from seven under the chunk budget. The direct model answered fewer claims correctly. With the verbal prompt the same switch raised accuracy from 9/18 to 12/18, while strict grounded count stayed at five. The end-to-end consequence depends on the prompt. No extra query pass was retained in the primary comparison.

The historical compression comparison also lost evidence. Phase 1 Advanced had eleven complete contexts, compression seven, and filtering plus compression five. Selecting overlap-heavy text can retain a title while dropping an outcome or comparator. Phase 2 keeps original sentence boundaries, order-independent source IDs and exact text. The number of reference groups present and the selected citation are measured separately.

## What to inspect next

The case files include verdicts, termination reasons, evidence handles, confidence tiers and failure categories. Compare [error counts](../reports/v2/dev_errors.csv) with [per-case results](../reports/v2/dev_cases.csv) before attributing errors to capacity. Compare the rank-only tests in the original README separately. These samples are small and differences of a few decisions are unstable.
