# Phase 2 results

This report preserves the Phase 1 tables and adds versioned generation, vector backend and evaluation evidence under `reports/v2/`. The public-data evaluation uses a fresh, balanced internal holdout of 120 previously unused BEIR SciFact training claims. It has 40 SUPPORT, 40 CONTRADICT and 40 NEI labels. The official test set remains part of the historical study. Prompt selection used the 18-case development set only.

## Verified Phase 1 diagnosis

The original audit reproduced the stored retrieval results and 40-test baseline. Recomputed held-out rewriting results were Recall@10 0.825556 and nDCG@10 0.698381. Hybrid nDCG improved over BM25 by 8.7206 percent. The original generator recorded 249 model abstentions, 34 no-context outcomes and 41 answers across 324 records. The best historical generation result was 15 of 36 correct, with three substantive answers.

The strongest confirmed causes are upstream evidence loss and a conservative legacy decision path. The filtered variants required 50 percent query-term overlap. Compression separately kept the two highest-overlap segments per passage. The audit found 17 empty contexts in each of two systems and only 11 complete rationale groups in the advanced context, falling to seven after compression and five after filtering plus compression. Eight of ten answerable hybrid claims with complete rationale evidence still abstained. A controlled oracle run with the original 3B prompt left five false abstentions among twelve answerable development cases. The audit did not find a label inversion, a context-window overflow or a stored parser failure that explains the abstention rate. Raw legacy model text was not retained, so the original abstention causes cannot be reconstructed further.

## Oracle and development controls

The oracle provides annotated rationale sentences without the verdict label. In the 18-case development sample, the direct 4B prompt produced the following counts.

| Evidence condition | Accuracy | Answered | Strictly grounded |
|---|---:|---:|---:|
| Closed book | 7/18 | 17/18 | not applicable |
| Irrelevant paper | 6/18 | 0/18 | 0/18 |
| Annotated sentences removed | 11/18 | 12/18 | 0/18 |
| Retrieved sentences | 8/18 | 17/18 | 4/18 |
| Gold evidence prioritized | 11/18 | 15/18 | 6/18 |

The direct 4B prompt abstained on all 18 unrelated contexts. On 18 separate [synthetic examples](../reports/v2/synthetic.csv), it resolved 6/6 two-document conjunctions and abstained on 5/6 ambiguous cases, yet chose SUPPORT on all six conflicts (0/6 correct), even with reversed evidence order. The direct prompt allows two sources. The frozen verbal protocol permits one. Synthetic stress cases are diagnostic only and do not contribute to the public score.

Development prompt ablations are in `reports/v2/dev_summary.csv`. The verbal protocol was locked before the later decomposition result. Direct 4B scored 8/18 with four strict grounded answers. Few-shot scored 10/18 with five grounded. Extract-then-classify scored 10/18 with three grounded and lower coverage. Decomposition scored 12/18 with eight grounded, while propose-then-verify scored 11/18 with seven grounded. These are development findings and were not used to edit the final protocol.

## Fresh 120-case comparison

The four model runs used the same claims and ranked papers. The original baseline kept its old prompt, chunk context and JSON schema. The three challengers shared the revised verbal protocol. Accuracy includes correct NEI decisions. Coverage is the fraction of claims receiving SUPPORT or CONTRADICT. Strict groundedness requires a correct polarity and a complete annotated rationale group in the cited text.

| System | Accuracy | Macro F1 | Coverage | Selective accuracy | Strict grounded yield | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Qwen2.5 3B | 37.5% | .299 | 14.2% | 58.8% | 4.2% | 1,656 | 2,814 |
| Revised Qwen2.5 3B | 52.5% | .487 | 42.5% | 60.8% | 17.5% | 355 | 559 |
| Revised Qwen3 4B | 60.0% | .588 | 73.3% | 58.0% | 29.2% | 2,543 | 10,722 |
| Revised Qwen2.5 7B | 72.5% | .722 | 53.3% | 82.8% | 26.7% | 1,515 | 2,328 |
| Always NEI baseline | 33.3% | .167 | 0.0% | not applicable | not applicable | not measured | not measured |

The paired bootstrap intervals and win counts are in `final_paired.csv`. Against the original path, revised 7B accuracy increased by 35.0 percentage points with a 95 percent paired interval of 26.7 to 43.3 points. Revised 4B increased by 22.5 points with an interval of 13.3 to 31.7. Revised 3B increased by 15.0 points with an interval of 7.5 to 23.3. The 7B model had the best accuracy and selective accuracy. The 4B model answered more claims and had the highest strict grounded yield. These measurements compare model and protocol together, so they do not attribute all gains to parameter count.

Class-level precision, recall and F1 are in `final_per_class.csv`. No final revised run emitted an INVALID verdict. The 7B model reached SUPPORT recall 0.80, CONTRADICT recall 0.525 and NEI recall 0.85. The original path reached 0.20, 0.05 and 0.875 respectively. Revised models improved answer coverage while preserving an explicit abstention path. The 7B model still made unsupported or incomplete citations on some answered claims. Citation validity was 100 percent by construction of the source-ID validator, while citation correctness and completeness remain lower semantic measures.

### Accuracy, coverage and evidence

The preselected primary comparison was revised 4B against the original 3B pipeline. The 4B system corrected 43 decisions and lost 16, with 61 ties. Its strict yield rose from 5/120 to 35/120, a gain of 25.0 percentage points (paired 95% interval +17.5 to +32.5). At constant model size and weights, revised 3B produced 21 strictly grounded answers compared with five previously. Against revised 3B, 4B's accuracy difference was +7.5 points (−2.5 to +17.5). The data leave the ordering of those two accuracy scores uncertain.

| System | Accuracy 95% interval | Answers correct | NEI correctly declined | Answerable declined | Correct verdict and paper per answer | Strictly grounded per answer |
|---|---:|---:|---:|---:|---:|---:|
| Original 3B | 31.7–43.3% | 10/17 | 35/40 | 65/80 | 6/17 | 5/17 |
| Revised 3B | 45.0–60.0% | 31/51 | 32/40 | 37/80 | 23/51 | 21/51 |
| Revised 4B | 51.7–68.3% | 51/88 | 21/40 | 11/80 | 44/88 | 35/88 |
| Revised 7B | 65.0–80.0% | 53/64 | 34/40 | 22/80 | 45/64 | 32/64 |

The strict citation completeness denominator is 80 answerable claims. Completeness was 6.25%, 26.25%, 43.75% and 40.0% respectively. The historical development majority class was NEI, giving the same 33.3% accuracy and .167 macro F1 as always abstaining on this balanced sample. Seven claims had multiple annotated papers. Revised 3B, 4B and 7B got 3, 5 and 5 of those verdicts right. A correct label does not demonstrate multi-hop reasoning.

**Sensitivity to schema failures.** The historical 324 rows contain no invalid generator status. On the separate 120-claim rerun, legacy outputs for 363, 1390 and 710 ended at 96 generated tokens with malformed JSON. Phase 2 scores all three as errors. Counting them as NEI under the older fallback gives 47/120 (39.2%) instead of 45/120. The matched gains remain positive for revised 3B (+13.3 points, 95% interval +5.8 to +20.8), 4B (+20.8, +11.7 to +30.0) and 7B (+33.3, +25.0 to +41.7). [Replay log](../reports/v2/replay.txt)

**Risk and coverage.** Restricting 4B to its highest confidence tier reduced answer error from 42.0% to 37.0% while reducing coverage from 73.3% to 60.8%. The same restriction made 7B slightly worse, from 17.2% to 17.7% error, with coverage falling from 53.3% to 51.7%. Tier labels are uncalibrated. These are descriptive points, with no post-hoc threshold change.

![Matched verdict accuracy and risk by coverage](../reports/v2/coverage.png)

### Where evidence was lost

All paths found an annotated paper on 73/80 answerable claims. Complete rationales reached the original context on 43/80 and the new context on 69/80. The comparison isolates how much evidence reached the model while keeping the top-three papers fixed. Strict correctness of a final answer also depends on which sentence the model cites.

| Exclusive outcome | Original 3B | Revised 3B | Revised 4B | Revised 7B |
|---|---:|---:|---:|---:|
| Malformed | 3 | 0 | 0 | 0 |
| Correct NEI | 35 | 32 | 21 | 34 |
| Assertion on NEI | 3 | 8 | 19 | 6 |
| Missing annotated paper | 7 | 7 | 7 | 7 |
| Missing rationale in selected evidence | 30 | 4 | 4 | 4 |
| Abstention with full evidence | 33 | 31 | 5 | 14 |
| Wrong polarity with full evidence | 2 | 12 | 17 | 5 |
| Correct verdict but missed rationale with full evidence | 2 | 5 | 12 | 18 |
| Strict grounded answer | 5 | 21 | 35 | 32 |

This partition assigns the earliest applicable category. A correct guess with a missing paper still counts under missing evidence. Use the [confusion matrices](../reports/v2/final_per_class.csv) for verdict-only errors and the [case rows](../reports/v2/final_cases.csv) to inspect overlaps.

On claim 341, the original context missed the full rationale. All revised models selected the same sentence, 7098463:9. The 3B model reversed the comparison between groups. Both larger models resolved it correctly. On claim 220 all revised models got the verdict right, yet 4B cited 19205437:1 and missed the annotated text that the others found at 19205437:5. These two failures call for different remedies.

### Resource measurements

The laptop had an i9-13900H, 31.7 GiB of RAM and a 6,141 MiB RTX 4050 Laptop GPU. The generation table above reports request wall time after warm-up, excluding separately cached retrieval. Decode rates exclude prompt evaluation. The two partially offloaded models requested 14 GPU layers. The shared GPU was heavily loaded during part of the 4B run. An interrupted 4B attempt was retained outside scoring and the full run repeated with lower offload before examining the scores.

| System | Warm-up s | Mean input + output tokens | Decode tokens/s | Dedicated peak RSS MiB | Server model VRAM MiB | Whole GPU peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Original 3B | 2.42 | 671.0 | 39.44 | unavailable | unavailable | 5,878 |
| Revised 3B | 2.97 | 589.2 | 39.14 | 2,862 | 2,063 | 4,603 |
| Revised 4B | 16.92 | 590.3 | 9.15 | 10,729 | 1,361 | 5,886 |
| Revised 7B | 8.63 | 589.6 | 11.99 | 6,184 | 2,463 | 5,045 |

The older process sampler missed the model worker. Dedicated RSS here includes the isolated server and runner. RSS and VRAM represent different allocations. Varying contention and offload make these unsuitable for inferring a speed advantage from model size.

[Summary](../reports/v2/final_summary.csv) · [Paired bootstrap](../reports/v2/final_paired.csv) · [Risk curves](../reports/v2/final_risk.csv) · [Protocol](phase2-methods.md) · [Development controls](phase2-development.md)

## Vector backend comparison

FAISS and persistent local Qdrant used the same 16,050 normalized MiniLM sentence vectors and exact top-ten settings. The 100-query comparison returned identical rankings and Recall@10 0.84 for both.

| Backend | Build seconds | Reopen seconds | Mean query ms | p95 ms | Disk MiB | Query RSS delta MiB |
|---|---:|---:|---:|---:|---:|---:|
| FAISS IndexFlatIP | 0.091 | 0.096 | 3.069 | 4.486 | 23.51 | 24.74 |
| Qdrant local | 131.587 | 2.141 | 7.223 | 9.955 | 72.17 | 271.45 |

Both had nDCG@10 .7167, MRR@10 .6913 and Precision@10 .091. FAISS stores metadata in the caller. Qdrant stores it alongside points. The same single-claim 3B smoke test through both hybrid adapters returned the same three chunks and NEI. The timed trials cover dense search only. [Backend profiles](../reports/v2/backends.csv) · [Rankings](../reports/v2/backend_cases.csv)

Qdrant adds persistent payload metadata, idempotent batch upserts and document filtering. The local benchmark does not predict hosted Qdrant throughput or concurrency. Document replacement is two-phase and should be replayed after an interrupted update. Approximate search was not introduced because this corpus is small enough for exact search.

## Evaluation integrity

Deterministic scores are calculated from archived outputs. Bootstrap intervals use 5,000 paired resamples stratified by gold class with seed 2718. The judge pipeline emits structured booleans for entity match, direction and sufficiency and records invalid judgements. It generated a blank evidence-linked worksheet at `.cache/v2/review.csv`. The 24 sampled judge records are automated model judgements, not independent human review. No human ratings were claimed. `rag.v2.replay` verifies report hashes, reconstructs contexts and recomputes final scores without inference.

### Evidence-linked judge audit

All 24 requested outputs arrived. Four were unusable because the judge assigned sufficiency while denying entity match or direction. Invalid counts were 2/8 for 3B candidates, 1/8 for 4B and 1/8 for 7B. The 20 valid outputs comprised two approvals and 18 rejections. Six rejections nevertheless passed the strict gold-rationale rule. One approval failed that rule. Neither proxy is definitive. The 4B judge also scored its own outputs. These ratings were excluded from accuracy and model selection.

A qualitative check of the [automated outcomes](../reports/v2/judge.csv) against cited text illustrates the disagreements. This is an AI-assisted audit. Independent human ratings remain pending.

- Reviews 2 and 12 use claim 341 and the same numerical comparison. The judge rejected the reversed 3B answer. For the correct 4B verdict it returned a self-inconsistent rubric, so the result is missing.
- Review 8 on claim 220 passes both checks. The cited sentence explicitly connects the proposed mechanism and outcome.
- Review 18 on claim 256 cites rates of testing to justify a claim about prevalence. A real source ID did not resolve that mismatch.
- Review 23 on claim 854 matches the numerical estimate and age in the annotated sentence. The judge accepted entity and direction and rejected sufficiency. Additional population context may matter here.

Run replay to generate a blank, evidence-linked review template. Save assessments separately before comparing with the automated outputs.

## Tests and reproducibility

The [test log](../reports/v2/tests.txt) records 68 passing tests, including the original 40. New tests cover split exclusion, prompt verdict mapping, citation validation, malformed output, excessive abstention, context truncation, oracle isolation, exact scoring, RRF, reranking, Qdrant persistence and metadata filtering. The pinned command sequence is in [the Phase 2 runbook](phase2-runbook.md). Full SciFact contexts and traces stay in ignored `.cache/v2/`. Published case tables include raw response strings, evidence handles, usage and derived metrics.

## Limitations and unsuccessful findings

The 120-case holdout is a balanced internal training split, not an official test split. It is small for model ranking and cannot rule out pretraining contamination. Model and protocol changes are confounded in the primary comparison. Qwen3 4B and Qwen2.5 7B were run on a shared Windows laptop with competing workloads. GPU peak values include ambient processes, while dedicated model allocation is recorded separately. Latency is therefore observational. Synthetic conflict cases exposed a failure mode rather than proving production robustness. The 4B decomposition result was not promoted to the final score. Independent human review remains pending. No paid API or remote LLM evaluation was used.
