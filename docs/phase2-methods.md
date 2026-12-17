# Phase 2 protocol and audit

## The question

Does a revised verifier increase the fraction of correct, cited claims without buying coverage through unsupported assertions? The primary comparison is a frozen Qwen3 4B verifier against the original Qwen2.5 3B hybrid path, paired by claim. That comparison changes both model and pipeline. A second comparison holds Qwen2.5 3B fixed, and three models share exactly the revised input and response protocol. Timing is observational.

## Audit before editing

The checkout was an uncommitted local Git repository. Historical code, tests and reports were retained. The existing manifest contained 29 matching SHA-256 hashes. The original run of pytest passed 40 tests. The original replay verified 1,200 development retrieval records, 3,600 test retrieval records and 324 generation records. Recomputing from case rows gave 0.825556 Recall@10 and 0.698381 nDCG@10 for rewriting, and a relative gain of 8.7206% for hybrid nDCG over BM25. The best historical generation accuracy was 15/36 with three substantive answers.

| Question | Finding |
|---|---|
| What did the pipeline do? | 249 model abstentions, 34 no-context outcomes and 41 answers. The latter include five closed-book answers. No historical generator record has an invalid-label, invalid-reason or invalid-citation status. |
| Could validation have caused this? | The original validator at [generation.py lines 107–126](../rag/generation.py#L107) assigns model_abstained before checking source or reason. A malformed response takes a different branch. The original schema permits an empty source. No stored validation failure explains the 249 decisions. The original reports retain normalized results. They cannot reconstruct raw abstention reasons. |
| What removed evidence? | [generation.py lines 89–99](../rag/generation.py#L89) applies a 50% query-term overlap threshold in filtered systems and retains two ranked segments in compressed systems. Filtering left 17 empty contexts in each of two systems. Of 24 answerable claims the advanced context had 11 complete rationale groups, the compressed version seven and the filtered and compressed version five. These are net counts. The code can select titles and partial sentences. |
| Was there a label swap? | [data.py lines 108–116](../rag/data.py#L108) preserves SciFact polarity, rejects conflicting annotation labels and maps empty evidence to NEI. Replayed records and new mapping tests show no inversion. |
| Was the context too long? | At most 879 reported input tokens and 96 generated tokens versus a 4,096-token request window. No evidence of a generator window overflow. Word-level chunking, encoder truncation and retaining only one passage per paper remain distinct upstream losses. |
| Were the model template or formatting at fault? | The original client sends typed chat roles to Ollama and uses its bundled template. Both evidence and query reach the user message. Schema-constrained inference ran locally. A template fault is unconfirmed. The new prompt, code vocabulary and citation scheme change together, so formatting alone cannot be assigned a causal effect. |
| Was the judge reliable? | Eight of 27 original judgments reached the 96-token cap without a parseable verdict. The original [qualitative review](judge-review.md) identified incorrect entity substitutions. Judge failures are separate from generation failures. |

The original hybrid path abstained on eight of ten answerable cases with a complete gold rationale in context. In a new development control using the original 3B prompt, even gold evidence left five false abstentions among twelve answerable cases. This establishes a residual inference problem. Model capacity, prompt conservatism and learned domain knowledge remain competing explanations.

## Frozen design

[Split manifest](../configs/v2-split.json) · [Model inventory](../configs/v2.json) · [Protocol hash lock](../configs/v2-final.json)

- Public data come from the same pinned [BEIR SciFact distribution](https://github.com/beir-cellar/beir) and [original release](https://github.com/allenai/scifact). Apply the [original license statement](https://github.com/allenai/scifact/blob/master/LICENSE.md) and the [Phase 1 attribution and rights notes](methods.md). All 300 BEIR test claims and 100 sampled development claims are historical. The first development warm-up ID is excluded too.
- A new internal holdout uses previously unused BEIR **training** claims. Eligible IDs cannot share normalized text, cited papers, annotation papers or qrel papers with those prior IDs. Deduplication uses case-folded word runs. There were 416 eligible claims. Seed 2718 chooses 40 per class, once. The 18 development claims are sampled from the historical development set, six per class. This is a balanced internal assessment, not a second official SciFact test score. Related papers can recur inside the sample. Pretraining contamination cannot be ruled out.
- The original hybrid baseline ran before the new prompts. Only its completion count was monitored for final cases. Scores from the new holdout were excluded from prompt selection. The revised protocol locked the 4B primary comparison after the verbal pilot and before challenger inference. Later diagnostic results did not change that decision. Digests identify prompt, scoring, experiment and input configuration files. A changed lock blocks new challenger runs.
- The controls use the same 18 claims. Oracle evidence uses cited papers, prioritizing annotated rationale sentences without passing polarity, annotation fields or claim IDs to the LLM. For NEI it uses topical cited papers, since there is no gold rationale to insert. Incomplete removes all annotated sentences. Irrelevant selects a different paper with disjoint normalized content terms. These are operational negatives. Unannotated corroborating text can remain. The original gold class stays fixed to measure recovery of the public label. Also inspect abstention under missing evidence. Correctly refusing an answer can lower gold accuracy here. The original model groups sentences by paper. The revised model sees numbered excerpts.
- Multi-paper support is counted from the annotation map. It need not require reasoning across papers. A separate synthetic suite has six controlled ambiguities, six equal-authority conflicts and six two-document conjunctions using fictional intervention names. No synthetic row contributes to the public benchmark. This small stress test uses the direct prompt with two possible citations. The primary fast prompt returns one decisive citation and is unsuitable for exhaustive multi-hop attribution.

## Implementation

```mermaid
flowchart LR
    A[Original pinned archives] --> B[Existing chunks and MiniLM cache]
    B --> C[FAISS or local Qdrant]
    B --> D[BM25]
    C --> E[RRF at paper level]
    D --> E
    E --> F[Reopen original abstract sentences]
    F --> G[Rank and budget whole sentences]
    G --> H[Numbered untrusted excerpts]
    H --> I[Local structured verdict]
    I --> J[Resolve IDs and attach exact source]
    J --> K[Gold checks and separate blind audit]
    A --> L[Development oracle only]
    L --> H
```

Hybrid selection reuses the original 30-paper fusion pool, k=3, and L6 sentence chunks. The new selector reopens each paper's original abstract sentences. It weights query overlap by corpus inverse frequency, normalizes for length, adds adjacent evidence and conclusion bonuses, then discounts later papers. It packs up to eight whole sentences in 340 words. The short ablation permits three. Neither truncates a sentence. Obvious instruction strings are quarantined. Filtering remains heuristic. Hybrid rewriting and clause decomposition reuse existing baselines. The hop experiment appends the first retrieved title and fuses a second retrieval. It does not prove successful multi-hop reasoning.

The direct prompt uses constrained classification and up to two evidence ordinals. Few-shot adds three artificial examples. Extraction selects candidate sentences first. Decomposition classifies claim components before an aggregate decision, and verification checks a proposed verdict in a second call. These passes transmit only labels or evidence numbers. The final verbal protocol emits a short JSON string containing a verdict, ordinal and confidence tier or Unknown. An adapter validates and expands it to verdict, references, an extractive explanation, an insufficient flag, status and confidence. A citation maps to an exact paper and sentence, never a model-invented paragraph. The verbal parser normalizes whitespace and case. The direct and compact parsers also accept bracketed ordinals. Impossible references and malformed decisions are INVALID, counted wrong separately from NEI. No automatic fallback to the first document. The explanation quotes selected evidence to minimize free-form additions. The model can still misinterpret evidence or cite a topical sentence.

## Scoring and measurement

- Three-way accuracy uses every claim. INVALID is a fourth prediction column. It contributes a false negative for the gold class. Class precision, recall and F1 use zero for undefined class-level denominators. Macro F1 averages the three classes. Correct abstention is NEI recall. Incorrect abstention is the fraction of answerable claims called NEI. Coverage counts accepted S/C decisions. Selective accuracy is correctness among them and is null for no answers.
- Citation validity checks source membership among answers and invalid citation attempts. Correctness adds the right polarity and annotated paper for each reference. Complete citation coverage counts correct verdicts with a full gold rationale in the cited text divided by all answerable claims. Groundedness uses that numerator over substantive answers. Correct-and-grounded yield divides it by every claim. This deterministic proxy can miss other valid sentences. It cannot certify scientific truth.
- Exclusive error categories prioritize schema and citation failures, then unanswerable cases, then missing paper, missing full rationale, incorrect abstention, wrong polarity or a missed citation. A retrieval failure here describes the missing evidence. It does not imply the resulting model output was unreasonable. The public case files also record independent evidence, polarity and citation fields.
- A fixed majority rule uses the most frequent class in the 100 historical development IDs. This happens to be NEI, so it matches always-abstain. The balanced holdout has no unique majority. No reference labels are used to select per-case predictions.
- Bootstrap intervals use 5,000 resamples with replacement within gold classes at seed 2718. Differences resample the same IDs together. Correlated claims and multiple comparisons make these exploratory. Risk is one minus selective accuracy at each attainable tier cutoff. Ties enter together. Confidence tiers 0.90, 0.65 and 0.40 are ordinal markers, not calibrated probabilities. Original NEI decisions never become positive at a lower threshold. No operating threshold was fitted on holdout scores.
- Generation timing sums loopback request wall times for a case, excluding the separately materialized retrieval and local assembly. Decoding throughput is total generated tokens divided by Ollama decode seconds. Warm-ups are excluded. Driver samples give total device use, including other workloads. Per-model allocation is from the local server. Dedicated RSS is the sampled working set of the isolated parent and its runner. The early legacy monitor captured parent processes only and its RSS undercounts model memory. Treat that measurement as unavailable. Benchmarks used a shared Windows laptop with varying CPU/GPU load, so timing differences do not isolate causal speedups.
- The judge evaluates entity alignment, direction and sufficiency as separate booleans. Missing or nonboolean fields and inconsistent sufficient decisions are invalid. Its input omits model names and reference labels. A 4B judge has self-evaluation bias on 4B candidates. Up to eight cited answers per challenger are sampled, without replacing failed evaluations. The local review sheet contains the cited text, blank assessment columns and no judge decisions.
