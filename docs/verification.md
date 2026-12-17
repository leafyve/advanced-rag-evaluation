# Grounded verification results

**The generator frequently abstained even with evidence in view.** Hybrid retrieved a complete annotated rationale for 10 of the 24 answerable cases. It abstained on eight of those ten. One answer passed the strict grounding check. One did not. This narrows the failure to a step after context assembly in those eight cases. The experiment does not isolate a cause such as model size or prompt wording.

All nine systems used the same local Qwen 2.5 3B model and the same 36 held-out claims with 12 per label. We recorded 324 case outcomes. There were 290 model calls and 34 empty-context short circuits. The server reported 143,529 prompt tokens and 11,886 generated tokens across scored runs. Judge and warm-up calls are separate.

![Verdict accuracy, latency and tokens](../reports/generation.png)

## Matched outcomes

| System | Correct / 36 | Answered / 36 | Correct NEI / 12 | False NEI / 24 | Mean ms | p95 ms | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| No retrieval | 12 | 5 | 10 | 21 | 1,324 | 2,253 | 120 |
| BM25 | 14 | 2 | 12 | 22 | 1,581 | 2,770 | 654 |
| Dense | 13 | 2 | 12 | 22 | 2,057 | 3,394 | 659 |
| Hybrid | 12 | 4 | 11 | 21 | 3,092 | 3,914 | 675 |
| Hybrid + reranker | 12 | 6 | 11 | 19 | 1,846 | 3,294 | 678 |
| Advanced | 13 | 5 | 12 | 19 | 1,884 | 3,457 | 676 |
| Advanced + filter | 14 | 8 | 10 | 18 | 904 | 2,109 | 247 |
| Advanced + compress | 15 | 3 | 12 | 21 | 1,770 | 2,738 | 431 |
| Advanced + both | 14 | 6 | 10 | 20 | 997 | 2,360 | 178 |

An always-NEI rule scores 12/36 by construction. Compression scored 15/36 (41.7%), including 12 correct abstentions. Compared with hybrid it corrected three cases, lost none and tied 33. The paired 95% interval for the accuracy change runs from 0 to +19.4 percentage points. These data do not establish a reliable improvement. A higher answer count can include more unsupported claims.

Hybrid's latency distribution includes a 44,058 ms outlier for query 967. Retrieval consumed 84 ms of that request. The remaining delay occurred on the generation and validation path. Its cause is unresolved. The median hybrid request took 1,741 ms. The outlier is retained in the mean. Filtered and combined variants each skipped 17 calls, so their lower average token use and latency partly reflect missing context. The first and repeated development requests took 2,023 and 2,063 ms respectively. The model had previously served a synthetic probe. These two requests do not measure loading a cold server.

## Evidence and citation audit

| System | Context relevance | Correct citations / cited | Complete evidence in context / 24 | Grounded / 24 | Faithfulness proxy |
|---|---:|---:|---:|---:|---:|
| BM25 | 14.8% | 0/2 | 10 | 0 | 0/2 |
| Dense | 17.6% | 0/2 | 14 | 0 | 0/2 |
| Hybrid | 15.7% | 1/4 | 10 | 1 | 1/4 |
| Hybrid + reranker | 17.6% | 0/6 | 11 | 0 | 0/6 |
| Advanced | 17.6% | 0/5 | 11 | 0 | 0/5 |
| Advanced + filter | 37.7% | 3/8 | 8 | 3 | 3/8 |
| Advanced + compress | 17.6% | 1/3 | 7 | 1 | 1/3 |
| Advanced + both | 37.7% | 3/6 | 5 | 3 | 3/6 |

No-retrieval grounding metrics are undefined. Context relevance uses nonempty contexts. Correct citations require the right label and a paper annotated as evidence. Grounded answers additionally require a complete reference sentence group in the cited passage. Divide this count by the 24 answerable cases for citation completeness, or by answered cases for the faithfulness proxy. The two citation counts happen to agree in this run. Neither score proves the generated reason is sound.

Dense supplied the most complete rationales (14/24), yet the model abstained on 12 of them. Compression dropped Advanced's complete evidence count from 11 to 7. Filtering raised measured relevance on surviving contexts but removed all context for nearly half the queries. The sharpest trade-off appears when both are enabled, with only 5 complete reference contexts remaining. The [evidence partition](../reports/evidence_flow.csv) separates missing papers from incomplete passages and errors after complete evidence was supplied.

[Per-case outputs](../reports/generation_cases.csv) · [Aggregate metrics](../reports/generation_summary.csv) · [Protocol](methods.md) · [Paired comparisons](../reports/paired.csv)

## Judge reliability

The [qualitative review](judge-review.md) checks seven individual examples, including an invalid judgment and a probable annotation gap. Eight of 27 attempted judgments were unparseable at the output limit. The judge and generator share a model, so these decisions are supplementary.
