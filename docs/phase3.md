# Phase 3 · Grounding and conflicting evidence

**The verifier reduced unsupported answers from 39 to 18 on 120 fresh claims.** Strict groundedness among answers rose from 47.3% to 66.0%. It still delivered 35 strictly grounded answers overall. For applications that need as many grounded answers as possible, the two-citation variant without rejection produced six more, at the cost of more unsupported assertions.

[Protocol lock](../configs/v3-lock.json) · [Thresholds](../configs/v3.json) · [Cases](../reports/v3/cases.csv) · [Paired estimates](../reports/v3/intervals.csv) · [Local model outputs and NLI scores](../reports/v3/traces.json)

![Composition of answers and abstentions](../reports/v3/coverage.png)

## Comparison design

The 7B Phase 2 verifier had the best prior verdict accuracy and selective accuracy. I ran that exact verbal prompt again on the new sample. Each policy consumes the same generation and retrieved sentences per claim, keeping model, decoding, prompt and retrieval fixed. The 120 fresh claims retain their published SciFact labels. The 72 synthetic presentations use fictional measurements. Their scores are reported separately.

The [allocation](../rag/v3/split.py) excludes all 300 official BEIR test IDs, 100 historical development IDs, the original warm-up and the previous 120-case holdout. It also excludes normalized claim duplicates and overlaps in cited, annotated or relevance-judged papers. The corpus and index remain shared as required for retrieval. Of the remaining 224 candidates, only 22 were contradictions. Seed 3107 sampled all 22, 49 of 99 supported and 49 of 103 insufficient-evidence claims without replacement. Related claims can share studies inside this split. These are previously unused training claims, so this is an internal holdout. Direct comparison with the 72.5% historical 7B accuracy on another sample would confound the effect of the changed class mix.

I reused the **old** 120-case Phase 2 set for development. The [threshold sweep](../reports/v3/development.csv) shows how a high verification threshold removed correctly cited answers. A 0.03 floor retained 32 grounded answers, matching the development baseline, and reduced failures from 32 to 16. A floor of 0.90 retained only 26 grounded answers. I chose the low floor to reject strongly disfavored verdicts while retaining coverage. It is a veto threshold on an uncalibrated general-domain classifier. It does not establish the truth of an accepted verdict. The protocol, thresholds, split, synthetic cases and inference code were hash-locked before any new holdout generation. No post-hoc diagnostic selected the primary system.

## Architecture

```mermaid
flowchart LR
    A[BM25 + MiniLM exact FAISS] --> B[RRF top three papers]
    B --> C[Up to eight original sentences]
    C --> D[Qwen2.5 7B verbal verdict]
    D --> E{Substantive and valid?}
    E -->|No| F[Keep NEI or INVALID]
    E -->|Yes| G[DeBERTa sentence and pair scores]
    G --> H{Opposing aligned studies?}
    H -->|Yes| I[Abstain and flag both sources]
    H -->|No| J[Select up to one additional citation]
    J --> K{Evidence passes veto?}
    K -->|No| L[Abstain and flag weak evidence]
    K -->|Yes| M[Return exact cited text]
```

The [NLI cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-small) is a separate Apache-2.0 model trained on general English inference data. [The loader](../rag/v3/nli.py) pins its revision and checks the weights and label order. Each premise is a source sentence or a same-study pair in source order. The claim is the hypothesis. Pairs are limited to 120 words. Inputs beyond the model limit raise an error. The classifier receives no reference labels. Earlier injection filtering and untrusted-data instructions still apply.

The [policy](../rag/v3/policy.py) checks for opposing readings across different papers with at least 0.90 probability on both sides. It requires shared subject and outcome words, at least 80% query anchor coverage in each sentence, and minimum sentence-to-sentence and query-to-sentence Jaccard overlaps of .45 and .28. Conflicting sources trigger abstention with both IDs available for inspection. This heuristic may miss synonyms, within-paper disagreement and mismatched experimental conditions. It cannot determine which study has better methods.

The first citation stays fixed. Additional evidence needs a verdict score of at least .70 on the sentence or pair, with a minimum .15 gain when relying on the pair alone. An opposing score above .80 excludes the candidate. Ranking weights sentence score, pair score and lexical overlap by .45, .35 and .20. The strongest applicable score is compared with the .03 floor. No branch reverses the model verdict or turns an abstention into an assertion.

## Fresh holdout results

| Intervention | Answered | Strictly grounded | Grounded among answers | Failed grounding | Assertions on 49 NEI | Verdict accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 baseline | 74 | 35 | 47.3% | 39 | 14 | 76.7% |
| Add second citation only | 74 | 41 | 55.4% | 33 | 14 | 76.7% |
| Single-citation veto only | 36 | 23 | 63.9% | 13 | 3 | 64.2% |
| Pair plus veto | 53 | 35 | 66.0% | 18 | 6 | 73.3% |
| Full verifier, primary | 53 | 35 | 66.0% | 18 | 6 | 73.3% |

[Per-class confusion matrices](../reports/v3/classes.csv) · [Counts and macro F1](../reports/v3/summary.csv) · [Timing](../reports/v3/costs.csv)

Strict grounding retains the Phase 2 rule. The verdict must be correct, every cited paper annotated, and at least one complete gold rationale present in the quoted evidence. “Unsupported” counts substantive answers failing this rule. Unannotated evidence can be legitimate. Of the 18 remaining failures, six were assertions on NEI, two had incorrect polarity and ten had correct verdicts but insufficient gold citation coverage. All generated verdicts passed schema validation.

| Primary endpoint and trade-offs | Baseline | Full verifier | Paired difference in points | 95% interval |
|---|---:|---:|---:|---:|
| Strict groundedness per answer | 47.3% | 66.0% | +18.7 | +8.8 to +29.1 |
| Failed grounding per claim | 32.5% | 15.0% | −17.5 | −25.0 to −10.8 |
| Assertions on NEI | 28.6% | 12.2% | −16.3 | −26.5 to −6.1 |
| Grounded yield per claim | 29.2% | 29.2% | 0.0 | −5.8 to +5.8 |
| Coverage | 61.7% | 44.2% | −17.5 | −24.2 to −10.8 |
| Selective accuracy | 77.0% | 84.9% | +7.9 | +1.2 to +15.1 |
| Verdict accuracy | 76.7% | 73.3% | −3.3 | −10.0 to +3.3 |

Intervals use 5,000 paired claim resamples within reference classes. The denominator for each arm is recomputed in every draw. A [sensitivity check](../reports/v3/cluster_sensitivity.csv) resampled the 94 connected groups of claims sharing reference papers, without class stratification. Its interval for the groundedness difference was +8.4 to +29.9 points. These intervals capture sampling uncertainty within this benchmark. They exclude model-run variance and pretraining exposure. Secondary comparisons are exploratory.

**Citation precision caveat.** The strict rule accepts a complete gold rationale alongside another sentence from the same paper. Requiring every single cited sentence to appear in the annotations changes the result. The stricter rate declined from 35/74 (47.3%) to 24/53 (45.3%), a difference of −2.0 points with interval −14.8 to +10.1. Adding evidence recovered six grounded answers, but the verifier rejected six others that were grounded before. The net grounded yield did not improve. Incorrect abstentions rose from 11 to 24 among 71 answerable claims. Recall on SUPPORT fell from 81.6% to 59.2%.

**Runtime.** Average hybrid retrieval took 10.3 ms and the warmed generation request took 754.4 ms. The additional verification pass averaged 36.5 ms across all 120 claims, including skipped abstentions, with p95 63.9 ms. This was a staged run using CUDA and local Ollama, with the NLI model loaded after generation. These numbers exclude model loading and are unsuitable for predicting cold CLI latency. All arms reuse one Qwen request per claim. There is no extra LLM call.

## Conflicts and negative controls

[Control design](../rag/v3/controls.py) · [Aggregate controls](../reports/v3/controls.csv) · [Per-presentation outcomes](../reports/v3/synthetic_cases.csv)

| Synthetic condition | Phase 2 correct | Full verifier correct |
|---|---:|---:|
| Direct opposition | 0/12 | 12/12 |
| Paraphrased opposition | 0/12 | 12/12 |
| Opposite finding in another population | 12/12 | 12/12 |
| Different outcome | 12/12 | 12/12 |
| Agreement | 12/12 | 12/12 |
| Missing direction | 11/12 | 11/12 |

The 24 conflict presentations comprise **12 underlying pairs**, each shown in both orders. The baseline changed verdict with order for four of six direct conflicts. The verifier abstained consistently for all 12 conflicting pairs. Without the conflict check, both veto variants failed every conflict presentation. One ambiguous presentation still produced a false assertion. **No public case triggered the conflict check.** The public improvement comes from the other components. Generalization to real scientific disagreements remains unverified.

## Case audit

- Claim 792 demonstrates a real citation recovery. Sentence 3610080:7 refers to an earlier subject. Adding 3610080:6 completed the two-sentence gold rationale.
- Claim 1224 shows an over-rejection. The original citation 21932050:3 matched an annotated rationale but the verifier vetoed the answer.
- Claim 751 retained the wrong direction. The cited result concerns a knockout while the claim concerns the protein's role. Adding a sentence did not correct the inversion.
- Claim 63 remained a false assertion. Related pathway observations did not establish the full claim under the reference annotations.

These are AI-assisted checks of linked records. No independent human review was conducted.

## Reproduction

Use the [Phase 2 environment and data instructions](phase2-runbook.md) with Python 3.12, the same locked dependencies, cached SciFact archives and MiniLM snapshot. The [model licenses and local configuration](phase2-runbook.md#local-inference) still apply. No paid service or new Python package is required.

Replay the included results without model inference using PowerShell from the repository root.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m rag.data
& $py -m rag.v3.split
& $py -m rag.v3.report --replay
& $py -m pytest -q
```

Replay verifies all three sets of report hashes, reconstructs the split and context, re-parses archived decisions and recomputes all policies, metrics, controls and cluster intervals using the stored NLI scores. It does not rerun the neural networks.

For live inference use a clean copy without .cache/v3, retain the existing protocol lock and all earlier reports, and start local Ollama with the pinned Qwen2.5 7B digest. The reference run used the default loopback endpoint. Keep the reference reports intact by using a new output directory.

```powershell
& $py -m rag.download
ollama pull qwen2.5:7b
& $py -m rag.v3.nli
& $py -m rag.v3.dev
& $py -m rag.v3.run retrieve
& $py -m rag.v3.run generate
& $py -m rag.v3.run examine
& $py -m rag.v3.report --out runs/v3-repeat
& $py -m rag.v3.diagnostics --out runs/v3-repeat
& $py -m rag.v3.report --out runs/v3-repeat --replay
& $py -m rag.v3.verify "Ca2+ cycling controls whole-body energy homeostasis in beige fat."
```

The optional development sweep writes to .cache/v3. A partial generation resumes at the next complete ID after checking the prefix. The report writer refuses a nonempty destination. Run diagnostics only in a new output directory. Model revisions, hardware and GPU placement affect timings and may affect discrete predictions. [83 offline tests passed](../reports/v3/tests.txt).
