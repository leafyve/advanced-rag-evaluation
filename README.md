# Advanced RAG & Retrieval Evaluation

[![Offline verification](https://github.com/leafyve/advanced-rag-evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/leafyve/advanced-rag-evaluation/actions/workflows/ci.yml)

Can a retrieval system find the right paper and still give an unsupported answer? This project traces scientific claims from ranked abstracts through local Qwen inference to sentence-level citation checks.

**Verification cut unsupported answers from 39 to 18.** On the [Phase 3 holdout](reports/v3/summary.csv), the system returned 35 strictly grounded answers with either policy. The increase in groundedness came from answering fewer claims.

| Experiment | Comparison | Measured result |
|---|---|---|
| [Historical retrieval](reports/test_summary.csv) · 5,183 SciFact abstracts, 300 BEIR test queries | BM25 vs hybrid | nDCG@10 rose from 0.6362 to 0.6917 **(+8.72% relative)**. A separate rewrite variant reached **82.56% Recall@10**. |
| [Phase 2](reports/v2/final_summary.csv) · 120 balanced internal claims | Legacy vs revised local generation | Verdict accuracy rose from **37.5% to 72.5%** with the best observed 7B pipeline. The preselected 4B system scored 60.0%. Model and pipeline both changed. |
| [Phase 3](reports/v3/intervals.csv) · 120 different internal claims | Same generations, different citation policies | Strict groundedness rose from **35/74 (47.3%) to 35/53 (66.0%)**. Coverage fell from 74/120 to 53/120. |

[Retrieval ablations](reports/paired.csv) · [Generation study](docs/phase2-results.md) · [Verification study](docs/phase3.md) · [Case-level decisions](reports/v3/cases.csv)

## From claim to evidence

```mermaid
flowchart LR
    Q[Claim or rewrite] --> B[BM25]
    Q --> D[Sentence Transformers]
    D --> V[FAISS or persistent Qdrant]
    V --> F[Reciprocal rank fusion]
    B --> F
    F --> R[Optional cross-encoder]
    F --> E[Evidence windows]
    R --> E
    E --> L[Local Qwen via Ollama]
    L --> N[DeBERTa NLI and citation checks]
    E --> N
    N --> A[Answer, flag conflict or abstain]
```

The Python pipeline uses PyTorch and Transformers for embeddings, reranking and natural language inference. It scores unique papers for retrieval and checks cited sentence IDs against annotated rationales for grounding. NumPy and pandas support paired analysis. The diagram includes optional ablations.

- **Retrieval.** [Chunking and search](rag/search.py) combine lexical and dense ranks. The [paired bootstrap](reports/paired.csv) puts the hybrid gain over BM25 at +0.0555 nDCG@10 (95% interval +0.0327 to +0.0785). Rewriting had a smaller gain over hybrid and its interval crossed zero.
- **Storage.** [Exact search](reports/v2/backends.csv) produced identical rankings on 100 development queries. FAISS averaged 3.07 ms per query and Qdrant 7.22 ms. Qdrant also supports persistent collections, payloads and updates. This small corpus gives little evidence about large-scale approximate search.
- **Generation.** [Phase 2](docs/phase2-methods.md) compares support, contradiction and insufficient evidence. [Phase 3](configs/v3-lock.json) uses the earlier holdout for policy development and excludes its claims from the new evaluation. Both internal sets come from training data. Their scores cannot establish a trend across phases.

![Grounded answers, unsupported answers and abstentions by policy](reports/v3/coverage.png)

## Failure analysis

Requiring corroboration can discard useful evidence. The [two-citation policy](reports/v3/summary.csv) without the veto grounded 41 answers, six more than the verified system. In [claim 751](docs/phase3.md#case-audit), the answer still reversed the direction of the finding. Its scores are uncalibrated and gold rationales may omit relevant passages.

The [synthetic controls](reports/v3/controls.csv) test direct and paraphrased opposition, changes of population or outcome, agreement and ambiguity. The verifier flagged all 24 opposition presentations. They reuse fictional, templated scenarios and order reversals. No conflict was flagged on the natural holdout. Estimating real conflict recall requires independently annotated conflicting studies. A useful next experiment would also compare policies at matched coverage.

## Quick start

Use Python 3.12 in an activated virtual environment from the repository root. The first command installs CPU PyTorch. Tests construct tiny models locally and require no model downloads, dataset, API key or companion checkout.

```sh
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ci.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

For a lightweight example, inspect the saved policy counts with `python -c "import pandas as pd; print(pd.read_csv('reports/v3/summary.csv')[['arm','answers','grounded']])"`.

### Replay and reproduce

Download the two pinned SciFact archives once, then replay measured decisions without running an LLM.

```sh
python -m rag.data
python -m rag.check --out reports
python -m rag.v2.replay
python -m rag.v3.report --replay
```

For new measurements follow the [Windows CUDA and model setup](docs/phase2-runbook.md) and [Phase 3 commands](docs/phase3.md#reproduction). Use `python -m rag.download` to populate the encoder cache and `python -m rag.benchmark test` for historical retrieval. The [store CLI](rag/v2/store.py) rebuilds local indexes. Weights, embeddings, vector stores and scratch runs stay local. [Environment options](.env.example) are shell variables. CI runs the [83-test suite](reports/v3/tests.txt) and checks recorded hashes, omitting dataset downloads and live experiments.

## Repository guide and rights

| Path | Contents |
|---|---|
| [rag](rag) · [v2](rag/v2) · [v3](rag/v3) | Retrieval, generation, scoring, verification and replay |
| [configs](configs) · [tests](tests) | Locked study designs, split IDs and offline regression tests |
| [reports](reports) · [notebooks](notebooks) | Rankings, paired intervals, figures, checksums and analysis notebooks |
| [docs](docs) | Methods, runbooks and detailed error analysis |

[Data sources and attribution](docs/methods.md) cover BEIR and SciFact. [SciFact terms](https://github.com/allenai/scifact/blob/master/LICENSE.md) cover annotations under CC BY 4.0 and the S2ORC abstract database under ODC-By 1.0. Individual articles retain their own rights. See the [Qwen terms and revisions](docs/phase2-runbook.md#local-inference) and [DeBERTa model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small). No source-code licence has been granted.

## Related projects

The [agent engine](https://github.com/leafyve/agentic-ai-evaluation-engine) uses this retriever as an optional evidence tool. The [fine-tuning lab](https://github.com/leafyve/llm-finetuning-quantisation-evaluation-lab) trains selectors that decide which tools to invoke.
