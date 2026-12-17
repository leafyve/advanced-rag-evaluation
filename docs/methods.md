# Protocol and metric definitions

## Data and provenance

[BEIR](https://github.com/beir-cellar/beir) distributes [SciFact for retrieval](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip). The ZIP matches BEIR's published MD5 5f7d1de60b170fc8027bb7898e2efca1. [Allen AI's original release](https://github.com/allenai/scifact) supplies claim labels, reference sentence groups and source IDs. Both SHA-256 digests are pinned in [data.py](../rag/data.py). A replacement at the upstream latest URL fails validation. Reproduction then requires the matching archived bytes.

Credit David Wadden et al., [Fact or Fiction? Verifying Scientific Claims](https://aclanthology.org/2020.emnlp-main.609/) (2020), Nandan Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021), and Kyle Lo et al., [S2ORC](https://aclanthology.org/2020.acl-main.447/) (2020). Follow [SciFact's license statement](https://github.com/allenai/scifact/blob/master/LICENSE.md). Claims and evidence annotations are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The S2ORC abstract database is [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Original articles can carry separate rights. Downloads, model weights, intermediate embeddings and full passages stay outside Git. Reports contain identifiers, derived label fields, predictions, generated explanations and measurements. Transformations include split filtering, tokenization, chunking and mapping empty evidence to NEI.

BEIR train and test correspond to original SciFact train and **dev**. BEIR test is the held-out split here. The original hidden-label SciFact test is unused. Training has 809 queries. Excluding normalized text collisions with test leaves 807 candidates. Seed 207 samples 100 for development. Normalization case-folds and joins word runs. Related claims and shared papers can remain. All 300 official test IDs are retained. Only the original test-side labels stratify the separate verification sample. The fixed configuration precedes held-out scoring. Neither prompts nor rankers receive reference labels, qrels or sentence indices.

A citation in BEIR can identify a topical paper even when the original claim has **no annotated supporting or refuting evidence**. Retrieval uses positive BEIR qrels. Generation uses original evidence groups. Treating retrieval relevance as factual support would inflate grounding. Unknown evidence is a property of these annotations, not a scientific conclusion.

## Chunking and models

Offsets in a chunk ID such as 123:64-160 are zero-based, half-open word positions in the normalized abstract. Titles are prepended outside the 96-word body budget. Overlap is 16 body words. Windows advance even on long sentences. Fixed cuts at the cap. Sentence mode packs through the last punctuation boundary that permits progress. Recursive mode subdivides large spans with progressively weaker separators before packing. Semantic mode compares adjacent normalized sentence embeddings. For candidate endpoints in the last half of a window it maximizes cosine distance plus 0.25 times the fraction filled. If no candidate qualifies, it cuts at the window limit. The punctuation heuristic can split abbreviations and overlapping chunks can begin inside sentences.

| Model | Parameters in encoder | Width | Token limit | Function |
|---|---:|---:|---:|---|
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22,713,216 | 384 | 256 | Default encoder and semantic boundaries |
| [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) | 17,389,824 | 384 | 128 | Smaller encoder |
| [MS MARCO TinyBERT L2](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2) | — | Scalar logit | 256 configured | Joint query and passage scoring |

The model comparison includes their native truncation policies. A 96-word passage plus title may exceed 128 wordpieces. Each model has its own terms. Review model cards and the [Qwen 2.5 3B license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) before redistributing or deploying. Source revisions are pinned. Sentence Transformers batches 96 texts, normalizes float32 vectors and caches by model revision, max length, batch, device and ordered text. Rebuild caches after dependency or numerical changes. Model weights use the SHA-256 from the revision manifest.

## Ranking

1. Inverted postings store BM25 weights with k1=1.5, b=0.75 and natural log of 1 + (N−df+0.5)/(df+0.5). Unicode word runs are case-folded. Query terms vote once. A lexical miss yields no hits.
2. FAISS IndexFlatIP searches unit vectors exactly by cosine similarity. Grow the candidate window until 30 unique eligible papers are found or the collection is exhausted. Optional metadata equality filters apply before the paper cutoff. SciFact has sparse metadata, so filtering is exercised with fixtures. At roughly 16k vectors (24 MiB), exact search is practical. This study makes no ANN scaling claim.
3. Each channel contributes one vote per paper, 1/(60 + one-based rank). Sum votes and break ties by ID. The first matching channel supplies the passage, prioritizing original lexical matches. This can discard a more informative dense match. The cross-encoder orders up to 30 papers by raw relevance logit. It does not classify entailment.
4. Rewrite strips a short function-word list while retaining negation. Decomposition retrieves separate clauses or overlapping halves for long unsplit inputs. Multi runs the original and the rewrite. Advanced fuses all distinct variants from both channels then reranks against the original. The three query-only ablations compare to hybrid. Advanced compares to rerank. Query expansion gives every list one vote, so a fragment can outweigh intent.

## Verification and safeguards

Qwen 2.5 3B receives one claim and up to three passages as JSON through [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs). Temperature 0, seed 207, context 4096, maximum output 96 tokens. An independent local chat-completions adapter accepts a loopback server implementing JSON Schema. It requires server-side control of model version and context size. The benchmark uses the digest-checked Ollama provider.

A verdict, one short reason and one source form a single answer unit. The closed-book baseline can use prior knowledge without citations. The remaining systems require a source present in the supplied context for every non-NEI verdict. The model may abstain. Missing evidence, malformed output, invalid source and rejected reasons also result in NEI, with separate status codes. The code quarantines some obvious embedded instructions, separates system and data messages, limits output fields and exposes no execution tools. Pattern matching misses obfuscations. A valid ID cannot guarantee that every assertion follows. The answer is untrusted text and should never be executed.

Filtered keeps passages matching at least half of the query's unique content terms. Compressed retains up to two highest-overlap sentences or title lines per passage, restoring source order. Full uses both. All three start from Advanced. System order is shuffled within each case. Evaluation uses the same 12 SUPPORT, 12 CONTRADICT and 12 NEI cases throughout. Balanced accuracy here equals raw accuracy on this sample. Class proportions differ from the full benchmark.

## Evaluation contract

The evaluator uses the task's gold sentence annotations and a separate LLM audit. It does not require a hosted judge.

| Field | Definition and denominator |
|---|---|
| recall@k | Fraction of positive gold papers present among the first k unique papers |
| precision@k | Relevant unique papers divided by k, including short lists |
| rr@k | Reciprocal rank of the first hit through k, or zero. Mean over claims gives truncated MRR |
| ndcg@k | Sum of (2^grade − 1)/log2(rank + 1), divided by ideal DCG, or zero for an empty ideal |
| correct | Exact three-way verdict match across all cases |
| answered | Fraction returning a non-NEI verdict |
| context_relevance | Fraction of supplied papers annotated with evidence for this claim, averaged over nonempty contexts |
| citation_correct | Among cited answers, fraction with correct polarity and an annotated evidence paper |
| citation_complete | Among gold answerable cases, fraction answered correctly with a cited passage containing a full gold rationale group |
| faithfulness | Among answered RAG cases, fraction with correct verdict and a complete annotated rationale group in the cited passage |
| correct_abstention | Fraction of gold NEI cases returning NEI, including validator and filter abstentions |
| false_abstention | Fraction of answerable cases returning NEI |
| judge.supported | Separate model opinion on whether the cited text alone justifies the verdict **and reason** |

Deterministic grounding is a conservative evidence-availability proxy. It compares normalized whitespace and case for all sentences in any one reference group. It can miss other valid passages and cannot evaluate paraphrase entailment. The completeness metric measures successful coverage of answerable cases. Structural citation presence among accepted RAG answers is enforced by construction. Empty denominators remain null. The same model judges up to four random cited answers per retrieval system with no gold label or system name. Self-evaluation bias and repeated claims limit inference. See the audit notes for qualitative checks.

## Measurement and uncertainty

Development records first local model load, cold embedding creation on cache misses, warm matrix reads and index build separately. Model files are already on disk. Startup excludes downloads. Semantic chunking also encodes sentences, timed in chunk_s. Cold measurements depend on OS caching and model loading order. The test process reuses embeddings. Every retrieval variant receives a development warm-up before scoring. Online ms includes query encoding, retrieval, fusion and reranking when applicable. Query vectors and rankings are recomputed. FAISS runs on one CPU thread. PyTorch uses up to four CPU threads and CUDA when available.

Generation reports the first and repeated development call separately in its manifest. Steady-state e2e_ms runs from retrieval through parsing and validation, excluding metric computation. Server-reported input and output tokens exclude judge calls. Empty-context short circuits cost zero tokens. Repeated prefixes may benefit from server caching. This is a single pass on a shared laptop with variable GPU load. Use latency as a measured observation only.

Paired 95% percentile intervals resample query IDs 5,000 times using seed 207. The comparison is system minus hybrid, for nDCG and exact verdict accuracy respectively. The bootstrap uses ordinary paired resampling even on the balanced generation sample. Claims sharing articles can be dependent. Intervals are exploratory with no multiplicity adjustment. Never select a production configuration using this test table alone.
