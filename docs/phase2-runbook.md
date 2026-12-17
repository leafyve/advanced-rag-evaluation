# Reproduce Phase 2

Run from the existing repository root. Keep reports/ as the Phase 1 reference. Archived Phase 2 tables are under reports/v2/. Full passages and request traces remain in ignored .cache/v2/. Use a clean local copy to rerun. Capture files are created exclusively so a second run cannot silently append another sample. Keep the historical manifests and the original archives or their download access.

## Install and replay

The measured stack uses Python 3.12.10, PyTorch 2.8.0+cu128, FAISS CPU 1.12.0, Qdrant client 1.16.2, psutil 7.2.2 and Ollama 0.40.22 on Windows. The separate lock adds Qdrant with constraints on the original versions. No external service, Docker container or API key is needed.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-v2-win-cu128.txt
& $py -m pip check
& $py -m pytest -q
& $py -m rag.data
& $py -m rag.check --out reports
& $py -m rag.v2.replay
```

Replay verifies the archived hashes, reconstructs revised source text from paper and sentence IDs, parses public answer strings again, and checks scores and paired differences. It regenerates .cache/v2/review-template.csv without a judge call. Save ratings in a separate file. The live judge creates .cache/v2/review.csv only if absent. Reviewers should record entity match, direction and sufficiency independently, using yes, no or unclear plus a reason. Reviewers should not see judge.csv until after assessment. Do not treat the worksheet as completed review.

## Retrieval and persistent search

```powershell
& $py -m rag.download
& $py -m rag.v2.retrieve dev
& $py -m rag.v2.retrieve final
& $py -m rag.v2.index_bench
& $py -m rag.v2.store
& $py -m rag.v2.store --backend qdrant --query "AIRE is expressed in some skin tumors."
& $py -m rag.v2.store --backend faiss --query "AIRE is expressed in some skin tumors."
```

The two exact adapters use the same ordered float32 embeddings and paper collapse. The timing harness starts separate Python processes for each backend, excludes model load and query encoding, limits numerical threads to one and warms up once. Each timed search returns ten unique papers. FAISS writes a binary index and keeps metadata in the caller. Qdrant persists payloads and points in local storage. Build includes persistence. Reopen includes closing, garbage collection and recovery for Qdrant. RSS differences reflect process allocation rather than serialized index size. Temporary benchmark builds use their own directories. The reusable collection is in .cache/v2/qdrant.

The [persistent adapter](../rag/v2/vectors.py) validates dimensions, duplicate IDs and unit norms before writing. Deterministic UUIDs map source offsets to point IDs. Batch upserts can be replayed. Document replacement upserts current points and then removes stale offsets, while deletion uses a document equality filter. A crash between those calls can leave stale points. Replay the same replacement before serving. This operation is not transactional. Separate the benchmark snapshot from mutable collections. Name mutable collections by embedding revision and corpus version. If documents change, compute new embeddings and rebuild the in-memory lexical side from the same document snapshot. Local Qdrant expects one process per storage directory. Use the context manager to release its lock. The snapshot helper verifies a collection count and ingestion fingerprint. It does not detect out-of-band edits with unchanged point count. Exact local results cannot characterize the performance or concurrency of a hosted Qdrant cluster.

## Local inference

The [3B baseline](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) uses the Qwen Research License. The [4B instruct model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [7B model](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) have Apache 2.0 licenses in the downloaded packages. Check the model terms before reuse. All three ran as Q4_K_M. Full local digests are pinned in configs/v2.json. If a mutable tag changes, recover the matching model or record a separate new protocol. No model weights are distributed.

```powershell
ollama pull qwen2.5:3b
ollama pull qwen3:4b-instruct
ollama pull qwen2.5:7b
& $py -m rag.v2.baseline
& $py -m rag.v2.legacy_controls
& $py -m rag.v2.experiment 3b direct
& $py -m rag.v2.experiment 4b all
& $py -m rag.v2.report --preview-dev
```

Use the existing split and lock. The original allocation is reproducible with rag.v2.splits. It writes configs/v2-split.json, so only regenerate in a new study copy. Each challenger command below checks the existing protocol fingerprint. Do not run --freeze in the reference checkout. For a new benchmark select a new untouched split and use a new lock after development.

```powershell
# First start the isolated server below in a second terminal.
$env:RAG_PORT = "11937"
$env:RAG_GPU_LAYERS = "14"
& $py -m rag.v2.final --model 4b
$env:RAG_GPU_LAYERS = $null
& $py -m rag.v2.final --model 3b
# The measured 7B run also requested 14 GPU layers.
$env:RAG_GPU_LAYERS = "14"
& $py -m rag.v2.final --model 7b
$env:RAG_GPU_LAYERS = $null
& $py -m rag.v2.judge
& $py -m rag.v2.stress
& $py -m rag.v2.report
& $py -m rag.v2.replay
& $py -m rag.v2.verify "AIRE is expressed in some skin tumors." --backend qdrant
```

The full report writer replaces Phase 2 derived tables, so use a clean study copy. Never use it to modify the Phase 1 results. Calls go to loopback only. The reference run used an existing default Ollama server for the legacy path and an isolated local server for the challengers when other workloads caused eviction. The isolated server can be started in another PowerShell session with the following commands.

```powershell
$env:OLLAMA_HOST = "127.0.0.1:11937"
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE = "30m"
$env:OLLAMA_CONTEXT_LENGTH = "4096"
ollama serve
```

In the benchmark shell set `$env:RAG_PORT = "11937"`. This enables a five-thread limit and offload sizing based on available VRAM. Dedicated process sampling also needs the PID of that specific server in .cache/v2/server.pid. Without it the dedicated RSS field stays null. If using the default server, omit RAG_PORT. Resource settings affect latency and numerical reproducibility. No data labels, thresholds, prompts or candidate settings are chosen on the final scores.
