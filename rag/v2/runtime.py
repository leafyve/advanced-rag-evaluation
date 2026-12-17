"""Loopback inference. Persist only the public response and usage counters."""

import json
import os
import time
import subprocess
import threading
from pathlib import Path
import psutil
import requests
from .splits import read, write, ROOT


class Monitor:
    def __init__(self):
        self.gpu = []
        self.server_rss = []
        self.rss = []

    def __enter__(self):
        self.proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                "500",
            ],
            stdout=subprocess.PIPE,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # Discover loopback workers once, after warm-up. Never enumerate the host per sample.
        workers = [
            p
            for p in psutil.process_iter(["name"])
            if (p.info["name"] or "").lower().startswith(("ollama", "llama-server"))
        ]
        # Restrict per-server RSS to our isolated Ollama parent and its runner.
        process_file = ROOT / "server.pid"
        dedicated = set()
        if os.getenv("RAG_PORT") == "11937" and process_file.exists():
            pid = int(process_file.read_text(encoding="utf-8-sig").strip())
            for worker in workers:
                if worker.pid == pid:
                    dedicated = {pid, *(p.pid for p in worker.children(recursive=True))}
        stopping = threading.Event()
        self.stopping = stopping

        def sample():
            for line in self.proc.stdout:
                if line.strip().isdigit():
                    self.gpu.append(int(line))
                if stopping.is_set():
                    break
                total = 0
                dedicated_bytes = 0
                for p in workers:
                    try:
                        used = p.memory_info().rss
                        total += used
                        if p.pid in dedicated:
                            dedicated_bytes += used
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                if dedicated_bytes:
                    self.server_rss.append(round(dedicated_bytes / 2**20, 2))
                self.rss.append(round(total / 2**20, 2))

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stopping.set()
        self.proc.terminate()
        self.proc.wait()
        self.thread.join()

    def summary(self):
        return dict(
            dedicated_rss_peak_mib=max(self.server_rss, default=None),
            gpu_peak_mib=max(self.gpu, default=None),
            ollama_rss_peak_mib=max(self.rss, default=None),
            samples=len(self.rss),
        )


def parse(raw):
    content = raw.strip()
    if content.startswith(chr(96) * 3) and content.endswith(chr(96) * 3):
        content = content[3:-3].removeprefix("json").strip()
    try:
        obj = json.loads(content)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


class Local:
    url = "http://127.0.0.1:" + str(int(os.getenv("RAG_PORT", "11434"))) + "/api/"

    def __init__(self, name):
        self.name = name
        self.settings = read("configs/v2.json")
        self.model = self.settings["models"][name]
        if os.getenv("RAG_PORT") == "11937":
            # Limit offload on the shared 6 GiB laptop. This changes placement only.
            self.settings["options"]["num_thread"] = 5
            # Allow automatic placement when the other local workloads have exited.
            free = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).splitlines()[0]
            )
            if free < {"3b": 3300, "4b": 4300, "7b": 5700}[name]:
                self.settings["options"]["num_gpu"] = max(
                    1,
                    min(
                        {"3b": 36, "4b": 36, "7b": 28}[name],
                        int((free - 920) / {"3b": 68, "4b": 83, "7b": 180}[name]),
                    ),
                )
            if os.getenv("RAG_GPU_LAYERS"):
                self.settings["options"]["num_gpu"] = int(os.environ["RAG_GPU_LAYERS"])
        self.session = requests.Session()
        self.session.trust_env = False
        tags = self.session.get(self.url + "tags", timeout=10).json()["models"]
        if not any(
            m["name"] == self.model["name"] and m["digest"] == self.model["digest"]
            for m in tags
        ):
            raise ValueError("Model digest mismatch")
        self.calls = []

    def send(self, body):
        r = self.session.post(
            self.url + "chat",
            json={"model": self.model["name"], "stream": False, **body},
            timeout=240,
        )
        r.raise_for_status()
        return r.json()

    def warmup(self):
        t = time.perf_counter()
        self.send(
            {
                "messages": [{"role": "user", "content": "Reply OK"}],
                "options": {**self.settings["options"], "num_predict": 2},
            }
        )
        return time.perf_counter() - t

    def release(self):
        self.send({"messages": [], "keep_alive": 0})

    def complete(self, system, payload, schema, limit=96):
        body = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "format": schema,
            "options": {**self.settings["options"], "num_predict": limit},
        }
        t = time.perf_counter()
        res = self.send(body)
        raw = res["message"]["content"]
        n, m = res["prompt_eval_count"], res["eval_count"]
        self.calls.append(
            dict(
                content=raw,
                input=n,
                output=m,
                stop=res.get("done_reason"),
                decode_s=res["eval_duration"] / 1e9,
                ms=(time.perf_counter() - t) * 1000,
            )
        )
        return parse(raw), n, m


def stream(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        for record in rows:
            print(
                json.dumps(record, ensure_ascii=False, allow_nan=False),
                file=f,
                flush=True,
            )


def logs(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()
    ]


def capture(name, stage, rows, client):
    path = ROOT / stage / f"{name}.jsonl"
    warm = client.warmup()
    active = client.session.get(client.url + "ps", timeout=10).json()["models"]
    allocation = next((m for m in active if m["name"] == client.model["name"]), {})
    placement = dict(
        gpu_layers_requested=client.settings["options"].get("num_gpu"),
        model_vram_mib=allocation.get("size_vram", 0) / 2**20 if allocation else None,
        model_size_mib=allocation.get("size", 0) / 2**20 if allocation else None,
    )
    with Monitor() as monitor:
        stream(path, rows)
    write(
        path.with_suffix(".profile"),
        dict(**monitor.summary(), warmup_s=warm, **placement),
    )
    print(name, len(logs(path)), flush=True)
